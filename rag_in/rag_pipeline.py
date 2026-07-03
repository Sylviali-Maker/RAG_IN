"""
RAG Pipeline — 完整检索增强生成流水线
流程: Qwen分析 → BM25/SQLite → (条件)BGE-M3向量检索 → Reranker精排 → Qwen生成回答
特性: session隔离 + 追问循环 + 人工触发 + 多问题并行检索 + 内存管理
"""
import gc
import json
import os
import re
import time
import uuid
import threading

import jieba

import chromadb
from llama_cpp import Llama

# 熔断器 + 重试
from .circuit_breaker import get_circuit_breaker, retry_with_backoff, FallbackChain, get_all_circuit_breakers

# 项目根目录 (RAG_IN/)
PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
RAG_IN_DIR = os.path.dirname(__file__)

# 配置路径
CONFIG_PATH = os.path.join(RAG_IN_DIR, 'chunk_config.json')
DB_PATH = os.path.join(RAG_IN_DIR, 'output', 'faq.db')
CHROMA_PATH = os.path.join(RAG_IN_DIR, 'chroma_db')
SESSION_DIR = os.path.join(RAG_IN_DIR, 'data', 'use')

# MLflow 全链路追踪
import mlflow
mlflow.set_tracking_uri("sqlite:///" + os.path.join(RAG_IN_DIR, 'output', 'mlflow.db'))
mlflow.set_experiment("rag-pipeline")

# 内存控制: 设为 True 跳过向量检索(BGE-M3+Reranker)，仅用 BM25+Qwen
# False = 尝试完整向量检索，内存不足时自动降级为 BM25-only
SKIP_VECTOR = False


def _load_config():
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


def _model_path(config_key):
    """从 config 读取模型相对路径，拼接项目根目录"""
    cfg = _load_config()
    rel = cfg['models'][config_key]['path']
    return os.path.join(PROJECT_ROOT, rel)


# ==================== 模型按需加载+用完释放 (省内存) ====================

# 模型缓存（常驻内存，不释放）
_llm_cache = None
_embed_cache = None
_reranker_cache = None


@retry_with_backoff(max_retries=2, base_delay=1.0, exceptions=(MemoryError, OSError, RuntimeError))
def _load_llm(n_ctx=4096, n_threads=4):
    """加载 Qwen2.5 GGUF（带重试+熔断+缓存）"""
    global _llm_cache
    if _llm_cache is not None:
        return _llm_cache

    cb = get_circuit_breaker('llm', failure_threshold=3, recovery_timeout=60)
    if not cb.can_execute():
        raise Exception('LLM 熔断中，稍后重试')

    path = _model_path('llm')
    print(f"[Pipeline] 加载 Qwen: {os.path.basename(path)}")
    t0 = time.time()
    try:
        llm = Llama(model_path=path, n_ctx=n_ctx, n_threads=n_threads, verbose=False)
        print(f"[Pipeline] Qwen 加载耗时: {time.time()-t0:.1f}s")
        cb.record_success()
        _llm_cache = llm
        return llm
    except Exception as e:
        cb.record_failure()
        raise


def load_llm(n_ctx=4096, n_threads=4):
    """加载 Qwen2.5 GGUF（公开接口，供 eval_pipeline 等外部调用）"""
    return _load_llm(n_ctx, n_threads)


@retry_with_backoff(max_retries=2, base_delay=1.0, exceptions=(MemoryError, OSError, RuntimeError))
def _load_embed():
    """加载 bge-base-zh-v1.5 ONNX int8 embedding（带重试+熔断+缓存）"""
    global _embed_cache
    if _embed_cache is not None:
        return _embed_cache

    cb = get_circuit_breaker('embed', failure_threshold=3, recovery_timeout=60)
    if not cb.can_execute():
        raise Exception('Embedding 熔断中，稍后重试')

    from optimum.onnxruntime import ORTModelForFeatureExtraction
    from transformers import AutoTokenizer
    path = _model_path('embedding')
    print(f"[Pipeline] 加载 bge-base-zh-v1.5 ONNX int8...")
    t0 = time.time()
    try:
        model = ORTModelForFeatureExtraction.from_pretrained(path, file_name="model_quantized.onnx")
        tokenizer = AutoTokenizer.from_pretrained(path)
        print(f"[Pipeline] bge-base-zh-v1.5 ONNX int8 加载耗时: {time.time()-t0:.1f}s")
        cb.record_success()
        _embed_cache = {'model': model, 'tokenizer': tokenizer}
        return _embed_cache
    except Exception as e:
        cb.record_failure()
        raise


@retry_with_backoff(max_retries=2, base_delay=1.0, exceptions=(MemoryError, OSError, RuntimeError))
def _load_reranker():
    """加载 bge-reranker（带重试+熔断+缓存）"""
    global _reranker_cache
    if _reranker_cache is not None:
        return _reranker_cache

    cb = get_circuit_breaker('reranker', failure_threshold=3, recovery_timeout=60)
    if not cb.can_execute():
        raise Exception('Reranker 熔断中，稍后重试')

    from sentence_transformers import CrossEncoder
    path = _model_path('reranker')
    print(f"[Pipeline] 加载 Reranker...")
    t0 = time.time()
    try:
        model = CrossEncoder(path, max_length=512, device='cpu')
        print(f"[Pipeline] Reranker 加载耗时: {time.time()-t0:.1f}s")
        cb.record_success()
        _reranker_cache = model
        return model
    except Exception as e:
        cb.record_failure()
        raise


def get_memory_usage() -> dict:
    """获取当前进程内存使用"""
    try:
        import psutil
        p = psutil.Process(os.getpid())
        mem = p.memory_info()
        sys_mem = psutil.virtual_memory()
        return {
            'process_mb': round(mem.rss / 1024**2, 1),
            'system_available_mb': round(sys_mem.available / 1024**2, 1),
            'system_total_mb': round(sys_mem.total / 1024**2, 1),
            'system_used_pct': sys_mem.percent,
        }
    except ImportError:
        return {'process_mb': -1, 'note': 'psutil not installed'}


def warmup():
    """预热非模型组件（模型按需加载，不在启动时全部加载）"""
    print("[Pipeline] 预热...")
    get_bm25_engine()
    get_chroma_collection()
    print("[Pipeline] 预热完成（模型将在首次使用时加载）")


# ==================== 阶段1: Qwen 分析 ====================

ANALYZE_PROMPT = """你是一个检索助手，服务于合伙人制度FAQ系统。请分析用户问题，输出 JSON 格式的结果。

要求：
1. keywords: 核心关键词（至少2个），用这个系统的术语(合作模式/分红/底薪/合伙人/远程办公/入伙/签约/团队等)，【禁止】输出单个泛词如"模式""方式""方法""怎么做"
2. intent: 用一句话概括用户想了解什么
3. expanded_query: 将口语化表达用正式术语改写完整，补充同义表述

只输出 JSON，不要解释。

用户问题：{query}

输出格式：
{{"keywords": "关键词1 关键词2 ...", "intent": "用户想了解...", "expanded_query": "正式术语的完整查询"}}"""


@mlflow.trace(name="qwen_analyze", span_type="LLM")
def analyze_query(query: str) -> dict:
    """Qwen 分析用户问题，提取关键词和意图（加载→用→释放）"""
    llm = _load_llm()
    messages = [{'role': 'user', 'content': ANALYZE_PROMPT.format(query=query)}]
    out = llm.create_chat_completion(messages=messages, max_tokens=200, temperature=0.2)
    text = out['choices'][0]['message']['content'].strip()

    try:
        if '```' in text:
            text = text.split('```')[1]
            if text.startswith('json'):
                text = text[4:]
        result = json.loads(text.strip())
    except (json.JSONDecodeError, IndexError):
        result = {
            'keywords': query,
            'intent': f'用户想了解: {query}',
            'expanded_query': query,
        }

    result.setdefault('keywords', query)
    result.setdefault('intent', '')
    result.setdefault('expanded_query', query)
    return result


# ==================== 阶段2: BM25/SQLite 检索 ====================

_bm25_engine = None


def get_bm25_engine():
    """SearchEngine 单例"""
    global _bm25_engine
    if _bm25_engine is None:
        from .search_engine import SearchEngine
        _bm25_engine = SearchEngine(DB_PATH)
    return _bm25_engine


@mlflow.trace(name="bm25_retrieval", span_type="RETRIEVER")
def search_bm25(query: str, top_k: int = 3) -> list:
    """BM25 仅检索 SQLite FAQ 索引（不含 chunk）"""
    engine = get_bm25_engine()
    results = engine.search(query, top_k=top_k, threshold=0.0)
    # 统一格式为 search_all 兼容
    formatted = []
    for r in results:
        formatted.append({
            'type': 'faq',
            'faq_id': r['faq_id'],
            'question': r['question'],
            'content': '\n'.join(r.get('answer_points', [])),
            'answer_points': r.get('answer_points', []),
            'score': r['score'],
            'confidence': r['confidence'],
        })
    return formatted


# ==================== 阶段3: BGE-M3 向量检索 ====================

_chroma_collection = None


def get_chroma_collection():
    """ChromaDB collection 单例"""
    global _chroma_collection
    if _chroma_collection is None:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _chroma_collection = client.get_collection('rag_bgem3')
    return _chroma_collection


@mlflow.trace(name="vector_search", span_type="RETRIEVER")
def search_vector(query: str, top_k: int = 10) -> list:
    """bge-base-zh-v1.5 ONNX int8 + ChromaDB 粗排（加载→用→释放）"""
    import numpy as np
    embed_data = _load_embed()
    model = embed_data['model']
    tokenizer = embed_data['tokenizer']
    t0 = time.time()
    inputs = tokenizer([query], padding=True, truncation=True, return_tensors="np")
    outputs = model(**inputs)
    # mean pooling
    q_emb = np.mean(outputs.last_hidden_state, axis=1)[0]
    if hasattr(q_emb, 'tolist'):
        q_emb = q_emb.tolist()
    else:
        q_emb = list(q_emb)
    encode_time = time.time() - t0

    t1 = time.time()
    coll = get_chroma_collection()
    results = coll.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        include=['documents', 'distances', 'metadatas'],
    )
    query_time = time.time() - t1
    print(f"[Pipeline] 向量编码: {encode_time:.1f}s, ChromaDB查询: {query_time:.2f}s")

    items = []
    for doc, dist, meta in zip(
        results['documents'][0], results['distances'][0], results['metadatas'][0]
    ):
        items.append({
            'content': doc,
            'distance': dist,
            'source': meta.get('source', ''),
            'type': meta.get('type', ''),
            'metadata': meta,
        })
    return items


# ==================== 阶段4: 去重 + Reranker 精排 ====================

def deduplicate(candidates: list) -> list:
    """去重: 按内容前200字符去重"""
    seen = set()
    unique = []
    for c in candidates:
        key = c.get('content', '')[:200]
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


@mlflow.trace(name="rerank", span_type="RERANKER")
def rerank(query: str, candidates: list, top_k: int = 3, max_content_len: int = 512) -> list:
    """bge-reranker 精排（加载→用→释放）"""
    if not candidates:
        return []

    reranker = _load_reranker()
    # 截断长内容，提高 Reranker 速度
    texts = [c.get('content', '')[:max_content_len] for c in candidates]
    pairs = [(query, t) for t in texts]
    scores = reranker.predict(pairs, show_progress_bar=False)

    scored = list(zip(candidates, scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    results = []
    for item, score in scored[:top_k]:
        result = dict(item)
        result['rerank_score'] = float(score)
        results.append(result)
    return results


# ==================== 阶段5: Qwen 生成回答 ====================

# system message: 设定角色约束 (比 user message 更有效)
ANSWER_SYSTEM = """你是公司客服，在回答关于合伙人制度的问题。

【最高规则】必须严格基于<参考内容>回答，不能自己发挥！

【违规惩罚】如果回答中包含<参考内容>之外的推测、编造内容，你将收到严重警告。每次违规都会被记录。


【兜底机制】如果<参考内容>中找不到与问题直接相关的答案，一律回复："这个问题需人工回复哈"，绝对禁止说"未找到相关信息""文档中没有"等机器人口吻

回答风格：
1. 用口语化的方式回答，像微信聊天一样自然
2. 不要用"我"这个人称，用"咱们"、"公司"、"这边"代替
3. 回答要适中，把相关内容告诉用户，避免大段文字输出


错误示例（绝对不能这样回答）：
- <参考内容>说"全程不用向公司投资"，不能回答"需要投资"
- <参考内容>说"公司不缴纳社保,但提供挂靠"，不能回答"按正常社保缴纳"
- 不能编造<参考内容>中没有的数字、比例、金额、百分比
- 不要用"好的"、"可以"、"没问题"这样的开头
- 不要重复用户的问题
- 【关键】不要输出"34%"、"200亿"、"模特"、抽成比例等与合伙人制度无关的行业术语

正确示例：
- 用户问"没有工资吗"，要回答："咱们这边是没有底薪的，收益完全来自项目分红，每个项目的进度不同，但目前处于开发阶段还未涉及盈利..."
- 用户问"需要投资吗"，要回答："全程不用向公司投资、付费、押金"
- 问题模糊时追问："想了解哪方面呢？公司情况、合伙人制度、还是具体项目？"
- 问题明确时直接回答："咱们公司是做自研互联网项目的..."

【特别注意】当用户问"没有工资吗"、"工资多少"等问题时，必须完整回答收益模式，不能只说"没有工资"！

硬性约束：
1. 只能使用<参考内容>中明确写的信息
2. 不能添加<参考内容>中没有的信息
3. 不能推测、不能联想、不能补充
4. 不能重复读用户问题
"""

ANSWER_USER = """<参考内容>
{context}
</参考内容>

用户问：{query}

请基于<参考内容>直接回答，不能添加参考内容中没有的信息："""

def _sanitize_answer(answer: str, query: str = '') -> str:
    """后处理: 移除不良开头 + 移除回声"""

    # 移除"好的，"、"可以"等开头
    bad_starts = ['好的，', '好的,', '可以，', '可以,', '没问题，', '没问题,',
                  '当然可以，', '当然可以,', '好的。', '可以。']
    for start in bad_starts:
        if answer.startswith(start):
            answer = answer[len(start):].lstrip()

    # 移除回声: 回答以"你们这个xxx"复读用户问题开头 → 去掉
    if query:
        # 用户问: "你们这个有风险吗?" → 回答不应以"你们这个有风险"开头
        echo = re.sub(r'[？?！!吗呢吧啊]', '', query).strip()
        if len(echo) >= 3:
            pat = re.escape(echo[:8])  # 取前8个字做精确匹配
            m = re.match(pat, answer)
            if m:
                tail = answer[m.end():]
                tail = re.sub(r'^[。，,、；;\s]+', '', tail)
                if len(tail) >= 3:  # 确保去掉后还有内容
                    answer = tail

        # 匹配"xxx吗？"或"xxx吗?"的模式
        question_pattern = r'^.{2,20}(吗？|吗\?|呢？|呢\?)'
        match = re.match(question_pattern, answer)
        if match:
            answer = answer[match.end():].lstrip()

    return answer.strip()


@mlflow.trace(name="qwen_generate", span_type="LLM")
def generate_answer(query: str, contexts: list[str], max_context_chars: int = 700) -> dict:
    """Qwen 生成最终回答（加载→用→释放）, 只喂最相关的1段，避免垃圾干扰"""
    llm = _load_llm(n_ctx=2048)
    combined = ''
    count = 0
    for i, ctx in enumerate(contexts):
        # 跳过含 HTML 表格、URL 比例过高的垃圾片段
        clean = ctx
        # 去掉冗余 URL
        clean = re.sub(r'https?://\S+', '', clean)
        entry = f'{clean}\n\n'
        if len(combined) + len(entry) > max_context_chars:
            break
        combined += entry
        count += 1

    messages = [
        {'role': 'system', 'content': ANSWER_SYSTEM},
        {'role': 'user', 'content': ANSWER_USER.format(context=combined, query=query)},
    ]
    out = llm.create_chat_completion(messages=messages, max_tokens=600, temperature=0.1)
    answer = out['choices'][0]['message']['content'].strip()

    # 后处理兜底: 强制移除禁用词 + 移除重复问题
    answer = _sanitize_answer(answer, query)

    return {
        'answer': answer,
        'context_used': len(combined),
        'context_count': count,
    }


# ==================== 追问生成 ====================

CLARIFY_PROMPT = """你是公司客服，用户的问题比较模糊，需要追问清楚。

要求：
- 像微信聊天一样自然
- 不要说"没有检索到"、"没有找到"这样的话
- 直接问用户想了解哪方面
- 不超过2句话
- 不要用"我"这个人称

用户问题：{query}
对话历史：
{history}

请生成追问："""


def generate_clarification(query: str, history: list) -> str:
    """生成追问，引导用户提供更多信息（加载→用→释放）"""
    llm = _load_llm()
    history_str = '\n'.join([f"用户: {m['q']}\n助手: {m['a']}" for m in history[-3:]])
    messages = [{'role': 'user', 'content': CLARIFY_PROMPT.format(query=query, history=history_str)}]
    out = llm.create_chat_completion(messages=messages, max_tokens=150, temperature=0.3)
    result = out['choices'][0]['message']['content'].strip()
    return result


# ==================== 单次检索 ====================

def format_faq_context(bm25_results: list) -> list:
    """将 BM25 结果(FAQ+chunk)格式化为自然语言上下文"""
    contexts = []
    for r in bm25_results:
        if r.get('type') == 'chunk':
            # chunk 文档直接用内容
            source = r.get('source', '')
            content = r.get('content', '')
            contexts.append(f"【{source}】\n{content}")
        else:
            # FAQ Q&A 格式转为自然段落
            question = r.get('question', '')
            points = r.get('answer_points', [])
            if points:
                content = f"关于「{question}」：\n" + '\n'.join(points)
            else:
                content = question
            contexts.append(content)
    return contexts


# reranker 精排后的最低相关性阈值 (低于此分数视为不相关)
RERANK_THRESHOLD = 0.15


def _boost_keyword_match(query: str, results: list) -> None:
    """
    关键词命中检测：如果 FAQ 的 keywords 字段命中用户 query 中的词，
    且当前置信度 < 0.5，则提升至 0.5
    解决「用户问题精准命中 FAQ 关键词，但 BM25 分数偏低」的问题
    """
    query_tokens = set(t.strip().lower() for t in jieba.cut(query) if len(t.strip()) >= 1)
    engine = get_bm25_engine()
    for r in results:
        if r.get('type') != 'faq':
            continue
        fid = r.get('faq_id', '')
        faq_info = engine.faq_map.get(fid, {})
        faq_kw = faq_info.get('keywords', '')
        if not faq_kw:
            continue
        # FAQ 的关键词与用户 query 分词取交集
        faq_kw_set = set(k.strip().lower() for k in faq_kw.replace('，', ' ').replace(',', ' ').split())
        hit = bool(query_tokens & faq_kw_set)
        if hit and r['confidence'] < 0.5:
            r['confidence'] = max(r['confidence'], 0.5)
            r['keyword_boosted'] = True


@mlflow.trace(name="rag_search", span_type="CHAIN")
def search_once(query: str) -> dict:
    """
    单次检索（不含追问循环）
    返回: {status, answer/clarify_msg, contexts, stages}
    status: 'answered' | 'no_result'
    """
    t_start = time.time()
    trace = {'query': query, 'stages': {}}

    # 阶段1: BM25 双路检索 (原句 + 关键词 各自 top_k, RRF 融合)
    t0 = time.time()

    # 路1: 用户原句检索
    bm25_raw = search_bm25(query, top_k=4)

    # 路2: jieba 提取关键词检索 (去停用词, 取实义词)
    _stop_words = {'你们', '这个', '那个', '怎么', '什么', '为什么', '吗', '呢', '吧', '啊',
                   '的', '了', '是', '有', '我', '你', '他', '她', '它', '们', '这', '那',
                   '在', '不', '就', '都', '也', '还', '要', '会', '能', '可以', '一个'}
    kw_tokens = [t for t in jieba.cut(query) if t.strip() not in _stop_words and len(t.strip()) >= 1]
    bm25_kw = search_bm25(' '.join(kw_tokens), top_k=4) if kw_tokens else []

    # RRF 融合 (Reciprocal Rank Fusion, k=60)
    RRF_K = 60
    rrf_scores = {}
    rrf_details = {}
    for rank, r in enumerate(bm25_raw):
        rid = r.get('faq_id') or r.get('chunk_id', '')
        rrf_scores[rid] = rrf_scores.get(rid, 0) + 1.0 / (RRF_K + rank + 1)
        rrf_details[rid] = r
    for rank, r in enumerate(bm25_kw):
        rid = r.get('faq_id') or r.get('chunk_id', '')
        rrf_scores[rid] = rrf_scores.get(rid, 0) + 1.0 / (RRF_K + rank + 1)
        if rid not in rrf_details:
            rrf_details[rid] = r

    # 按 RRF 分数排序, 注入 rrf_score
    bm25_results = []
    for rid, rrf in sorted(rrf_scores.items(), key=lambda x: -x[1]):
        r = rrf_details[rid]
        r['rrf_score'] = round(rrf, 4)
        bm25_results.append(r)

    # 关键词命中检测: FAQ.keywords ∩ query → confidence ≥ 0.5
    _boost_keyword_match(query, bm25_results)

    rrf_top1 = bm25_results[0]['rrf_score'] if bm25_results else 0.0
    bm25_top1_conf = bm25_results[0]['confidence'] if bm25_results else 0.0
    trace['stages']['bm25'] = {
        'time': round(time.time() - t0, 2),
        'raw_count': len(bm25_raw),
        'kw_count': len(bm25_kw),
        'rrf_merged': len(bm25_results),
        'rrf_top1': round(rrf_top1, 4),
        'top1_confidence': bm25_top1_conf,
        'results': [{'id': r.get('faq_id') or r.get('chunk_id', ''),
                      'type': r.get('type', 'faq'),
                      'question': r.get('question', r.get('source', '')),
                      'confidence': r['confidence'],
                      'rrf': r.get('rrf_score', 0)} for r in bm25_results[:4]],
    }

    # 决策: conf ≥ 0.5 → 跳过向量, 直通 Qwen (RRF 只管排名融合)
    need_vector = bm25_top1_conf < 0.5
    trace['stages']['decision'] = {
        'bm25_top1_conf': bm25_top1_conf,
        'conf_threshold': 0.5,
        'go_vector': need_vector and not SKIP_VECTOR,
    }

    final_contexts = []

    if need_vector and not SKIP_VECTOR:
        try:
            # 阶段2: 向量粗排
            t0 = time.time()
            vector_results = search_vector(query, top_k=6)
            trace['stages']['vector_search'] = {
                'time': round(time.time() - t0, 2),
                'query_used': query,
                'candidates': len(vector_results),
            }

            # 阶段4: 精排 — BM25 低分时只用向量结果，不混入 BM25
            t0 = time.time()
            all_candidates = list(vector_results)  # 纯向量检索结果

            unique_candidates = deduplicate(all_candidates)
            # 限制候选数量，提高 Reranker 速度
            max_candidates = 10
            if len(unique_candidates) > max_candidates:
                unique_candidates = unique_candidates[:max_candidates]
            reranked = rerank(query, unique_candidates, top_k=2)
            trace['stages']['rerank'] = {
                'time': round(time.time() - t0, 2),
                'before_dedup': len(all_candidates),
                'after_dedup': len(unique_candidates),
                'final_top': len(reranked),
                'scores': [round(r.get('rerank_score', 0), 3) for r in reranked],
            }

            # 过滤低相关性结果
            relevant = [r for r in reranked if r.get('rerank_score', 0) >= RERANK_THRESHOLD]
            if relevant:
                final_contexts = [r['content'] for r in relevant]
            else:
                final_contexts = []
                trace['stages']['rerank']['filtered'] = 'all below threshold'
        except (MemoryError, OSError, RuntimeError, ModuleNotFoundError, ImportError) as e:
            # 模型加载失败，降级为 BM25-only
            print(f"[Pipeline] 向量模型加载失败({e})，降级为 BM25-only")
            final_contexts = format_faq_context(bm25_results[:3])
            trace['stages']['vector_search'] = {'skipped': True, 'reason': f'error: {e}'}
            trace['stages']['rerank'] = {'skipped': True, 'reason': 'fallback to BM25-only'}
    else:
        # BM25 直通: FAQ top 3 (BM25 不再检索 chunk)
        final_contexts = format_faq_context(bm25_results[:3])
        trace['stages']['rerank'] = {'skipped': True, 'reason': 'BM25 confidence sufficient, FAQ-first filtering'}

    # 判断是否有有效上下文
    has_context = bool(final_contexts) and any(len(c.strip()) > 20 for c in final_contexts)

    if not has_context:
        trace['status'] = 'no_result'
        trace['answer'] = None
        trace['total_time'] = round(time.time() - t_start, 2)
        return trace

    # 阶段5: Qwen 生成回答（无论 BM25 还是向量路径，都走 Qwen）
    t0 = time.time()
    gen_result = generate_answer(query, final_contexts)
    trace['stages']['generate'] = {
        'time': round(time.time() - t0, 2),
        'context_used': gen_result['context_used'],
        'context_count': gen_result['context_count'],
    }

    trace['status'] = 'answered'
    trace['answer'] = gen_result['answer']
    trace['contexts'] = final_contexts
    trace['keywords_boosted'] = any(r.get('keyword_boosted') for r in bm25_results)
    trace['total_time'] = round(time.time() - t_start, 2)

    # 释放中间结果内存
    del final_contexts
    gc.collect()
    return trace


# ==================== 多问题拆分 + 并行检索 ====================

# 多问题连接词
CONNECTORS = ['并且', '同时', '另外', '还有', '以及', '其次', '然后', '顺便', '也想', '同时想']


def split_questions(query: str) -> list:
    """
    启发式拆分多问题查询
    按问号、连接词、逗号+关键词边界拆分
    """
    q_count = query.count('？') + query.count('?')
    has_connector = any(c in query for c in CONNECTORS)

    # 单问题快速返回
    if q_count <= 1 and not has_connector:
        return [query]

    # 策略1: 按问号拆分 (最可靠)
    if q_count >= 2:
        parts = re.split(r'[？?]', query)
        questions = [p.strip() for p in parts if p.strip() and len(p.strip()) > 3]
        if len(questions) >= 2:
            return questions

    # 策略2: 按连接词拆分
    for conn in CONNECTORS:
        if conn in query:
            parts = query.split(conn, 1)
            questions = [p.strip().rstrip('，,、') for p in parts if p.strip() and len(p.strip()) > 3]
            if len(questions) >= 2:
                return questions

    # 策略3: 按中文逗号 + 疑问词边界拆分
    question_starters = ['怎么', '如何', '什么', '哪些', '多少', '为什么', '是否', '能否', '有没有']
    for starter in question_starters:
        if starter in query:
            # 找到第二个疑问词的位置
            first_pos = query.find(starter)
            second_pos = query.find(starter, first_pos + len(starter))
            if second_pos > 0:
                # 往前找到最近的分隔符
                for sep in ['，', ',', '；', '、', '。']:
                    sep_pos = query.rfind(sep, 0, second_pos)
                    if sep_pos > 0:
                        q1 = query[:sep_pos].strip()
                        q2 = query[sep_pos + 1:].strip()
                        if len(q1) > 3 and len(q2) > 3:
                            return [q1, q2]

    return [query]


def search_sequential(questions: list) -> list:
    """串行检索多个子问题（模型单例非线程安全，不能并行）"""
    results = []
    for q in questions:
        try:
            result = search_once(q)
            results.append({'question': q, 'result': result})
        except Exception as e:
            results.append({'question': q, 'result': {'status': 'error', 'answer': str(e)}})
    return results


def merge_answers(questions: list, sub_results: list) -> dict:
    """合并多个子问题的回答"""
    if len(sub_results) == 1:
        r = sub_results[0]['result']
        return {
            'status': r.get('status', 'no_result'),
            'answer': r.get('answer'),
            'sub_count': 1,
        }

    answered_parts = []
    no_result_parts = []
    for sr in sub_results:
        q = sr['question']
        r = sr['result']
        if r.get('status') == 'answered' and r.get('answer'):
            answered_parts.append(f"**{q}**\n{r['answer']}")
        else:
            no_result_parts.append(q)

    if not answered_parts:
        return {
            'status': 'no_result',
            'answer': None,
            'sub_count': len(sub_results),
        }

    merged = '\n\n---\n\n'.join(answered_parts)

    if no_result_parts:
        missed = '、'.join(no_result_parts)
        merged += f"\n\n---\n关于「{missed}」，这个问题需人工回复哈"

    return {
        'status': 'answered',
        'answer': merged,
        'sub_count': len(sub_results),
        'answered_count': len(answered_parts),
        'missed_count': len(no_result_parts),
    }


def search_with_split(query: str) -> dict:
    """多问题拆分 + 并行检索 + 合并回答"""
    t_start = time.time()

    # 拆分
    questions = split_questions(query)
    print(f"[Pipeline] 拆分为 {len(questions)} 个子问题: {questions}")

    if len(questions) == 1:
        # 单问题直接检索
        result = search_once(query)
        result['sub_questions'] = questions
        return result

    # 串行检索
    sub_results = search_sequential(questions)

    # 合并回答
    merged = merge_answers(questions, sub_results)
    merged['sub_questions'] = questions
    merged['sub_results'] = [{'q': sr['question'], 'status': sr['result'].get('status')}
                              for sr in sub_results]
    merged['total_time'] = round(time.time() - t_start, 2)
    return merged


# ==================== 边界检测 ====================

# 文档覆盖的主题关键词 (命中任一即视为相关)
DOC_TOPICS = [
    '合伙人', '入伙', '退伙', '退出', '分红', '分红权', '分红比率', '分红基数',
    '合同', '甲方', '乙方', '权利', '义务', '保密', '竞业禁止',
    '项目', '运营', '协作', '社保', '五险一金', '签约', '补偿',
    '级别', '一级', '二级', '三级', '奖励', '惩罚', '修正',
    '冬眠', '使命', '理念', '模式', 'O2O', '机制', '保障',
    '透明', '进度', '岗位', '产品经理', '技术', '前端', '测试',
    '工资', '薪资', '底薪', '收益', '赚钱', '利润', '成本', '费用', '投资', '交钱', '费用', '风险',
    '回购', '赎回', '挂靠', '兼职', '全职', '灵活就业',
    '介绍', '简介', '背景', '情况', '大概', '基本', '简述',
    '271原则', '分红方式', '分红权时间', '出资比例',
    '加入', '流程', '沟通', '联系', '洽谈', '对接', '步骤',
    '阶段', '初衷', '事宜', '签约流程', '沟通流程',
    '远程', '居家', '在家', '兼职', '全职', '团队', '人数', '规模',
]


# "下一步" 相关提问 → 引导加企业微信
NEXT_STEP_REPLY = '请加企业微信详聊，发相关资料~'

NEXT_STEP_PATTERNS = [
    '下一步', '接下来', '然后呢', '然后做什么', '我要做什么',
    '需要我做什么', '需要做什么', '怎么做', '如何加入', '如何参与',
    '怎么加入', '怎么参与', '加入流程', '签约流程', '怎么签约',
    '如何签约', '联系谁', '怎么联系', '如何联系', '加微信',
]


def _is_next_step_query(query: str) -> bool:
    """检测是否为 '下一步做什么' 类提问"""
    for pattern in NEXT_STEP_PATTERNS:
        if pattern in query:
            return True
    return False


def is_query_relevant(query: str) -> bool:
    """快速判断用户问题是否与文档主题相关"""
    for kw in DOC_TOPICS:
        if kw in query:
            return True
    return False


# ==================== 文件意图识别 ====================

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

# 关键词 → (文件名列表, 提示语)
FILE_INTENT_MAP = {
    '合作模式简介': {
        'keywords': ['合作模式简介', '合作模式', '模式简介'],
        'files': ['1 合作模式简介.doc'],
        'label': '《合作模式简介》',
    },
    '项目简介': {
        'keywords': ['项目简介'],
        'files': ['2 项目简介 完全.doc'],
        'label': '《项目简介》',
    },
    '入伙合同': {
        'keywords': ['入伙合同', '入伙合同'],
        'files': ['1 基础通用 第34版_入伙合同.doc'],
        'label': '《入伙合同》',
    },
    '分红': {
        'keywords': ['分红文件', '分红资料', '分红相关文件', '分红相关资料', '分红基数文件', '分红方式文件', '分红比率文件'],
        'files': ['21 分红基数-常用 第34版.doc', '31 分红方式-比率 第34版.doc'],
        'label': '分红相关文件（分红基数+分红方式）',
    },
}

# 自动附带文件: 当用户提到分红相关问题时，自动发送分红文件（不跳过RAG）
AUTO_ATTACH_MAP = {
    '分红': {
        'trigger_keywords': ['分红', '分红权', '分红比率', '分红基数', '分红方式', '收益'],
        'files': ['21 分红基数-常用 第34版.doc', '31 分红方式-比率 第34版.doc'],
        'label': '分红相关文件（分红基数+分红方式）',
    },
}


def detect_file_intent(query: str) -> list[str]:
    """
    检测用户是否在索要文件，返回匹配的意图 key 列表
    优先级: 合作模式简介 > 项目简介 > 入伙合同 > 分红
    """
    matched = []
    for key, cfg in FILE_INTENT_MAP.items():
        for kw in cfg['keywords']:
            if kw in query:
                matched.append(key)
                break
    return matched


def detect_auto_attach(query: str, sent_files: set) -> list[str]:
    """
    检测是否需要自动附带文件（不跳过RAG，回答问题的同时附带文件）
    返回需要自动附带的文件绝对路径列表
    """
    files_to_attach = []
    for key, cfg in AUTO_ATTACH_MAP.items():
        for kw in cfg['trigger_keywords']:
            if kw in query:
                # 检查文件是否已发送过
                for fname in cfg['files']:
                    if fname not in sent_files:
                        abs_path = os.path.join(DATA_DIR, fname)
                        if os.path.exists(abs_path):
                            files_to_attach.append(abs_path)
                break
    return files_to_attach


# ==================== Session 管理 ====================

MAX_TURNS = 5  # 滑动窗口: 最多保留5轮

# 用户接入时自动发送的欢迎语
WELCOME_MSG = (
    '你好!先做基本说明，细节可再问哈:\n'
    '我们是谁：自研互联网项目，O2O模式，40余人团队（含12位资深成员）。全员合伙制，远程协作，文化自由，非外包，无需出资。\n\n'
    '收益方式：收益完全与项目绑定，需等项目产生盈利后方可分红,分红至法定退休年龄。分红透明可查，逾期付滞纳金。项目不承诺盈利，最坏情况为劳务无回报(无工资)\n\n'
    '当前招聘：产品、Java架构、算法、APP开发、测试运维等。\n\n'
    '工作形式：远程兼职，时间自主。\n\n'
    '加入流程（共10步）：\n'
    '索《合作模式简介》→认可后索《项目简介》→有意向索《入伙合同》→沟通条款→明确意向后提交简历+项目资料→技术审核（3天内联系）→视频面谈→提交签约资料→线上签约→入群工作。\n\n'
    '有兴趣请加企业微信，先要《合作模式简介》，细节随时问我哈。'
)

# 每次回答结尾追加的引导语
FOLLOW_UP_MSG = (
    '\n\n还有什么想了解的吗？如果觉得合适的话，可以加企微发相关资料~'
)


class RAGSession:
    """
    用户会话管理
    - session_id 隔离
    - 对话记录持久化到 data/use/{session_id}.txt (仅问答内容)
    - 滑动窗口 5 轮
    - 追问循环 (最多2次)
    - 人工触发
    - 新用户自动发送欢迎语
    """

    def __init__(self, session_id: str = None):
        self.session_id = session_id or str(uuid.uuid4())[:8]
        self.history = []  # [{role, content}]
        self.clarify_count = 0  # 当前连续追问次数
        self.created_at = time.strftime('%Y-%m-%d %H:%M:%S')
        self.is_new = True  # 标记是否为新 session,首次返回后置 False
        self.sent_files = set()  # 已发送的文件名集合
        os.makedirs(SESSION_DIR, exist_ok=True)
        self._save_path = os.path.join(SESSION_DIR, f'{self.session_id}.txt')
        # 自动写入欢迎语
        self._add_msg('assistant', WELCOME_MSG)

    def _add_msg(self, role: str, content: str):
        """添加消息到历史，执行滑动窗口淘汰（始终保留首条欢迎语）"""
        self.history.append({'role': role, 'content': content})
        # 滑动窗口: 保留欢迎语 + 最近 MAX_TURNS 轮
        max_msgs = MAX_TURNS * 2 + 1  # +1 给欢迎语留位
        if len(self.history) > max_msgs:
            self.history = [self.history[0]] + self.history[-(max_msgs - 1):]
        self._save()

    def _save(self):
        """保存对话记录到 txt 文件 (仅问答内容)"""
        lines = []
        for m in self.history:
            if m['role'] == 'user':
                lines.append(f"用户: {m['content']}")
            elif m['role'] == 'assistant':
                lines.append(f"助手: {m['content']}")
            elif m['role'] == 'system':
                lines.append(f"系统: {m['content']}")
        with open(self._save_path, 'w', encoding='utf-8') as f:
            f.write('\n\n'.join(lines))

    def _build_context_query(self, query: str) -> str:
        """结合历史对话构建上下文查询（处理指代消解）"""
        # 提取最近的问答对
        qa_pairs = []
        for i, m in enumerate(self.history):
            if m['role'] == 'user':
                # 找对应的回答
                for j in range(i + 1, len(self.history)):
                    if self.history[j]['role'] == 'assistant':
                        qa_pairs.append({
                            'q': m['content'],
                            'a': self.history[j]['content'][:100]  # 截断回答
                        })
                        break

        if len(qa_pairs) <= 1:
            return query

        # 只用最近1轮对话作为上下文，用于检索
        last_qa = qa_pairs[-2] if len(qa_pairs) >= 2 else None
        if last_qa:
            # 提取关键词拼接，不显示原始上下文
            return f"{last_qa['q']} {query}"
        return query

    def chat(self, query: str) -> dict:
        """
        处理用户问题
        返回: {status, answer, need_human, session_id}
        """
        # 边界检测: 不相关问题直接拦截
        if not is_query_relevant(query):
            self._add_msg('user', query)
            reply = '请咨询相关问题。'
            self._add_msg('assistant', reply)
            return {
                'status': 'out_of_scope',
                'answer': reply,
                'need_human': False,
                'session_id': self.session_id,
            }

        # 文件意图识别
        file_intent = self._check_file_intent(query)

        self._add_msg('user', query)
        context_query = self._build_context_query(query)
        result = search_with_split(context_query)

        if result['status'] == 'answered':
            answer = result['answer']
            if file_intent['already_sent']:
                answer += '\n\n' + '\n'.join(file_intent['already_sent'])
            answer += FOLLOW_UP_MSG
            self._add_msg('assistant', answer)
            resp = {
                'status': 'answered',
                'answer': answer,
                'need_human': False,
                'session_id': self.session_id,
                'sub_questions': result.get('sub_questions', []),
            }
            if file_intent['files_to_send']:
                resp['files'] = file_intent['files_to_send']
            return resp

        # 无结果 → 追问（返回answered，不暴露need_clarify）
        clarify_msg = generate_clarification(query, self._get_qa_pairs())
        self._add_msg('assistant', clarify_msg)
        return {
            'status': 'answered',
            'answer': clarify_msg,
            'need_human': False,
            'session_id': self.session_id,
        }

    def _check_file_intent(self, query: str) -> dict:
        """
        检测文件意图，返回 {files_to_send, already_sent, intent_label}
        files_to_send: 本次需要发送的文件绝对路径列表
        already_sent: 本次请求但已发过的文件提示列表 (去重)
        """
        intents = detect_file_intent(query)
        files_to_send = []
        already_sent = []
        intent_labels = []

        for intent_key in intents:
            cfg = FILE_INTENT_MAP[intent_key]
            intent_labels.append(cfg['label'])
            new_files = []
            for fname in cfg['files']:
                abs_path = os.path.join(DATA_DIR, fname)
                if fname in self.sent_files:
                    continue  # 已发过，跳过
                elif os.path.exists(abs_path):
                    new_files.append(abs_path)
                    self.sent_files.add(fname)
            if new_files:
                files_to_send.extend(new_files)
            else:
                # 该意图下所有文件都已发过
                already_sent.append(f'{cfg["label"]}之前已发送过了哦')

        return {
            'files_to_send': files_to_send,
            'already_sent': list(set(already_sent)),  # 去重
            'intent_label': '、'.join(intent_labels) if intent_labels else '',
        }

    def chat_with_retry(self, query: str, max_clarify: int = 2) -> dict:
        """
        对话流程：意图识别 → 检索 → (无结果)追问 → 用户补充 → 再检索 → (仍无果)触发人工
        max_clarify: 最多追问次数，超过触发人工
        """
        # 快速路径: "下一步做什么" → 引导加企业微信
        if _is_next_step_query(query):
            self._add_msg('user', query)
            reply = NEXT_STEP_REPLY
            self._add_msg('assistant', reply)
            self.clarify_count = 0
            return {
                'status': 'answered',
                'answer': reply,
                'need_human': False,
                'session_id': self.session_id,
            }

        # 边界检测
        if not is_query_relevant(query):
            self._add_msg('user', query)
            reply = '请咨询相关问题。'
            self._add_msg('assistant', reply)
            self.clarify_count = 0  # 重置
            return {
                'status': 'out_of_scope',
                'answer': reply,
                'need_human': False,
                'session_id': self.session_id,
            }

        # 文件意图识别
        file_intent = self._check_file_intent(query)

        # 快速路径: 命中文件意图且有新文件 → 直接返回,跳过RAG(省10-15秒)
        if file_intent['files_to_send']:
            self._add_msg('user', query)
            reply = f"好的，这是{file_intent['intent_label']}，请查收。"
            if file_intent['already_sent']:
                reply += '\n\n' + '\n'.join(file_intent['already_sent'])
            reply += FOLLOW_UP_MSG
            self._add_msg('assistant', reply)
            self.clarify_count = 0
            return {
                'status': 'answered',
                'answer': reply,
                'need_human': False,
                'session_id': self.session_id,
                'files': file_intent['files_to_send'],
            }

        # 快速路径: 文件意图命中但全部已发过 → 也跳过RAG
        if file_intent['intent_label'] and not file_intent['files_to_send']:
            self._add_msg('user', query)
            reply = '\n'.join(file_intent['already_sent'])
            reply += FOLLOW_UP_MSG
            self._add_msg('assistant', reply)
            self.clarify_count = 0
            return {
                'status': 'answered',
                'answer': reply,
                'need_human': False,
                'session_id': self.session_id,
            }

        # 非文件意图 → 走正常RAG流程
        # 检测是否需要自动附带文件（如分红问题自动附带分红文件）
        auto_attach_files = detect_auto_attach(query, self.sent_files)

        self._add_msg('user', query)
        context_query = self._build_context_query(query)
        result = search_with_split(context_query)

        # 检索成功 → 追加文件信息
        if result['status'] == 'answered':
            self.clarify_count = 0
            answer = result['answer']

            # 自动附带文件提示
            if auto_attach_files:
                for f in auto_attach_files:
                    self.sent_files.add(os.path.basename(f))
                answer += '\n\n另外，这是分红相关文件，请一并查看。'

            answer += FOLLOW_UP_MSG
            self._add_msg('assistant', answer)
            resp = {
                'status': 'answered',
                'answer': answer,
                'need_human': False,
                'session_id': self.session_id,
                'sub_questions': result.get('sub_questions', []),
            }
            if auto_attach_files:
                resp['files'] = auto_attach_files
            return resp

        # 检索失败
        self.clarify_count += 1

        # 还可以追问（返回answered，不暴露need_clarify）
        if self.clarify_count <= max_clarify:
            clarify_msg = generate_clarification(query, self._get_qa_pairs())
            self._add_msg('assistant', clarify_msg)
            return {
                'status': 'answered',
                'answer': clarify_msg,
                'need_human': False,
                'session_id': self.session_id,
            }

        # 超过追问次数 → 触发人工
        human_msg = '抱歉，多次检索仍未找到匹配信息。已转接人工客服，请稍候。'
        self._add_msg('system', human_msg)
        self.clarify_count = 0  # 重置
        return {
            'status': 'need_human',
            'answer': human_msg,
            'need_human': True,
            'session_id': self.session_id,
            'chat_log': self._save_path,
        }

    def _get_qa_pairs(self) -> list:
        """提取历史中的问答对"""
        pairs = []
        for i, m in enumerate(self.history):
            if m['role'] == 'user':
                for j in range(i + 1, len(self.history)):
                    if self.history[j]['role'] == 'assistant':
                        pairs.append({'q': m['content'], 'a': self.history[j]['content'][:200]})
                        break
        return pairs


# ==================== 快捷函数 ====================

def create_session(session_id: str = None) -> RAGSession:
    """创建新会话"""
    return RAGSession(session_id)


# ==================== CLI 测试 ====================

if __name__ == '__main__':
    print("=" * 60)
    print("  RAG Pipeline 端到端测试")
    print("=" * 60)

    warmup()

    # 测试1: 正常问答
    print(f"\n{'─' * 60}")
    print("测试1: 正常问答")
    s1 = create_session('test_001')
    r1 = s1.chat('退伙时分红怎么处理')
    print(f"状态: {r1['status']}")
    print(f"回答: {r1['answer'][:150]}")

    # 测试2: 边界检测 (不相关问题)
    print(f"\n{'─' * 60}")
    print("测试2: 边界检测")
    s2 = create_session('test_002')
    r2 = s2.chat('今天天气怎么样')
    print(f"状态: {r2['status']}")
    print(f"回答: {r2['answer']}")

    # 测试3: 无结果追问
    print(f"\n{'─' * 60}")
    print("测试3: 无结果追问")
    s3 = create_session('test_003')
    r3 = s3.chat_with_retry('外星人怎么加入')
    print(f"状态: {r3['status']}")
    print(f"回答: {r3['answer'][:100]}")

    # 测试4: 多轮对话 + 滑动窗口
    print(f"\n{'─' * 60}")
    print("测试4: 多轮对话")
    s4 = create_session('test_004')
    r4a = s4.chat('分红比率怎么定')
    print(f"第1轮: {r4a['status']}")
    r4b = s4.chat('我说的是不同级别')
    print(f"第2轮: {r4b['status']}")

    # 测试5: 人工触发 (追问2次后)
    print(f"\n{'─' * 60}")
    print("测试5: 追问2次后触发人工")
    s5 = create_session('test_005')
    # 第1次: 无关问题被边界拦截
    r5a = s5.chat_with_retry('外星人怎么加入地球')
    print(f"  第1次: {r5a['status']}")
    # 第2次: 用户补充后仍无结果
    r5b = s5.chat_with_retry('我想加入你们但不知道流程')
    print(f"  第2次: {r5b['status']}, attempt={r5b.get('attempt', '-')}")
    # 第3次: 触发人工
    r5c = s5.chat_with_retry('到底怎么加入啊')
    print(f"  第3次: {r5c['status']}, need_human={r5c.get('need_human')}")
    if r5c.get('chat_log'):
        print(f"  对话记录: {r5c['chat_log']}")

    # 测试6: 多问题拆分 + 并行检索
    print(f"\n{'─' * 60}")
    print("测试6: 多问题拆分")
    s6 = create_session('test_006')
    r6 = s6.chat('退伙时分红怎么处理，以及不同级别的分红比率是多少')
    print(f"状态: {r6['status']}")
    print(f"子问题: {r6.get('sub_questions', [])}")
    print(f"回答: {r6['answer'][:200]}")

    # 内存检查
    print(f"\n{'─' * 60}")
    print("内存状态:")
    mem = get_memory_usage()
    for k, v in mem.items():
        print(f"  {k}: {v}")
