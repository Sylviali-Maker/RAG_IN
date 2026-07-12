"""
Chunk 质量验证 + BM25 检索评测脚本
加载所有 chunks JSON，验证切块质量，用 BM25 做检索测试，输出自动化指标。
"""
import json
import os
import re
from collections import defaultdict
from typing import List, Dict, Tuple

# === 配置 ===
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')

CHUNK_FILES = [
    'contract_chunks.json',
    'project_intro_chunks.json',
    'fenhong_jishu_chunks.json',
    'fenhong_fangshi_chunks.json',
]

# 评测查询集：(query, expected_keywords)
# 关键词来自文档实际内容，用于判断检索结果是否命中
EVAL_QUERIES = [
    # 基础通用 - 入伙合同
    ("合伙人的保密义务是什么", ["保密", "商业秘密"]),
    ("竞业禁止补偿金怎么算", ["竞业禁止", "补偿"]),
    ("奖励措施有哪些", ["奖励"]),
    ("惩罚措施有哪些", ["惩罚"]),
    ("退伙时分红怎么处理", ["退伙", "分红"]),
    ("合伙人级别有哪些", ["级别", "合伙人"]),
    ("团队使命是什么", ["团队使命"]),
    ("甲方的权利和义务", ["甲方", "权利", "义务"]),
    ("乙方的权利和义务", ["乙方", "权利", "义务"]),
    ("冬眠机制是什么", ["冬眠"]),
    # 项目简介
    ("公司做什么项目", ["项目", "模式"]),
    ("公司模式是什么", ["O2O", "模式"]),
    # 分红基数
    ("分红基数怎么计算", ["分红", "基数"]),
    ("分红基数包括哪些", ["分红", "基数"]),
    # 分红方式
    ("分红比率怎么定", ["分红", "比率"]),
    ("分红方式有哪些", ["分红", "方式"]),
    ("不同级别的分红比率", ["级别", "分红", "比率"]),
]

# jieba 分词
try:
    import jieba
    jieba.setLogLevel(20)
    def tokenize(text: str) -> List[str]:
        return [w for w in jieba.cut(text) if len(w.strip()) > 0]
except ImportError:
    def tokenize(text: str) -> List[str]:
        return text.split()


def load_all_chunks() -> List[Dict]:
    """加载所有 chunks JSON 文件"""
    all_chunks = []
    for fname in CHUNK_FILES:
        path = os.path.join(OUTPUT_DIR, fname)
        if not os.path.exists(path):
            print(f"  跳过: {fname} (不存在)")
            continue
        with open(path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
        print(f"  {fname}: {len(chunks)} chunks")
        all_chunks.extend(chunks)
    return all_chunks


def check_chunk_quality(chunks: List[Dict]) -> Dict:
    """验证切块质量"""
    issues = []
    stats = {
        'total': len(chunks),
        'empty': 0,
        'too_short': 0,    # < 50 字符
        'too_long': 0,     # > 3000 字符
        'type_counts': defaultdict(int),
        'lengths': [],
        'table_html': 0,
    }

    for i, chunk in enumerate(chunks):
        content = chunk.get('content', '')
        meta = chunk.get('metadata', {})
        ctype = meta.get('type', 'unknown')

        stats['type_counts'][ctype] += 1
        stats['lengths'].append(len(content))

        if not content or not content.strip():
            stats['empty'] += 1
            issues.append(f"  [{i+1}] 空内容")

        if len(content) < 50:
            stats['too_short'] += 1
            issues.append(f"  [{i+1}] 过短 ({len(content)} 字符): {content[:40]}")

        if len(content) > 3000:
            stats['too_long'] += 1
            issues.append(f"  [{i+1}] 过长 ({len(content)} 字符)")

        if meta.get('format') == 'html':
            stats['table_html'] += 1

    # 长度分布
    lengths = stats['lengths']
    if lengths:
        stats['avg_len'] = sum(lengths) / len(lengths)
        stats['min_len'] = min(lengths)
        stats['max_len'] = max(lengths)
        # 中位数
        sorted_lens = sorted(lengths)
        stats['median_len'] = sorted_lens[len(sorted_lens) // 2]

    return stats, issues


def simple_bm25_search(query: str, chunks: List[Dict], k1: float = 1.5, b: float = 0.75, top_k: int = 5) -> List[Tuple[int, float]]:
    """简易 BM25 检索"""
    query_tokens = tokenize(query)
    doc_tokens_list = [tokenize(c['content']) for c in chunks]
    n_docs = len(chunks)

    # 文档频率
    df = defaultdict(int)
    for doc_tokens in doc_tokens_list:
        for t in set(doc_tokens):
            df[t] += 1

    # 平均文档长度
    avg_dl = sum(len(dt) for dt in doc_tokens_list) / max(n_docs, 1)

    scores = []
    for idx, doc_tokens in enumerate(doc_tokens_list):
        dl = len(doc_tokens)
        tf = defaultdict(int)
        for t in doc_tokens:
            tf[t] += 1

        score = 0.0
        for qt in query_tokens:
            if qt not in tf:
                continue
            doc_tf = tf[qt]
            doc_df = df.get(qt, 1)
            idf = max(0, 1) if doc_df == 0 else __import__('math').log((n_docs - doc_df + 0.5) / (doc_df + 0.5) + 1)
            tf_norm = (doc_tf * (k1 + 1)) / (doc_tf + k1 * (1 - b + b * dl / max(avg_dl, 1)))
            score += idf * tf_norm

        scores.append((idx, score))

    scores.sort(key=lambda x: -x[1])
    return scores[:top_k]


def eval_retrieval(chunks: List[Dict], queries: List[Tuple[str, List[str]]]) -> Dict:
    """评测检索质量"""
    results = {
        'total_queries': len(queries),
        'covered': 0,       # Top-5 中至少有 1 个包含关键词
        'top1_hit': 0,      # Top-1 包含关键词
        'top3_hit': 0,      # Top-3 中至少有 1 个包含关键词
        'details': [],
    }

    for query, keywords in queries:
        top_results = simple_bm25_search(query, chunks, top_k=5)
        top_contents = [chunks[idx]['content'].lower() for idx, _ in top_results if idx < len(chunks)]

        # 检查关键词命中
        def contains_keywords(text, kws):
            return any(kw.lower() in text for kw in kws)

        top1_ok = len(top_contents) > 0 and contains_keywords(top_contents[0], keywords)
        top3_ok = any(contains_keywords(c, keywords) for c in top_contents[:3])
        top5_ok = any(contains_keywords(c, keywords) for c in top_contents)

        if top1_ok:
            results['top1_hit'] += 1
        if top3_ok:
            results['top3_hit'] += 1
        if top5_ok:
            results['covered'] += 1

        status = "✅" if top5_ok else "❌"
        results['details'].append({
            'query': query,
            'keywords': keywords,
            'top1_ok': top1_ok,
            'top3_ok': top3_ok,
            'top5_ok': top5_ok,
            'top1_preview': top_contents[0][:60] if top_contents else '',
        })

    # 计算指标
    n = results['total_queries']
    results['coverage'] = results['covered'] / n * 100 if n else 0
    results['top1_precision'] = results['top1_hit'] / n * 100 if n else 0
    results['top3_precision'] = results['top3_hit'] / n * 100 if n else 0

    return results


def main():
    print("=" * 60)
    print("Chunk 质量验证 + BM25 检索评测")
    print("=" * 60)

    # 1. 加载数据
    print("\n📦 加载 Chunks:")
    chunks = load_all_chunks()
    print(f"  合计: {len(chunks)} chunks")

    # 2. 质量检查
    print("\n🔍 切块质量检查:")
    stats, issues = check_chunk_quality(chunks)
    print(f"  总块数: {stats['total']}")
    print(f"  空内容: {stats['empty']}")
    print(f"  过短 (<50字符): {stats['too_short']}")
    print(f"  过长 (>3000字符): {stats['too_long']}")
    print(f"  表格 (HTML): {stats['table_html']}")
    print(f"  平均长度: {stats.get('avg_len', 0):.0f} 字符")
    print(f"  中位长度: {stats.get('median_len', 0)} 字符")
    print(f"  最短: {stats.get('min_len', 0)} 字符 / 最长: {stats.get('max_len', 0)} 字符")
    print(f"  类型分布: {dict(stats['type_counts'])}")

    if issues:
        print(f"\n⚠️ 问题 ({len(issues)} 项):")
        for issue in issues[:10]:
            print(issue)
        if len(issues) > 10:
            print(f"  ... 还有 {len(issues)-10} 项")
    else:
        print("  ✅ 无问题")

    # 3. 检索评测
    print("\n🔎 BM25 检索评测:")
    print(f"  评测查询数: {len(EVAL_QUERIES)}")
    eval_results = eval_retrieval(chunks, EVAL_QUERIES)

    print(f"\n  ┌─────────────┬─────────┐")
    print(f"  │ 指标        │ 值      │")
    print(f"  ├─────────────┼─────────┤")
    print(f"  │ 覆盖率 Top5 │ {eval_results['coverage']:5.1f}%  │")
    print(f"  │ Top-1 精确率│ {eval_results['top1_precision']:5.1f}%  │")
    print(f"  │ Top-3 精确率│ {eval_results['top3_precision']:5.1f}%  │")
    print(f"  └─────────────┴─────────┘")

    print(f"\n  查询详情:")
    for d in eval_results['details']:
        s1 = "✅" if d['top1_ok'] else "❌"
        s3 = "✅" if d['top3_ok'] else "❌"
        s5 = "✅" if d['top5_ok'] else "❌"
        print(f"  {s1} {s3} {s5}  {d['query']}")
        if not d['top5_ok']:
            print(f"          关键词: {d['keywords']}")
            print(f"          Top1: {d['top1_preview']}")


if __name__ == '__main__':
    main()
