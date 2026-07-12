"""
BGE-M3 Embedding + BGE-Reranker-v2-M3 双阶段检索评测
第一阶段: BGE-M3 dense embedding → NumPy 余弦 Top-K
第二阶段: bge-reranker-v2-m3 cross-encoder 精排
"""
import json
import os
import time
import numpy as np

# === 路径 ===
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')

CHUNK_FILES = [
    'contract_chunks.json',
    'project_intro_chunks.json',
    'fenhong_jishu_chunks.json',
    'fenhong_fangshi_chunks.json',
]

# Embedding 模型
EMBED_MODEL = os.path.join(os.path.dirname(__file__), 'models', 'bge-m3')
# Reranker 模型
RERANK_MODEL = os.path.join(os.path.dirname(__file__), 'models', 'bge-reranker-v2-m3')

# Oracle 查询集: (query, expected_chunk_indices, 说明)
ORACLE_QUERIES = [
    ("合伙人的保密义务", [4, 5], "合同保密条款"),
    ("竞业禁止补偿金怎么算", [5], "竞业禁止"),
    ("奖励措施有哪些", [10, 11], "奖励措施章节"),
    ("惩罚措施有哪些", [13, 14, 15], "惩罚措施表格"),
    ("合伙人级别有哪些", [1], "级别表格"),
    ("退伙时分红怎么处理", [5], "退伙条款"),
    ("团队使命是什么", [9], "初衷期望"),
    ("甲方的权利和义务", [3], "甲方权责"),
    ("乙方的权利和义务", [4], "乙方权责"),
    ("冬眠机制是什么", [20], "冬眠/共享办公"),
    ("公司做什么项目", [33, 34], "项目简介"),
    ("公司模式是什么", [33], "O2O模式"),
    ("分红基数怎么计算", [34, 35], "分红基数文档"),
    ("分红基数包括哪些", [35], "分红基数表格"),
    ("分红比率怎么定", [46, 47], "分红方式文档"),
    ("不同级别的分红比率", [46], "级别分红"),
    ("修正措施是什么", [47], "修正措施"),
]


def load_all_chunks():
    chunks = []
    for fname in CHUNK_FILES:
        path = os.path.join(OUTPUT_DIR, fname)
        if not os.path.exists(path):
            continue
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        chunks.extend(data)
    return chunks


def eval_stage(name, details, total):
    """计算并打印某一阶段的指标"""
    top1 = sum(1 for d in details if d['top1_ok'])
    top3 = sum(1 for d in details if d['top3_ok'])
    top5 = sum(1 for d in details if d['top5_ok'])
    print(f"\n  📊 {name} 指标 ({total} 条查询):")
    print(f"  Top-1: {top1}/{total} = {top1/total*100:.1f}%")
    print(f"  Top-3: {top3}/{total} = {top3/total*100:.1f}%")
    print(f"  Top-5: {top5}/{total} = {top5/total*100:.1f}%")
    return {'top1': top1/total*100, 'top3': top3/total*100, 'top5': top5/total*100}


def main():
    print("=" * 65)
    print("  BGE-M3 + Reranker 双阶段检索评测")
    print("=" * 65)

    # 1. 加载 chunks
    chunks = load_all_chunks()
    texts = [c['content'] for c in chunks]
    n_chunks = len(chunks)
    print(f"\n📦 加载: {n_chunks} chunks")

    # 2. BGE-M3 Embedding
    print(f"\n{'─' * 65}")
    print(f"  第一阶段: BGE-M3 Dense Embedding")
    print(f"{'─' * 65}")

    from sentence_transformers import SentenceTransformer

    print(f"  加载模型: {EMBED_MODEL}")
    t0 = time.time()
    embed_model = SentenceTransformer(EMBED_MODEL, device='cpu')
    print(f"  模型加载: {time.time()-t0:.1f}s")

    # 编码 chunks
    print(f"  编码 {n_chunks} 个 chunks...")
    t0 = time.time()
    # bge-m3 建议加前缀: "Represent this sentence for retrieval: "
    chunk_texts = ["Represent this sentence for retrieval: " + t for t in texts]
    chunk_embs = embed_model.encode(chunk_texts, normalize_embeddings=True, show_progress_bar=False, batch_size=8)
    print(f"  编码耗时: {time.time()-t0:.1f}s  维度: {chunk_embs.shape}")

    # 编码 queries
    queries = [q for q, _, _ in ORACLE_QUERIES]
    query_texts = ["Represent this sentence for retrieval: " + q for q in queries]
    print(f"  编码 {len(queries)} 条查询...")
    t0 = time.time()
    query_embs = embed_model.encode(query_texts, normalize_embeddings=True, show_progress_bar=False)
    print(f"  编码耗时: {time.time()-t0:.1f}s")

    # Dense 检索 Top-10
    dense_details = []
    for i, (query, expected_ids, desc) in enumerate(ORACLE_QUERIES):
        scores = chunk_embs @ query_embs[i]
        top_idx = np.argsort(scores)[::-1][:10]

        top1_ok = int(top_idx[0]) in expected_ids
        top3_ok = any(int(top_idx[j]) in expected_ids for j in range(min(3, len(top_idx))))
        top5_ok = any(int(top_idx[j]) in expected_ids for j in range(min(5, len(top_idx))))

        dense_details.append({
            'query': query, 'desc': desc, 'expected': expected_ids,
            'top1_idx': int(top_idx[0]), 'top1_score': float(scores[top_idx[0]]),
            'top1_ok': top1_ok, 'top3_ok': top3_ok, 'top5_ok': top5_ok,
            'top10_idx': [int(x) for x in top_idx],
        })

    for d in dense_details:
        s1 = "✅" if d['top1_ok'] else "❌"
        s3 = "✅" if d['top3_ok'] else "❌"
        s5 = "✅" if d['top5_ok'] else "❌"
        print(f"  {s1}{s3}{s5} [{d['top1_score']:.3f}] {d['query']:<20s} → chunk[{d['top1_idx']}]")

    dense_metrics = eval_stage("Dense Embedding", dense_details, len(ORACLE_QUERIES))

    # 3. Reranker 精排
    print(f"\n{'─' * 65}")
    print(f"  第二阶段: BGE-Reranker-v2-M3 精排")
    print(f"{'─' * 65}")

    from sentence_transformers import CrossEncoder

    print(f"  加载模型: {RERANK_MODEL}")
    t0 = time.time()
    reranker = CrossEncoder(RERANK_MODEL, max_length=512, device='cpu')
    print(f"  模型加载: {time.time()-t0:.1f}s")

    rerank_details = []
    for i, (query, expected_ids, desc) in enumerate(ORACLE_QUERIES):
        # 取 Dense Top-10 候选
        candidates = dense_details[i]['top10_idx']

        # 构造 (query, chunk) 对
        pairs = [(query, texts[idx]) for idx in candidates]

        # Reranker 打分
        t0 = time.time()
        scores = reranker.predict(pairs, show_progress_bar=False)
        rerank_time = time.time() - t0

        # 按 reranker 分数重排
        scored = list(zip(candidates, scores))
        scored.sort(key=lambda x: -x[1])
        reranked_idx = [idx for idx, _ in scored]

        top1_ok = reranked_idx[0] in expected_ids
        top3_ok = any(reranked_idx[j] in expected_ids for j in range(min(3, len(reranked_idx))))
        top5_ok = any(reranked_idx[j] in expected_ids for j in range(min(5, len(reranked_idx))))

        rerank_details.append({
            'query': query, 'desc': desc, 'expected': expected_ids,
            'top1_idx': reranked_idx[0], 'top1_score': float(scored[0][1]),
            'top1_ok': top1_ok, 'top3_ok': top3_ok, 'top5_ok': top5_ok,
            'rerank_time': rerank_time,
        })

    for d in rerank_details:
        s1 = "✅" if d['top1_ok'] else "❌"
        s3 = "✅" if d['top3_ok'] else "❌"
        s5 = "✅" if d['top5_ok'] else "❌"
        print(f"  {s1}{s3}{s5} [{d['top1_score']:.2f}] {d['query']:<20s} → chunk[{d['top1_idx']}]  ({d['rerank_time']*1000:.0f}ms)")

    rerank_metrics = eval_stage("Dense + Rerank", rerank_details, len(ORACLE_QUERIES))

    # 4. 对比总结
    print(f"\n{'=' * 65}")
    print(f"  对比总结")
    print(f"{'=' * 65}")
    print(f"  {'指标':<12s} {'stella-base':<14s} {'BGE-M3':<14s} {'BGE-M3+Rerank':<14s}")
    print(f"  {'─'*12} {'─'*14} {'─'*14} {'─'*14}")
    print(f"  {'Top-1':<12s} {'29.4%':<14s} {dense_metrics['top1']:.1f}%{'':<8s} {rerank_metrics['top1']:.1f}%")
    print(f"  {'Top-3':<12s} {'41.2%':<14s} {dense_metrics['top3']:.1f}%{'':<8s} {rerank_metrics['top3']:.1f}%")
    print(f"  {'Top-5':<12s} {'47.1%':<14s} {dense_metrics['top5']:.1f}%{'':<8s} {rerank_metrics['top5']:.1f}%")

    # 5. 失败查询分析
    print(f"\n  ❌ 仍然失败的查询 (Rerank Top-1 未命中):")
    for d in rerank_details:
        if not d['top1_ok']:
            exp_str = str(d['expected'])
            print(f"    {d['query']:<20s} 期望={exp_str} 实际=chunk[{d['top1_idx']}]")


if __name__ == '__main__':
    main()
