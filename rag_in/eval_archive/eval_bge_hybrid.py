"""
BGE-M3 Hybrid (Sparse + Dense) + Reranker 评测
利用 BGE-M3 三合一能力: dense 向量 + sparse 词频 + ColBERT 多向量
"""
import json
import os
import time
import numpy as np

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')
CHUNK_FILES = [
    'contract_chunks.json',
    'project_intro_chunks.json',
    'fenhong_jishu_chunks.json',
    'fenhong_fangshi_chunks.json',
]
EMBED_MODEL = os.path.join(os.path.dirname(__file__), 'models', 'bge-m3')
RERANK_MODEL = os.path.join(os.path.dirname(__file__), 'models', 'bge-reranker-v2-m3')

# 修正后的 Oracle 查询集
ORACLE_QUERIES = [
    ("合伙人的保密义务", [3, 4]),
    ("竞业禁止补偿金怎么算", [5]),
    ("奖励措施有哪些", [10, 11]),
    ("惩罚措施有哪些", [12, 13, 14, 15]),
    ("合伙人级别有哪些", [1]),
    ("退伙时分红怎么处理", [40, 43]),
    ("团队使命是什么", [5]),
    ("甲方的权利和义务", [2, 3]),
    ("乙方的权利和义务", [3, 4]),
    ("冬眠机制是什么", [20]),
    ("公司做什么项目", [27, 31]),
    ("公司模式是什么", [33]),
    ("分红基数怎么计算", [34, 35]),
    ("分红基数包括哪些", [34, 35]),
    ("分红比率怎么定", [39, 40]),
    ("不同级别的分红比率", [43]),
    ("修正措施是什么", [12, 48]),
]


def main():
    print("=" * 65)
    print("  BGE-M3 Hybrid (Sparse+Dense) + Reranker 评测")
    print("=" * 65)

    # 加载 chunks
    chunks = []
    for fname in CHUNK_FILES:
        path = os.path.join(OUTPUT_DIR, fname)
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                chunks.extend(json.load(f))
    texts = [c['content'] for c in chunks]
    n_chunks = len(chunks)
    print(f"\n📦 加载: {n_chunks} chunks")

    # === 第一阶段: BGE-M3 Hybrid ===
    print(f"\n{'─' * 65}")
    print(f"  第一阶段: BGE-M3 Hybrid (Sparse + Dense)")
    print(f"{'─' * 65}")

    from FlagEmbedding import BGEM3FlagModel

    print(f"  加载模型: {EMBED_MODEL}")
    t0 = time.time()
    model = BGEM3FlagModel(EMBED_MODEL, use_fp16=False)
    print(f"  模型加载: {time.time()-t0:.1f}s")

    # 编码 chunks (返回 dense + sparse + colbert)
    print(f"  编码 {n_chunks} 个 chunks (hybrid)...")
    t0 = time.time()
    chunk_outputs = model.encode(
        texts,
        batch_size=4,
        max_length=8192,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    print(f"  编码耗时: {time.time()-t0:.1f}s")

    # 编码 queries
    queries = [q for q, _ in ORACLE_QUERIES]
    print(f"  编码 {len(queries)} 条查询 (hybrid)...")
    t0 = time.time()
    query_outputs = model.encode(
        queries,
        batch_size=8,
        max_length=512,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    print(f"  编码耗时: {time.time()-t0:.1f}s")

    # Hybrid 检索: dense + sparse 加权融合
    print(f"\n  Hybrid 检索 (dense + sparse 融合):")
    dense_embs = np.array(chunk_outputs['dense_vecs'])
    query_dense = np.array(query_outputs['dense_vecs'])
    sparse_embs = chunk_outputs['lexical_weights']
    query_sparse = query_outputs['lexical_weights']

    def sparse_score(q_lex, d_lex):
        """BGE-M3 sparse 词频匹配分数"""
        score = 0.0
        for tok_id, q_weight in q_lex.items():
            if tok_id in d_lex:
                score += q_weight * d_lex[tok_id]
        return score

    hybrid_details = []
    alpha = 0.6  # dense 权重，sparse 权重 = 0.4

    for i, (query, expected_ids) in enumerate(ORACLE_QUERIES):
        # Dense scores
        d_scores = dense_embs @ query_dense[i]
        # Sparse scores
        s_scores = np.array([sparse_score(query_sparse[i], s) for s in sparse_embs])
        # 归一化
        d_norm = (d_scores - d_scores.min()) / (d_scores.max() - d_scores.min() + 1e-8)
        s_norm = (s_scores - s_scores.min()) / (s_scores.max() - s_scores.min() + 1e-8)
        # 融合
        hybrid_scores = alpha * d_norm + (1 - alpha) * s_norm
        top_idx = np.argsort(hybrid_scores)[::-1][:15]

        top1_ok = int(top_idx[0]) in expected_ids
        top3_ok = any(int(top_idx[j]) in expected_ids for j in range(min(3, len(top_idx))))
        top5_ok = any(int(top_idx[j]) in expected_ids for j in range(min(5, len(top_idx))))

        s1 = "✅" if top1_ok else "❌"
        s3 = "✅" if top3_ok else "❌"
        s5 = "✅" if top5_ok else "❌"
        print(f"  {s1}{s3}{s5} [{hybrid_scores[top_idx[0]]:.3f}] {query} → chunk[{int(top_idx[0])}]")

        hybrid_details.append({
            'query': query, 'expected': expected_ids,
            'top1_idx': int(top_idx[0]), 'top1_score': float(hybrid_scores[top_idx[0]]),
            'top1_ok': top1_ok, 'top3_ok': top3_ok, 'top5_ok': top5_ok,
            'top10_idx': [int(x) for x in top_idx[:15]],
        })

    total = len(ORACLE_QUERIES)
    h_top1 = sum(1 for d in hybrid_details if d['top1_ok'])
    h_top3 = sum(1 for d in hybrid_details if d['top3_ok'])
    h_top5 = sum(1 for d in hybrid_details if d['top5_ok'])
    print(f"\n  📊 Hybrid 指标:")
    print(f"  Top-1: {h_top1}/{total} = {h_top1/total*100:.1f}%")
    print(f"  Top-3: {h_top3}/{total} = {h_top3/total*100:.1f}%")
    print(f"  Top-5: {h_top5}/{total} = {h_top5/total*100:.1f}%")

    # 释放模型
    del model

    # 保存候选
    output = {
        'chunks': [{'content': c['content'], 'metadata': c['metadata']} for c in chunks],
        'hybrid_details': hybrid_details,
    }
    out_path = os.path.join(OUTPUT_DIR, '_hybrid_candidates.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False)
    print(f"\n  💾 候选已保存到: {out_path}")


if __name__ == '__main__':
    main()
