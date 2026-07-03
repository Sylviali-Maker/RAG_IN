"""
RAGAS 评测 — Context Precision / Context Recall
使用 BGE-M3 Hybrid 检索, 用 Oracle 标注作为 ground truth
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
    print("=" * 60)
    print("  RAGAS 评测 (BGE-M3 Hybrid 检索)")
    print("=" * 60)

    # 加载 chunks
    chunks = []
    for fname in CHUNK_FILES:
        path = os.path.join(OUTPUT_DIR, fname)
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                chunks.extend(json.load(f))
    texts = [c['content'] for c in chunks]
    n_chunks = len(chunks)
    print(f"\n加载: {n_chunks} chunks")

    # BGE-M3 编码
    from FlagEmbedding import BGEM3FlagModel
    print(f"加载模型: {EMBED_MODEL}")
    t0 = time.time()
    model = BGEM3FlagModel(EMBED_MODEL, use_fp16=False)
    print(f"模型加载: {time.time()-t0:.1f}s")

    # 编码 chunks
    print(f"编码 {n_chunks} chunks...")
    t0 = time.time()
    chunk_outputs = model.encode(
        texts, batch_size=4, max_length=8192,
        return_dense=True, return_sparse=True, return_colbert_vecs=False,
    )
    print(f"编码耗时: {time.time()-t0:.1f}s")

    # 编码 queries
    queries = [q for q, _ in ORACLE_QUERIES]
    print(f"编码 {len(queries)} 条查询...")
    query_outputs = model.encode(
        queries, batch_size=8, max_length=512,
        return_dense=True, return_sparse=True, return_colbert_vecs=False,
    )

    # Hybrid 检索
    dense_embs = np.array(chunk_outputs['dense_vecs'])
    query_dense = np.array(query_outputs['dense_vecs'])
    sparse_embs = chunk_outputs['lexical_weights']
    query_sparse = query_outputs['lexical_weights']

    def sparse_score(q_lex, d_lex):
        score = 0.0
        for tok_id, q_weight in q_lex.items():
            if tok_id in d_lex:
                score += q_weight * d_lex[tok_id]
        return score

    alpha = 0.6
    K = 5  # top-k

    print(f"\n构建 RAGAS 评测集 (top-{K})...")

    # 构建 RAGAS SingleTurnSample
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import LLMContextPrecisionWithoutReference, LLMContextRecall
    from ragas import evaluate
    from ragas.llms import LangchainLLMWrapper
    from langchain_openai import ChatOpenAI

    samples = []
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
        top_idx = np.argsort(hybrid_scores)[::-1][:K]

        retrieved_contexts = [texts[int(idx)] for idx in top_idx]
        # ground truth: Oracle 标注的 chunk 内容
        reference_contexts = [texts[idx] for idx in expected_ids if idx < n_chunks]

        sample = SingleTurnSample(
            user_input=query,
            retrieved_contexts=retrieved_contexts,
            reference_contexts=reference_contexts,
        )
        samples.append(sample)

    print(f"评测样本数: {len(samples)}")

    # 用无 LLM 的指标 (context_precision 需要 LLM, 但我们可以用非 LLM 版本)
    # ragas 0.3.0 有 NonLLMContextPrecisionWithReference 和 NonLLMContextRecall
    try:
        from ragas.metrics import NonLLMContextPrecisionWithReference, NonLLMContextRecall
        metrics = [
            NonLLMContextPrecisionWithReference(),
            NonLLMContextRecall(),
        ]
        print("使用 NonLLM 指标 (无需 LLM API)")
    except ImportError:
        print("NonLLM 指标不可用, 尝试 LLM 指标...")
        # 需要 LLM API key
        llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
        metrics = [
            LLMContextPrecisionWithoutReference(llm=llm),
            LLMContextRecall(llm=llm),
        ]

    from ragas.dataset_schema import EvaluationDataset
    dataset = EvaluationDataset(samples=samples)

    print("开始 RAGAS 评测...")
    t0 = time.time()
    result = evaluate(dataset=dataset, metrics=metrics)
    elapsed = time.time() - t0
    print(f"评测耗时: {elapsed:.1f}s")

    # 输出结果
    print(f"\n{'=' * 60}")
    print(f"  RAGAS 评测结果")
    print(f"{'=' * 60}")
    scores = result.scores
    # scores 是 list of dicts
    for metric_name in scores[0].keys():
        values = [s[metric_name] for s in scores if s[metric_name] is not None]
        avg = sum(values) / len(values) if values else 0
        print(f"  {metric_name}: {avg:.4f}")

    # 逐条详情
    print(f"\n{'─' * 60}")
    print(f"  逐条详情:")
    for i, (query, expected_ids) in enumerate(ORACLE_QUERIES):
        s = scores[i]
        detail = []
        for k, v in s.items():
            if v is not None:
                detail.append(f"{k}={v:.3f}")
        print(f"  [{i+1:2d}] {query:<20s} {' '.join(detail)}")

    # 保存结果
    out = {
        'metrics': {k: sum(s[k] for s in scores if s[k] is not None) / len([s for s in scores if s[k] is not None]) for k in scores[0].keys()},
        'details': [{'query': q, 'expected': e, **s} for (q, e), s in zip(ORACLE_QUERIES, scores)],
    }
    out_path = os.path.join(OUTPUT_DIR, '_ragas_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out_path}")


if __name__ == '__main__':
    main()
