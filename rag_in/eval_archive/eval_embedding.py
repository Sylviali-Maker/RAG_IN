"""
轻量 Embedding + 本地暴力余弦 验证切块质量
用 NumPy + CPU 做 Top-K 语义对齐检查，毫秒级，零外部依赖。
"""
import json
import os
import time
import numpy as np

# === 配置 ===
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')

CHUNK_FILES = [
    'contract_chunks.json',
    'project_intro_chunks.json',
    'fenhong_jishu_chunks.json',
    'fenhong_fangshi_chunks.json',
]

# Embedding 模型（轻量中文模型，首次运行自动下载约 100MB）
MODEL_NAME = 'infgrad/stella-base-zh-v3-1792d'

# 评测查询：(query, 预期命中文档关键词)
EVAL_QUERIES = [
    # 口语化查询 → 文档术语
    ("合伙人能休假吗", "冬眠"),
    ("工资怎么算", "分红"),
    ("能不能退出", "退伙"),
    ("保密的要求", "保密"),
    ("禁止跳槽", "竞业禁止"),
    ("公司做什么的", "模式"),
    ("分红怎么算", "分红"),
    ("犯错了怎么处罚", "惩罚"),
    ("推荐别人有奖励吗", "推荐"),
    ("成本怎么分摊", "分摊"),
    # 术语查询
    ("竞业禁止补偿金", "竞业禁止"),
    ("分红基数", "分红基数"),
    ("合伙人级别", "级别"),
    ("奖励措施", "奖励"),
    ("冬眠机制", "冬眠"),
]


def load_all_chunks():
    """加载所有 chunks"""
    chunks = []
    for fname in CHUNK_FILES:
        path = os.path.join(OUTPUT_DIR, fname)
        if not os.path.exists(path):
            continue
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        chunks.extend(data)
    return chunks


def compute_embeddings(texts, model_name):
    """用 sentence-transformers 计算 embedding"""
    from sentence_transformers import SentenceTransformer
    print(f"  加载模型: {model_name}")
    t0 = time.time()
    model = SentenceTransformer(model_name, device='cpu')
    print(f"  模型加载: {time.time()-t0:.1f}s")

    print(f"  编码 {len(texts)} 条文本...")
    t0 = time.time()
    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    print(f"  编码耗时: {time.time()-t0:.2f}s")
    return embeddings


def cosine_search(query_emb, chunk_embs, top_k=5):
    """暴力余弦相似度（已归一化，直接点积）"""
    scores = chunk_embs @ query_emb  # (N,)
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in top_idx]


def main():
    print("=" * 60)
    print("轻量 Embedding + 本地暴力余弦 验证")
    print("=" * 60)

    # 1. 加载 chunks
    print("\n📦 加载 Chunks:")
    chunks = load_all_chunks()
    texts = [c['content'] for c in chunks]
    print(f"  共 {len(chunks)} 个 chunks")

    # 2. 计算 embedding
    print("\n🔢 计算 Embedding:")
    chunk_embs = compute_embeddings(texts, MODEL_NAME)
    print(f"  维度: {chunk_embs.shape}")

    # 3. 批量编码查询
    print(f"\n🔎 语义检索评测 ({len(EVAL_QUERIES)} 条查询):")
    print(f"  模型: {MODEL_NAME}")
    queries = [q for q, _ in EVAL_QUERIES]
    query_embs = compute_embeddings(queries, MODEL_NAME)
    print()

    hits_top1 = 0
    hits_top3 = 0
    hits_top5 = 0

    for i, (query, expected_kw) in enumerate(EVAL_QUERIES):
        # 暴力检索
        results = cosine_search(query_embs[i], chunk_embs, top_k=5)

        # 检查 Top-K 是否包含预期关键词
        def kw_hit(idx, kw):
            return kw.lower() in chunks[idx]['content'].lower()

        top1_ok = kw_hit(results[0][0], expected_kw)
        top3_ok = any(kw_hit(r[0], expected_kw) for r in results[:3])
        top5_ok = any(kw_hit(r[0], expected_kw) for r in results[:5])

        if top1_ok: hits_top1 += 1
        if top3_ok: hits_top3 += 1
        if top5_ok: hits_top5 += 1

        s1 = "✅" if top1_ok else "❌"
        s3 = "✅" if top3_ok else "❌"
        s5 = "✅" if top5_ok else "❌"

        top1_score = results[0][1]
        top1_preview = chunks[results[0][0]]['content'][:80].replace('\n', ' ')
        doc_src = chunks[results[0][0]]['metadata'].get('doc_source', '?')

        print(f"  {s1} {s3} {s5}  [{top1_score:.3f}] {query}")
        print(f"       → {top1_preview}...")
        if not top5_ok:
            print(f"       ⚠️ 期望关键词 '{expected_kw}' 未命中 Top-5")
        print()

    # 4. 汇总
    n = len(EVAL_QUERIES)
    print("=" * 60)
    print("📊 语义检索指标:")
    print(f"  ┌─────────────┬─────────┐")
    print(f"  │ 指标        │ 值      │")
    print(f"  ├─────────────┼─────────┤")
    print(f"  │ Top-1 命中  │ {hits_top1/n*100:5.1f}%  │")
    print(f"  │ Top-3 命中  │ {hits_top3/n*100:5.1f}%  │")
    print(f"  │ Top-5 命中  │ {hits_top5/n*100:5.1f}%  │")
    print(f"  └─────────────┴─────────┘")
    print(f"  模型: {MODEL_NAME}")
    print(f"  查询数: {n}")
    print(f"  Chunk 数: {len(chunks)}")


if __name__ == '__main__':
    main()
