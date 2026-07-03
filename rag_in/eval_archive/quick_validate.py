"""
快速 Chunk 质量验证 — 零外部依赖，纯 jieba + BM25 + TF-IDF
不加载 embedding 模型，秒级完成，覆盖 4 个维度：
  1. BM25 检索验证（关键词能否命中正确块）
  2. 关键词覆盖率（查询关键词是否散落在某个 chunk 中）
  3. 冗余检测（TF-IDF 余弦，块之间是否高度重复）
  4. chunk 边界快照（切割位置是否切断了句子/段落）
"""
import json
import os
import re
import math
from collections import defaultdict, Counter

# === 路径 ===
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')

CHUNK_FILES = [
    'contract_chunks.json',
    'project_intro_chunks.json',
    'fenhong_jishu_chunks.json',
    'fenhong_fangshi_chunks.json',
]

# Oracle 查询集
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


# ============================================================
# 1. BM25 检索验证
# ============================================================
import jieba


def tokenize(text):
    """jieba 分词，去停用词"""
    stops = set('的了是在有和与或但而把被让给对为着过到从把被也都还要就')
    return [w for w in jieba.cut(text) if len(w.strip()) > 0 and w not in stops]


class BM25:
    """简易 BM25 实现"""

    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = docs_tokens
        self.n_docs = len(docs_tokens)
        self.avgdl = sum(len(d) for d in docs_tokens) / max(self.n_docs, 1)
        self.df = defaultdict(int)
        for doc in docs_tokens:
            for w in set(doc):
                self.df[w] += 1

    def score(self, query_tokens, doc_idx):
        doc = self.docs[doc_idx]
        doc_len = len(doc)
        tf = Counter(doc)
        score = 0.0
        for w in query_tokens:
            if w not in tf:
                continue
            df = self.df.get(w, 0)
            idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)
            tf_val = tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * doc_len / max(self.avgdl, 1)))
            score += idf * tf_val
        return score

    def search(self, query_tokens, top_k=5):
        scores = [(i, self.score(query_tokens, i)) for i in range(self.n_docs)]
        scores.sort(key=lambda x: -x[1])
        return scores[:top_k]


def bm25_validation(chunks):
    """BM25 检索验证"""
    print("\n" + "=" * 60)
    print("  1. BM25 检索验证")
    print("=" * 60)

    # 为每个 chunk 构建增强文本（content + keywords）
    texts = []
    for c in chunks:
        content = c.get('content', '')
        kw = c.get('metadata', {}).get('keywords', '')
        texts.append(content + ' ' + kw if kw else content)

    docs_tokens = [tokenize(t) for t in texts]
    bm25 = BM25(docs_tokens)

    hits_top1 = 0
    hits_top3 = 0
    hits_top5 = 0
    details = []

    for query, expected_ids in ORACLE_QUERIES:
        q_tokens = tokenize(query)
        results = bm25.search(q_tokens, top_k=5)
        top_indices = [r[0] for r in results]

        top1_ok = top_indices[0] in expected_ids
        top3_ok = any(top_indices[j] in expected_ids for j in range(min(3, len(top_indices))))
        top5_ok = any(top_indices[j] in expected_ids for j in range(min(5, len(top_indices))))

        if top1_ok: hits_top1 += 1
        if top3_ok: hits_top3 += 1
        if top5_ok: hits_top5 += 1

        s1 = "✅" if top1_ok else "❌"
        s3 = "✅" if top3_ok else "❌"
        s5 = "✅" if top5_ok else "❌"
        score = results[0][1]
        preview = chunks[top_indices[0]]['content'][:50].replace('\n', ' ')

        print(f"  {s1}{s3}{s5} [{score:6.2f}] {query}")
        print(f"       → chunk[{top_indices[0]}] {preview}...")
        if not top5_ok:
            print(f"       ⚠️ 期望 {expected_ids}, 实际 Top-5: {top_indices}")

        details.append({
            'query': query, 'expected': expected_ids,
            'top1': top_indices[0], 'top1_ok': top1_ok,
            'top3_ok': top3_ok, 'top5_ok': top5_ok,
        })

    n = len(ORACLE_QUERIES)
    print(f"\n  📊 BM25 指标:")
    print(f"  Top-1: {hits_top1}/{n} = {hits_top1/n*100:.1f}%")
    print(f"  Top-3: {hits_top3}/{n} = {hits_top3/n*100:.1f}%")
    print(f"  Top-5: {hits_top5}/{n} = {hits_top5/n*100:.1f}%")

    return details


# ============================================================
# 2. 关键词覆盖率
# ============================================================
def keyword_coverage(chunks):
    """检查每条查询的关键词是否出现在某个 chunk 中"""
    print("\n" + "=" * 60)
    print("  2. 关键词覆盖率（查询关键词是否被 chunk 覆盖）")
    print("=" * 60)

    # 查询→关键词映射（手动标注）
    query_keywords = [
        ("合伙人的保密义务", ["保密"]),
        ("竞业禁止补偿金怎么算", ["竞业禁止", "补偿"]),
        ("奖励措施有哪些", ["奖励"]),
        ("惩罚措施有哪些", ["惩罚"]),
        ("合伙人级别有哪些", ["级别"]),
        ("退伙时分红怎么处理", ["退伙", "分红"]),
        ("团队使命是什么", ["使命"]),
        ("甲方的权利和义务", ["甲方", "权利", "义务"]),
        ("乙方的权利和义务", ["乙方", "权利", "义务"]),
        ("冬眠机制是什么", ["冬眠"]),
        ("公司做什么项目", ["项目", "模式"]),
        ("公司模式是什么", ["模式"]),
        ("分红基数怎么计算", ["分红基数"]),
        ("分红基数包括哪些", ["分红基数"]),
        ("分红比率怎么定", ["分红比率", "比率"]),
        ("不同级别的分红比率", ["级别", "比率"]),
        ("修正措施是什么", ["修正"]),
    ]

    all_texts = [c.get('content', '').lower() for c in chunks]
    full_coverage = 0
    partial_coverage = 0
    zero_coverage = 0

    for query, keywords in query_keywords:
        found_in = set()
        for kw in keywords:
            for idx, text in enumerate(all_texts):
                if kw.lower() in text:
                    found_in.add(idx)
        if found_in:
            # 检查是否覆盖了期望块
            expected = dict(ORACLE_QUERIES).get(query, [])
            hit_expected = any(e in found_in for e in expected)
            if hit_expected:
                full_coverage += 1
                status = "✅"
            else:
                partial_coverage += 1
                status = "⚠️"
        else:
            zero_coverage += 1
            status = "❌"
        print(f"  {status} {query:<20s} 关键词={keywords} 命中chunk数={len(found_in)}")

    n = len(query_keywords)
    print(f"\n  📊 关键词覆盖率:")
    print(f"  完全覆盖: {full_coverage}/{n} = {full_coverage/n*100:.1f}%")
    print(f"  部分覆盖: {partial_coverage}/{n}")
    print(f"  零覆盖:   {zero_coverage}/{n}")


# ============================================================
# 3. 冗余检测（TF-IDF 余弦）
# ============================================================
def redundancy_check(chunks):
    """TF-IDF 余弦检测块间重复"""
    print("\n" + "=" * 60)
    print("  3. 冗余检测（TF-IDF 余弦相似度）")
    print("=" * 60)

    texts = [c.get('content', '') for c in chunks]
    docs_tokens = [tokenize(t) for t in texts]

    # 构建 TF-IDF 向量
    vocab = set()
    for doc in docs_tokens:
        vocab.update(doc)
    vocab = sorted(vocab)
    word2idx = {w: i for i, w in enumerate(vocab)}

    n_docs = len(docs_tokens)
    df = defaultdict(int)
    for doc in docs_tokens:
        for w in set(doc):
            df[w] += 1

    def tfidf_vec(tokens):
        vec = [0.0] * len(vocab)
        tf = Counter(tokens)
        for w, count in tf.items():
            if w in word2idx:
                idf = math.log((n_docs + 1) / (df[w] + 1)) + 1
                vec[word2idx[w]] = count * idf
        # 归一化
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    print(f"  计算 {n_docs} 个 chunk 的 TF-IDF 向量...")
    vecs = [tfidf_vec(doc) for doc in docs_tokens]

    # 两两余弦（已归一化，直接点积）
    high_sim_pairs = []
    for i in range(n_docs):
        for j in range(i + 1, n_docs):
            sim = sum(a * b for a, b in zip(vecs[i], vecs[j]))
            if sim > 0.5:
                high_sim_pairs.append((i, j, sim))

    high_sim_pairs.sort(key=lambda x: -x[2])

    if high_sim_pairs:
        print(f"  ⚠️ 高相似度块对 (cosine > 0.5):")
        for i, j, sim in high_sim_pairs[:10]:
            p1 = texts[i][:40].replace('\n', ' ')
            p2 = texts[j][:40].replace('\n', ' ')
            print(f"  [{sim:.3f}] chunk[{i}] ↔ chunk[{j}]")
            print(f"         {p1}...")
            print(f"         {p2}...")
    else:
        print(f"  ✅ 无高相似度块对（阈值 0.5）")

    # 整体冗余率
    n_pairs = n_docs * (n_docs - 1) // 2
    n_high = len(high_sim_pairs)
    print(f"\n  📊 冗余统计:")
    print(f"  总块对: {n_pairs}")
    print(f"  高相似(>0.5): {n_high} = {n_high/max(n_pairs,1)*100:.1f}%")
    if n_high > 0:
        avg_sim = sum(s for _, _, s in high_sim_pairs) / n_high
        print(f"  平均相似度: {avg_sim:.3f}")


# ============================================================
# 4. Chunk 边界快照
# ============================================================
def boundary_snapshot(chunks):
    """检查 chunk 边界是否切断了句子"""
    print("\n" + "=" * 60)
    print("  4. Chunk 边界快照（切割位置检查）")
    print("=" * 60)

    bad_cuts = []
    for i, c in enumerate(chunks):
        content = c.get('content', '')
        if not content:
            continue

        # 检查开头：是否以句中符号开头（被切到了句子中间）
        stripped = content.strip()
        if stripped.startswith(('；', '。', '，', '、', '：', '）', ')')):
            bad_cuts.append((i, 'head', stripped[:30]))

        # 检查结尾：是否以非标点结尾（句子没结束就被切断了）
        # 排除表格（HTML标签结尾是正常的）
        meta = c.get('metadata', {})
        if meta.get('format') != 'html':
            last_chars = stripped[-5:] if len(stripped) >= 5 else stripped
            if last_chars and not any(last_chars.endswith(p) for p in ['。', '！', '？', '；', '）', ')', '」', '"', '…', '】']):
                # 检查是否是标题或列表项（这些可以不以标点结尾）
                if not re.match(r'^[一二三四五六七八九十]+[、.]', stripped) and \
                   not re.match(r'^[⑴⑵⑶⑷⑸㈢⒈⒉⒊]', stripped) and \
                   not stripped.startswith('#'):
                    bad_cuts.append((i, 'tail', last_chars))

    if bad_cuts:
        print(f"  ⚠️ 可疑切割位置 ({len(bad_cuts)} 个):")
        for idx, pos, preview in bad_cuts[:15]:
            label = "开头" if pos == 'head' else "结尾"
            print(f"  chunk[{idx:2d}] {label}: {preview}")
    else:
        print(f"  ✅ 所有 chunk 边界合理")

    print(f"\n  📊 边界统计:")
    print(f"  总块: {len(chunks)}")
    print(f"  可疑切割: {len(bad_cuts)} = {len(bad_cuts)/max(len(chunks),1)*100:.1f}%")


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 60)
    print("  快速 Chunk 质量验证（零模型依赖）")
    print("=" * 60)

    chunks = load_all_chunks()
    print(f"\n📦 加载: {len(chunks)} chunks\n")

    # 1. BM25
    bm25_validation(chunks)

    # 2. 关键词覆盖率
    keyword_coverage(chunks)

    # 3. 冗余检测
    redundancy_check(chunks)

    # 4. 边界快照
    boundary_snapshot(chunks)

    # 总结
    print(f"\n{'=' * 60}")
    print(f"  验证完成")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
