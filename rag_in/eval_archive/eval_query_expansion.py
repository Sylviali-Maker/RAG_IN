"""
查询扩展 + BM25 快速验证
通过同义词映射提升口语化查询的召回率
"""
import json
import os
import math
import re
from collections import defaultdict, Counter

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

# 同义词映射：口语词 → 文档术语
SYNONYM_MAP = {
    "模式": "O2O 运作模式 经营模式",
    "做什么项目": "项目简介 业务范围",
    "退伙": "退伙 退伙分红 赎回 分红权",
    "分红比率": "分红比率 分红比例 分红方式",
    "不同级别": "一级合伙人 二级合伙人 三级合伙人 级别",
    "惩罚": "惩罚 处罚 措施甲 措施乙 措施丙",
    "修正": "修正 修正措施 271原则",
    "奖励": "奖励 奖励机制 奖金",
    "保密": "保密 商业秘密 保密义务",
    "竞业禁止": "竞业禁止 竞业禁止补偿费",
    "冬眠": "冬眠 冬眠机制 共享办公",
    "分红基数": "分红基数 可分红金额 主营收入",
    "使命": "团队使命 使命 愿景 理念",
    "甲方": "甲方 GP 创始人",
    "乙方": "乙方 合伙人",
    "权利": "权利 权益",
    "义务": "义务 责任",
    "级别": "级别 一级合伙人 二级合伙人 三级合伙人",
}


def expand_query(query):
    """对查询做同义词扩展"""
    expanded = query
    for key, synonyms in SYNONYM_MAP.items():
        if key in query:
            expanded += " " + synonyms
    return expanded


import jieba


def tokenize(text):
    stops = set('的了是在有和与或但而把被让给对为着过从把被也都还要就')
    return [w for w in jieba.cut(text) if len(w.strip()) > 0 and w not in stops]


class BM25:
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


def load_all_chunks():
    chunks = []
    for fname in CHUNK_FILES:
        path = os.path.join(OUTPUT_DIR, fname)
        if not os.path.exists(path):
            continue
        with open(path, 'r', encoding='utf-8') as f:
            chunks.extend(json.load(f))
    return chunks


def run_eval(chunks, queries, label, use_expansion=False):
    """运行 BM25 评测"""
    texts = []
    for c in chunks:
        content = c.get('content', '')
        kw = c.get('metadata', {}).get('keywords', '')
        texts.append(content + ' ' + kw if kw else content)

    docs_tokens = [tokenize(t) for t in texts]
    bm25 = BM25(docs_tokens)

    hits = {1: 0, 3: 0, 5: 0}
    details = []

    for query, expected_ids in queries:
        if use_expansion:
            q_text = expand_query(query)
        else:
            q_text = query
        q_tokens = tokenize(q_text)
        results = bm25.search(q_tokens, top_k=5)
        top_indices = [r[0] for r in results]

        top1_ok = top_indices[0] in expected_ids
        top3_ok = any(top_indices[j] in expected_ids for j in range(min(3, len(top_indices))))
        top5_ok = any(top_indices[j] in expected_ids for j in range(min(5, len(top_indices))))

        if top1_ok: hits[1] += 1
        if top3_ok: hits[3] += 1
        if top5_ok: hits[5] += 1

        s1 = "✅" if top1_ok else "❌"
        s3 = "✅" if top3_ok else "❌"
        s5 = "✅" if top5_ok else "❌"

        expanded_part = ""
        if use_expansion and q_text != query:
            expanded_part = f" [扩展: {q_text[len(query):][:30]}...]"
        print(f"  {s1}{s3}{s5} {query}{expanded_part}")
        if not top5_ok:
            print(f"       ⚠️ 期望 {expected_ids}, Top-5: {top_indices}")

        details.append({
            'query': query, 'expected': expected_ids,
            'top1': top_indices[0], 'top1_ok': top1_ok,
            'top3_ok': top3_ok, 'top5_ok': top5_ok,
        })

    n = len(queries)
    print(f"\n  📊 {label}:")
    print(f"  Top-1: {hits[1]}/{n} = {hits[1]/n*100:.1f}%")
    print(f"  Top-3: {hits[3]}/{n} = {hits[3]/n*100:.1f}%")
    print(f"  Top-5: {hits[5]}/{n} = {hits[5]/n*100:.1f}%")
    return hits


def main():
    chunks = load_all_chunks()
    print(f"加载: {len(chunks)} chunks\n")

    print("=" * 60)
    print("  对比: 原始查询 vs 查询扩展")
    print("=" * 60)

    print("\n--- 原始查询 ---")
    h1 = run_eval(chunks, ORACLE_QUERIES, "原始查询")

    print("\n--- 查询扩展 (同义词映射) ---")
    h2 = run_eval(chunks, ORACLE_QUERIES, "查询扩展", use_expansion=True)

    print(f"\n{'=' * 60}")
    print(f"  提升幅度:")
    for k in [1, 3, 5]:
        delta = h2[k] - h1[k]
        print(f"  Top-{k}: {h1[k]} → {h2[k]} ({'+' if delta >= 0 else ''}{delta})")


if __name__ == '__main__':
    main()
