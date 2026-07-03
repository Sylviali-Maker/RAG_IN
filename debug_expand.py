import sys, os
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(__file__))

from rag_in.search_engine import expand_query, tokenize_query, SearchEngine
import jieba

q = "我想退出呢?"
expanded = expand_query(q)
tokenized = tokenize_query(expanded)

print(f"Original: {q}")
print(f"Expanded: {expanded}")
print(f"Tokenized: {tokenized}")
print(f"Jieba tokens: {list(jieba.cut(expanded))}")
print()

# Test search
engine = SearchEngine(os.path.join(os.path.dirname(__file__), 'rag_in', 'output', 'faq.db'))
results = engine.search_all(expanded, top_k=5)
print(f"search_all results: {len(results)}")
for i, r in enumerate(results):
    print(f"  [{i+1}] type={r.get('type')} id={r.get('faq_id') or r.get('chunk_id')} conf={r['confidence']:.3f}")
    print(f"      q={r.get('question', r.get('source', ''))[:60]}")
