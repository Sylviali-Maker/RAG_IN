import sys, os
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(__file__))

from rag_in.rag_pipeline import analyze_query, search_bm25, is_query_relevant

q = "我想退出呢?"
print(f"Query: {q}")
print(f"Relevant: {is_query_relevant(q)}")
analysis = analyze_query(q)
print(f"Keywords: {analysis['keywords']}")
print(f"Expanded: {analysis['expanded_query']}")
print()

results = search_bm25(analysis['keywords'], top_k=3)
print(f"BM25 results: {len(results)}")
for i, r in enumerate(results):
    print(f"  [{i+1}] type={r.get('type','faq')} id={r.get('faq_id') or r.get('chunk_id')} conf={r['confidence']:.3f}")
    print(f"      q={r.get('question', r.get('source', ''))[:60]}")
