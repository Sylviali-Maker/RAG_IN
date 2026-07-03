import sys, os
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(__file__))

from rag_in.rag_pipeline import search_once

q = "我想退出呢?"
result = search_once(q)
print(f"Query: {q}")
print(f"Status: {result.get('status')}")
print(f"Answer: {result.get('answer', 'N/A')[:200]}")
print(f"Stages:")
for k, v in result.get('stages', {}).items():
    print(f"  {k}: {v}")
