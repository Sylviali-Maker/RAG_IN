import requests

url = "http://127.0.0.1:5000/rag/chat"

tests = [
    "我想退出呢?",
    "退伙怎么退",
    "退出机制",
    "退伙",
]

for q in tests:
    try:
        resp = requests.post(url, json={"query": q, "session_id": f"exit_{q[:4]}"}, timeout=120)
        result = resp.json()
        print(f"Q: {q}")
        print(f"  status: {result.get('status')}")
        print(f"  answer: {result.get('answer', 'N/A')[:120]}")
        print()
    except Exception as e:
        print(f"Q: {q} -> Error: {e}")
