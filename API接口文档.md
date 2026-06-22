# RAG 智能问答系统 - API 接口文档

## 基础信息

- **基础路径**: `http://127.0.0.1:8000`
- **接口文档**: `http://127.0.0.1:8000/docs` (Swagger UI)
- **备用文档**: `http://127.0.0.1:8000/redoc` (ReDoc)

## 接口列表

### 1. BM25 检索

**POST** `/search`

BM25 关键词检索，返回匹配的 FAQ 和 Chunk 文档。

#### 请求参数

```json
{
  "query": "分红怎么算",
  "top_k": 3,
  "threshold": 0.1
}
```

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| query | string | 是 | 查询内容 |
| top_k | int | 否 | 返回结果数量，默认 3 |
| threshold | float | 否 | 置信度阈值，默认 0.1 |

#### 响应示例

```json
{
  "query": "分红怎么算",
  "top_k": 3,
  "threshold": 0.1,
  "hit": true,
  "results": [
    {
      "type": "faq",
      "faq_id": "hzhz_Q14",
      "question": "分红怎么算",
      "content": "分红根据项目收益计算...",
      "confidence": 0.95
    }
  ]
}
```

---

### 2. 单次 RAG 检索

**POST** `/rag`

单次 RAG 检索，无 Session 管理。

#### 请求参数

```json
{
  "query": "分红怎么算"
}
```

#### 响应示例

```json
{
  "query": "分红怎么算",
  "status": "answered",
  "answer": "分红是根据项目收益来计算的...",
  "sub_questions": ["分红怎么算"],
  "total_time": 6.5
}
```

---

### 3. Session 对话

**POST** `/rag/chat`

Session 模式 RAG 对话，支持多轮对话。

#### 请求参数

```json
{
  "query": "分红怎么算",
  "session_id": "user_123"
}
```

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| query | string | 是 | 查询内容 |
| session_id | string | 否 | 会话ID，不传则自动创建 |

#### 响应示例

```json
{
  "status": "answered",
  "answer": "分红是根据项目收益来计算的...",
  "session_id": "user_123",
  "need_human": false,
  "files": null,
  "file_urls": null,
  "welcome": null,
  "sub_questions": ["分红怎么算"]
}
```

#### 新用户首次响应

```json
{
  "status": "answered",
  "answer": "...",
  "session_id": "new_session_id",
  "welcome": "你好，先做基本说明...",
  "need_human": false
}
```

#### 文件意图响应

```json
{
  "status": "answered",
  "answer": "好的，这是《合作模式简介》，请查收。",
  "session_id": "user_123",
  "files": ["1 合作模式简介.doc"],
  "file_urls": ["/download/1%20合作模式简介.doc"]
}
```

---

### 4. 异步对话

**POST** `/rag/chat/async`

异步 RAG 对话，立即返回 task_id。

#### 请求参数

```json
{
  "query": "分红怎么算",
  "session_id": "user_123"
}
```

#### 响应示例

```json
{
  "task_id": "a1b2c3d4",
  "status": "queued"
}
```

---

### 5. 获取异步任务结果

**GET** `/rag/task/{task_id}`

轮询获取异步任务结果。

#### 路径参数

| 参数 | 类型 | 说明 |
|------|------|------|
| task_id | string | 任务ID |

#### 响应示例

**处理中**
```json
{
  "status": "queued"
}
```

**完成**
```json
{
  "status": "completed",
  "result": {
    "status": "answered",
    "answer": "分红是根据项目收益来计算的...",
    "session_id": "user_123"
  }
}
```

**失败**
```json
{
  "status": "failed",
  "error": "错误信息"
}
```

---

### 6. 系统状态

**GET** `/rag/status`

查看系统状态，包括内存、熔断器、队列、缓存、会话统计。

#### 响应示例

```json
{
  "memory": {
    "process_mb": 150.5,
    "system_available_mb": 5000.0,
    "system_total_mb": 16000.0,
    "system_used_pct": 68.75
  },
  "circuit_breakers": {
    "llm": {"state": "CLOSED", "failure_count": 0},
    "embed": {"state": "CLOSED", "failure_count": 0},
    "reranker": {"state": "CLOSED", "failure_count": 0}
  },
  "queue": {
    "submitted": 10,
    "completed": 10,
    "failed": 0,
    "queue_size": 0,
    "workers": 2
  },
  "cache": {
    "hits": 5,
    "misses": 10,
    "size": 8,
    "hit_rate": 0.333
  },
  "sessions": {
    "active_sessions": 3,
    "timeout_seconds": 300
  }
}
```

---

### 7. 下载文件

**GET** `/download/{filename}`

下载 data 目录下的文件。

#### 路径参数

| 参数 | 类型 | 说明 |
|------|------|------|
| filename | string | 文件名（URL编码） |

#### 响应

- 成功: 返回文件流
- 失败: 404 错误

---

## 错误码

| 错误码 | 说明 |
|--------|------|
| 400 | 请求参数错误 |
| 404 | 资源不存在 |
| 500 | 服务器内部错误 |

---

## 使用示例

### Python

```python
import requests

# BM25 检索
response = requests.post('http://127.0.0.1:8000/search', json={
    'query': '分红怎么算',
    'top_k': 3
})
print(response.json())

# Session 对话
response = requests.post('http://127.0.0.1:8000/rag/chat', json={
    'query': '分红怎么算',
    'session_id': 'user_123'
})
print(response.json())

# 异步对话
response = requests.post('http://127.0.0.1:8000/rag/chat/async', json={
    'query': '分红怎么算'
})
task_id = response.json()['task_id']

# 轮询结果
import time
while True:
    result = requests.get(f'http://127.0.0.1:8000/rag/task/{task_id}')
    data = result.json()
    if data['status'] == 'completed':
        print(data['result'])
        break
    time.sleep(1)
```

### JavaScript

```javascript
// BM25 检索
const response = await fetch('http://127.0.0.1:8000/search', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({query: '分红怎么算', top_k: 3})
});
const data = await response.json();

// Session 对话
const chatResponse = await fetch('http://127.0.0.1:8000/rag/chat', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({query: '分红怎么算', session_id: 'user_123'})
});
const chatData = await chatResponse.json();

// 异步对话
const asyncResponse = await fetch('http://127.0.0.1:8000/rag/chat/async', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({query: '分红怎么算'})
});
const {task_id} = await asyncResponse.json();

// 轮询结果
const poll = setInterval(async () => {
  const result = await fetch(`http://127.0.0.1:8000/rag/task/${task_id}`);
  const data = await result.json();
  if (data.status === 'completed') {
    clearInterval(poll);
    console.log(data.result);
  }
}, 1000);
```

### cURL

```bash
# BM25 检索
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "分红怎么算", "top_k": 3}'

# Session 对话
curl -X POST http://127.0.0.1:8000/rag/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "分红怎么算", "session_id": "user_123"}'

# 系统状态
curl http://127.0.0.1:8000/rag/status
```

---

## 启动方式

### 方式一: 直接启动

```bash
cd d:\path\program\RAG_IN
python start_fastapi.py
```

### 方式二: uvicorn 启动

```bash
cd d:\path\program\RAG_IN
uvicorn rag_in.api_fastapi:app --host 0.0.0.0 --port 8000
```

### 方式三: 带热重载（开发模式）

```bash
cd d:\path\program\RAG_IN
uvicorn rag_in.api_fastapi:app --host 0.0.0.0 --port 8000 --reload
```

---

## 与 Flask 版本对比

| 特性 | Flask (api.py) | FastAPI (api_fastapi.py) |
|------|---------------|-------------------------|
| 性能 | 同步 | 异步 (更高性能) |
| 文档 | 无 | 自动生成 Swagger/ReDoc |
| 类型检查 | 无 | Pydantic 自动验证 |
| 接口格式 | 手动定义 | 自动生成 OpenAPI |
| 部署 | waitress | uvicorn |
