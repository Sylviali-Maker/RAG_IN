"""
RAG API - FastAPI 版本
POST /search       - BM25 检索
POST /rag          - 单次 RAG 检索
POST /rag/chat     - Session 对话
POST /rag/chat/async - 异步对话
GET  /rag/task/{task_id} - 获取异步任务结果
GET  /rag/status   - 系统状态
GET  /download/{filename} - 下载文件
"""
import os
import uuid
import threading
import time
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

# 项目路径
PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))

# 初始化 FastAPI
app = FastAPI(
    title="RAG 智能问答系统",
    description="基于合伙人制度文档的 RAG 检索增强生成系统",
    version="1.0.0"
)

# ==================== 数据模型 ====================

class SearchRequest(BaseModel):
    query: str = Field(..., description="查询内容")
    top_k: int = Field(3, description="返回结果数量")
    threshold: float = Field(0.1, description="置信度阈值")

class ChatRequest(BaseModel):
    query: str = Field(..., description="查询内容")
    session_id: Optional[str] = Field(None, description="会话ID（可选）")

class ChatResponse(BaseModel):
    status: str
    answer: str
    session_id: str
    need_human: bool = False
    files: Optional[list] = None
    file_urls: Optional[list] = None
    welcome: Optional[str] = None
    sub_questions: Optional[list] = None

class TaskResponse(BaseModel):
    task_id: str
    status: str

class TaskResultResponse(BaseModel):
    status: str
    result: Optional[dict] = None
    error: Optional[str] = None

# ==================== 全局状态 ====================

# Session 池
_sessions = {}

# 任务结果存储
_task_results = {}

# 延迟导入（避免启动时加载模型）
_search_engine = None
_rag_pipeline = None

def get_search_engine():
    global _search_engine
    if _search_engine is None:
        from .search_engine import SearchEngine
        db_path = os.path.join(os.path.dirname(__file__), 'output', 'faq.db')
        _search_engine = SearchEngine(db_path)
    return _search_engine

def get_rag_pipeline():
    global _rag_pipeline
    if _rag_pipeline is None:
        from . import rag_pipeline
        _rag_pipeline = rag_pipeline
    return rag_pipeline

# ==================== 后台清理 ====================

def _cleanup_task():
    """后台清理任务：每60秒清理过期缓存和会话"""
    from .cache_manager import get_query_cache, get_session_manager
    while True:
        time.sleep(60)
        try:
            cache = get_query_cache()
            session_mgr = get_session_manager()
            cache_expired = cache.cleanup()
            session_expired = session_mgr.cleanup()
            if cache_expired or session_expired:
                print(f'[Cleanup] 缓存过期: {cache_expired}, 会话超时: {session_expired}')
        except Exception as e:
            print(f'[Cleanup] 错误: {e}')

# 启动后台清理线程
_cleanup_thread = threading.Thread(target=_cleanup_task, daemon=True)
_cleanup_thread.start()

# ==================== 接口实现 ====================

@app.get("/")
async def index():
    """首页"""
    return {
        "message": "RAG 智能问答系统",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.post("/search", summary="BM25 检索")
async def search(request: SearchRequest):
    """
    BM25 关键词检索
    - 返回匹配的 FAQ 和 Chunk 文档
    - 按置信度排序
    """
    engine = get_search_engine()
    results = engine.search(request.query, top_k=request.top_k, threshold=request.threshold)
    return {
        "query": request.query,
        "top_k": request.top_k,
        "threshold": request.threshold,
        "hit": len(results) > 0,
        "results": results
    }


@app.post("/rag", summary="单次 RAG 检索")
async def rag(request: SearchRequest):
    """
    单次 RAG 检索（无 Session）
    - Qwen 分析 → BM25/向量检索 → Reranker → Qwen 生成
    """
    pipeline = get_rag_pipeline()
    result = pipeline.search_with_split(request.query)
    return {
        "query": request.query,
        "status": result.get("status"),
        "answer": result.get("answer"),
        "sub_questions": result.get("sub_questions", []),
        "total_time": result.get("total_time")
    }


@app.post("/rag/chat", response_model=ChatResponse, summary="Session 对话")
async def rag_chat(request: ChatRequest):
    """
    Session 模式 RAG 对话
    - 支持多轮对话
    - 自动管理会话状态
    - 支持文件发送
    """
    from .rag_pipeline import create_session, WELCOME_MSG
    from .cache_manager import get_query_cache, get_session_manager

    query = request.query.strip()
    session_id = request.session_id or ""

    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")

    cache = get_query_cache()
    session_mgr = get_session_manager()

    # 检查缓存
    cached_result = cache.get(query)
    if cached_result and not session_id:
        return cached_result

    # 获取或创建 session
    session = None
    if session_id:
        session = session_mgr.get(session_id)
        if session is None:
            session = create_session(session_id)
            session_mgr.set(session_id, session)
    else:
        session = create_session(session_id)
        session_mgr.set(session.session_id, session)

    # 处理请求
    result = session.chat_with_retry(query)

    # 新 session 首次响应附带欢迎语
    if session.is_new:
        result['welcome'] = WELCOME_MSG
        session.is_new = False

    # 文件意图: 将绝对路径转为下载 URL
    if result.get('files'):
        result['file_urls'] = [
            f'/download/{quote(os.path.basename(f))}' for f in result['files']
        ]
        del result['files']

    # 人工触发时返回对话记录路径
    if result.get('need_human'):
        result['chat_log'] = session._save_path

    # 缓存结果
    if result.get('status') == 'answered' and not session_id:
        cache.set(query, result)

    return result


@app.post("/rag/chat/async", response_model=TaskResponse, summary="异步对话")
async def rag_chat_async(request: ChatRequest):
    """
    异步 RAG 对话（消息队列模式）
    - 立即返回 task_id
    - 客户端轮询 GET /rag/task/{task_id} 获取结果
    """
    from .request_queue import get_request_queue
    from .cache_manager import get_query_cache

    query = request.query.strip()
    session_id = request.session_id or ""

    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")

    task_id = str(uuid.uuid4())[:8]

    # 检查缓存
    cache = get_query_cache()
    cached_result = cache.get(query)
    if cached_result and not session_id:
        _task_results[task_id] = {'status': 'completed', 'result': cached_result}
        return {"task_id": task_id, "status": "completed"}

    # 提交到队列
    queue = get_request_queue()

    def process_task():
        try:
            from .rag_pipeline import create_session, WELCOME_MSG
            from .cache_manager import get_session_manager

            session_mgr = get_session_manager()

            session = None
            if session_id:
                session = session_mgr.get(session_id)
                if session is None:
                    session = create_session(session_id)
                    session_mgr.set(session_id, session)
            else:
                session = create_session(session_id)
                session_mgr.set(session.session_id, session)

            result = session.chat_with_retry(query)

            if session.is_new:
                result['welcome'] = WELCOME_MSG
                session.is_new = False

            if result.get('files'):
                result['file_urls'] = [
                    f'/download/{quote(os.path.basename(f))}' for f in result['files']
                ]
                del result['files']

            if result.get('need_human'):
                result['chat_log'] = session._save_path

            if result.get('status') == 'answered' and not session_id:
                cache.set(query, result)

            _task_results[task_id] = {'status': 'completed', 'result': result}

        except Exception as e:
            _task_results[task_id] = {'status': 'failed', 'error': str(e)}

    try:
        future = queue.submit(process_task)
        _task_results[task_id] = {'status': 'queued', 'future': future}
        return {"task_id": task_id, "status": "queued"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"队列提交失败: {e}")


@app.get("/rag/task/{task_id}", response_model=TaskResultResponse, summary="获取异步任务结果")
async def get_task_result(task_id: str):
    """
    获取异步任务结果
    - status: queued / completed / failed
    """
    if task_id not in _task_results:
        raise HTTPException(status_code=404, detail="任务不存在")

    task = _task_results[task_id]

    if task['status'] == 'queued':
        if 'future' in task and task['future'].done():
            try:
                task['future'].result()
                task['status'] = 'completed'
            except Exception as e:
                task['status'] = 'failed'
                task['error'] = str(e)

    if task['status'] == 'completed':
        result = task.get('result', {})
        del _task_results[task_id]
        return {"status": "completed", "result": result}
    elif task['status'] == 'failed':
        error = task.get('error', '未知错误')
        del _task_results[task_id]
        return {"status": "failed", "error": error}
    else:
        return {"status": task['status']}


@app.get("/rag/status", summary="系统状态")
async def rag_status():
    """
    查看系统状态
    - 内存使用
    - 熔断器状态
    - 队列统计
    - 缓存统计
    - 会话统计
    """
    from .rag_pipeline import get_all_circuit_breakers, get_memory_usage
    from .request_queue import get_request_queue
    from .cache_manager import get_query_cache, get_session_manager

    cb_status = get_all_circuit_breakers()
    mem_status = get_memory_usage()

    try:
        queue = get_request_queue()
        queue_stats = queue.get_stats()
    except:
        queue_stats = {'note': '队列未初始化'}

    cache_stats = get_query_cache().get_stats()
    session_stats = get_session_manager().get_stats()

    return {
        "memory": mem_status,
        "circuit_breakers": cb_status,
        "queue": queue_stats,
        "cache": cache_stats,
        "sessions": session_stats
    }


@app.get("/download/{filename}", summary="下载文件")
async def download(filename: str):
    """
    下载 data 目录下的文件
    - 支持中文文件名
    """
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    filepath = os.path.join(data_dir, filename)

    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="文件不存在")

    return FileResponse(
        path=filepath,
        filename=filename,
        media_type='application/octet-stream'
    )


@app.get("/eval", summary="运行评估")
async def eval():
    """
    运行完整评测集
    - 返回自动化指标
    """
    from . import eval_pipeline
    # TODO: 实现评估逻辑
    return {"message": "评估功能待实现"}


# ==================== 启动事件 ====================

@app.on_event("startup")
async def startup_event():
    """应用启动时执行"""
    print("[FastAPI] RAG 智能问答系统启动中...")
    # 预热搜索引擎
    get_search_engine()
    print("[FastAPI] 搜索引擎预热完成")
    print("[FastAPI] 启动完成! 访问 http://127.0.0.1:8000/docs 查看接口文档")


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
