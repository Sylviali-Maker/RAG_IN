"""
FastAPI 启动脚本
使用方法: python start_fastapi.py
"""
import uvicorn

if __name__ == '__main__':
    print("=" * 60)
    print("  RAG 智能问答系统 - FastAPI 版本")
    print("=" * 60)
    print()
    print("  接口文档: http://127.0.0.1:8000/docs")
    print("  状态监控: http://127.0.0.1:8000/rag/status")
    print()
    print("=" * 60)

    uvicorn.run(
        "rag_in.api_fastapi:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1
    )
