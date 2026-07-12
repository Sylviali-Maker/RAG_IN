# 允许 python -m rag_in 启动 FastAPI 服务
import uvicorn
from .api_fastapi import app

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000)
