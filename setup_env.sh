#!/bin/bash
# RAG_IN 环境安装脚本 (uv 一键安装)
# 在项目根目录执行: bash setup_env.sh
set -e

echo "=========================================="
echo "  RAG_IN 环境安装 (API 模式)"
echo "=========================================="

echo ""
echo "=== 1. Python 版本 ==="
python --version

echo ""
echo "=== 2. 安装依赖 ==="
uv pip install -r requirements.txt

echo ""
echo "=== 3. 验证所有模块 ==="
python -c "import fastapi; print('fastapi           OK')"
python -c "import uvicorn; print('uvicorn           OK')"
python -c "import openai; print('openai            OK')"
python -c "import jieba; print('jieba             OK')"
python -c "import chromadb; print('chromadb          OK')"
python -c "import numpy; print('numpy             OK')"
python -c "import olefile; print('olefile           OK')"
python -c "import docx; print('python-docx       OK')"
python -c "import sqlite3; print('sqlite3           OK')"

echo ""
echo "=== 4. 检查关键文件 ==="
test -f rag_in/output/faq.db && echo "faq.db             OK" || echo "faq.db             MISSING"
test -d rag_in/chroma_db && echo "chroma_db          OK" || echo "chroma_db          MISSING"

echo ""
echo "=== 5. API 配置检查 ==="
python -c "
from rag_in.api_client import get_api_client
c = get_api_client()
print(f'  Chat Model:     {c.config.chat_model}')
print(f'  Embed Model:    {c.config.embed_model}')
print(f'  Rerank Model:   {c.config.rerank_model or \"(LLM 打分兜底)\"}')
print(f'  Base URL:       {c.config.base_url[:50]}...')
print(f'  API Key:        {\"已配置\" if c.config.api_key else \"⚠️  未配置 (需设置 RAG_API_KEY 环境变量)\"}')
"

echo ""
echo "=========================================="
echo "  环境就绪! 启动服务:"
echo "  uv run python start_fastapi.py"
echo ""
echo "  使用前请配置 API 环境变量:"
echo "  export RAG_API_KEY=your-api-key"
echo "  export RAG_BASE_URL=https://your-api.com/v1"
echo "  export RAG_CHAT_MODEL=your-chat-model"
echo "  export RAG_EMBED_MODEL=your-embed-model"
echo "=========================================="
