#!/bin/bash
# RAG_IN 环境安装脚本 (uv 一键安装)
# 在项目根目录执行: bash setup_env.sh
set -e

echo "=========================================="
echo "  RAG_IN 环境安装"
echo "=========================================="

echo ""
echo "=== 1. Python 版本 ==="
python --version

echo ""
echo "=== 2. 安装 llama-cpp-python (GitHub 预编 wheel) ==="
uv pip install "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.32/llama_cpp_python-0.3.32-py3-none-win_amd64.whl"

echo ""
echo "=== 3. 验证所有模块 ==="
python -c "import fastapi; print('fastapi           OK')"
python -c "import uvicorn; print('uvicorn           OK')"
python -c "import flask; print('flask             OK')"
python -c "import jieba; print('jieba             OK')"
python -c "import chromadb; print('chromadb          OK')"
python -c "import llama_cpp; print('llama-cpp-python  OK')"
python -c "import onnxruntime; print('onnxruntime       OK')"
python -c "import rank_bm25; print('rank-bm25         OK')"
python -c "import olefile; print('olefile           OK')"
python -c "import docx; print('python-docx       OK')"
python -c "import sqlite3; print('sqlite3           OK')"

echo ""
echo "=== 4. 检查关键文件 ==="
test -f models/bge-base-zh-v1.5-onnx-int8/model.onnx && echo "embedding model    OK" || echo "embedding model    MISSING"
test -f models/qwen2.5-1.5b-gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf && echo "Qwen GGUF         OK" || echo "Qwen GGUF         MISSING"
test -d models/bge-reranker-v2-m3 && echo "reranker model     OK" || echo "reranker model     MISSING"
test -f rag_in/output/faq.db && echo "faq.db             OK" || echo "faq.db             MISSING"
test -d rag_in/chroma_db && echo "chroma_db          OK" || echo "chroma_db          MISSING"

echo ""
echo "=========================================="
echo "  环境就绪! 启动服务:"
echo "  uv run python start_fastapi.py"
echo "=========================================="
