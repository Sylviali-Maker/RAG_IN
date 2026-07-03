# RAG_IN 云服务器部署指南

## 一、资源盘点

| 组件 | 磁盘 | 运行时显存/内存 |
|------|------|----------------|
| Qwen 1.5B GGUF Q4_K_M | 1.1GB | ~1.5GB |
| BGE-base-zh ONNX int8 | 487MB | ~0.5GB |
| BGE Reranker v2-m3 | 2.2GB | ~2.5GB |
| ChromaDB + SQLite | 7MB | ~0.1GB |
| 项目代码 | ~0.5MB | — |
| **合计** | **~4GB** | **峰值 ~4.5GB**（串行 ~3GB） |

---

## 二、服务器配置建议

### 方案 A：GPU 实例（推荐，3-5s 延迟）

```
GPU:      T4 16GB / RTX 3060 12GB / A10 24GB
          最少 8GB 显存（三模型串行加载）
          建议 12GB+（模型可同时驻留，免除加载耗时）

CPU:      4 核以上（Intel Xeon / AMD EPYC 均可）

内存:     16GB（模型 + 系统 + buffer）

系统盘:   40GB SSD（OS 10GB + 模型 4GB + 余量）

数据盘:   20GB SSD（日志、session 文件）

带宽:     3-5 Mbps（纯文本问答，流量很小）

OS:       Ubuntu 22.04 LTS
```

| 云厂商 | 规格 | 参考价（包月） |
|--------|------|-------------|
| **AutoDL** | RTX 3060 12G / 16G RAM / 30G SSD | **¥300-400** ⭐ |
| **AutoDL** | RTX 4090 24G / 32G RAM / 50G SSD | ¥600-800 |
| 阿里云 GPU | T4 16G / 32G RAM | ¥3000+ |
| 腾讯云 GN7 | T4 16G | ¥2500+ |

> **推荐 AutoDL 按量计费**：日常 ¥0.7/小时，按 8h/天 ≈ ¥170/月，性价比远超传统云厂商。

### 方案 B：纯 CPU 实例（预算有限，8-12s 延迟）

```
CPU:      8 核以上（Intel 12代+ 或 AMD Zen3+）
内存:     16GB（避免 swap 瓶颈）
系统盘:   40GB SSD
OS:       Ubuntu 22.04
参考价:   阿里云/腾讯云 4c8g ¥200-400/月
```

---

## 三、部署架构

```
Nginx (80/443) → Uvicorn (127.0.0.1:8000)
                      │
         ┌────────────┼────────────┐
         ↓            ↓            ↓
     FastAPI      SQLite FTS5    ChromaDB
  (api_fastapi)   (faq.db)    (chroma_db/)
         │
         ├─ llama-cpp-python + CUDA → Qwen 1.5B
         ├─ optimum ONNX → BGE Embedding
         └─ sentence-transformers → Reranker
```

---

## 四、关键优化点

| 优化项 | 做法 | 收益 |
|--------|------|------|
| **CUDA 加速** | llama-cpp-python 编译 CUDA 版 | Qwen 22s → **1-2s** |
| **模型常驻** | 12GB 显存同时驻留 Qwen+BGE+Reranker | 省加载耗时 ~4s |
| **Gunicorn** | 多 worker（单 GPU 共享） | 并发能力 |
| **systemd** | 服务自启动 + 异常重启 | 运维省心 |
| **日志轮转** | logrotate 限制 session 文件 | 磁盘不爆 |

---

## 五、部署步骤

### 1. 基础环境

```bash
apt update && apt install -y python3.12 python3.12-venv nginx
```

### 2. 验证 CUDA（AutoDL 已预装）

```bash
nvidia-smi
```

### 3. 创建虚拟环境 + 安装依赖

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# CUDA 版 llama-cpp-python
pip install llama-cpp-python \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
```

### 4. 上传项目 + 模型

```bash
# 本地打包
tar czf rag_in.tar.gz \
  --exclude='.venv' --exclude='__pycache__' --exclude='.git' \
  --exclude='rag_in/data/use/*' \
  rag_in/ start_fastapi.py requirements.txt deploy_guide.md

# 上传
scp rag_in.tar.gz root@<服务器IP>:/opt/
ssh root@<服务器IP> "cd /opt && tar xzf rag_in.tar.gz"

# 模型单独上传（models/ 目录较大）
rsync -avz --progress models/ root@<服务器IP>:/opt/rag_in/models/
```

### 5. systemd 服务

```bash
cat > /etc/systemd/system/rag-in.service << 'EOF'
[Unit]
Description=RAG IN Service
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/opt/rag_in
ExecStart=/opt/rag_in/.venv/bin/python start_fastapi.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now rag-in
systemctl status rag-in
```

### 6. Nginx 反代

```bash
cat > /etc/nginx/sites-available/rag-in << 'EOF'
server {
    listen 80;
    server_name <你的域名或IP>;

    client_max_body_size 10m;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_read_timeout 120s;   # RAG 回答可能较长
    }
}
EOF

ln -s /etc/nginx/sites-available/rag-in /etc/nginx/sites-enabled/
nginx -t && systemctl reload nginx
```

---

## 六、其他建议

| 事项 | 说明 |
|------|------|
| **模型下载** | 国内服务器用 modelscope.cn，不走 HuggingFace（墙+慢） |
| **Docker** | 可做但非必须；GPU 穿透 + 中文模型路径需额外处理 |
| **HTTPS** | Let's Encrypt 免费证书 + Certbot 自动续期 |
| **限流** | Nginx `limit_req` 或 FastAPI middleware，防止滥用 |
| **监控** | Prometheus + Grafana 或简单轮询 `GET /rag/status` |
| **备份** | 每天 rsync `faq.db` + `chroma_db/` + `data/` 到 OSS/COS |
| **灰度** | 建议先按量 GPU 跑一周验证延迟和稳定性，再包月 |

---

## 七、延时预估

| 路径 | CPU（当前） | GPU T4 | GPU RTX 3060 |
|------|-----------|--------|-------------|
| BM25 检索 | <0.1s | <0.1s | <0.1s |
| BGE 向量编码 | 0.6s | 0.05s | 0.03s |
| ChromaDB 查询 | 0.2s | 0.2s | 0.2s |
| Reranker 精排 | 12s | 0.5s | 0.3s |
| Qwen 生成 | 22s | 2-3s | 1-2s |
| **BM25 直通总计** | **25s** | **3-4s** ✅ | **2-3s** ✅ |
| **完整向量总计** | **65s** | **5-6s** ✅ | **3-4s** ✅ |
