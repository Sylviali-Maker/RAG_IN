"""
统一 API 客户端 — OpenAI 兼容格式
替换所有本地模型（Qwen GGUF / bge ONNX / bge-reranker）
API Key 和 Base URL 通过环境变量读取，不硬编码
"""
import os
import json
import threading
from typing import Optional

from openai import OpenAI

# 项目根目录
RAG_IN_DIR = os.path.dirname(__file__)
CONFIG_PATH = os.path.join(RAG_IN_DIR, 'chunk_config.json')


# ==================== 配置管理 ====================

class APIConfig:
    """
    API 配置，优先级：环境变量 > chunk_config.json
    """

    # 环境变量名
    ENV_API_KEY = 'RAG_API_KEY'
    ENV_BASE_URL = 'RAG_BASE_URL'
    ENV_CHAT_MODEL = 'RAG_CHAT_MODEL'
    ENV_EMBED_MODEL = 'RAG_EMBED_MODEL'
    ENV_RERANK_MODEL = 'RAG_RERANK_MODEL'

    def __init__(self):
        # 从配置文件读取兜底值
        self._cfg = {}
        try:
            with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                self._cfg = json.load(f).get('api', {})
        except (FileNotFoundError, json.JSONDecodeError):
            pass

    @property
    def api_key(self) -> str:
        return os.getenv(self.ENV_API_KEY, self._cfg.get('api_key', ''))

    @property
    def base_url(self) -> str:
        return os.getenv(self.ENV_BASE_URL, self._cfg.get('base_url', 'https://api.openai.com/v1'))

    @property
    def chat_model(self) -> str:
        """对话模型：用于查询分析 + 回答生成 + 追问"""
        return os.getenv(self.ENV_CHAT_MODEL, self._cfg.get('chat_model', 'gpt-4o-mini'))

    @property
    def embed_model(self) -> str:
        """Embedding 模型：用于向量化检索"""
        return os.getenv(self.ENV_EMBED_MODEL, self._cfg.get('embed_model', 'text-embedding-3-small'))

    @property
    def rerank_model(self) -> str:
        """
        Reranker 模型：用于候选精排
        如果配置了专用 reranker 模型名则使用，否则用 LLM 打分兜底
        """
        return os.getenv(self.ENV_RERANK_MODEL, self._cfg.get('rerank_model', ''))

    @property
    def has_reranker(self) -> bool:
        return bool(self.rerank_model)

    def to_dict(self) -> dict:
        return {
            'base_url': self.base_url[:50] + '...' if len(self.base_url) > 50 else self.base_url,
            'chat_model': self.chat_model,
            'embed_model': self.embed_model,
            'rerank_model': self.rerank_model or '(LLM 打分兜底)',
            'has_api_key': bool(self.api_key),
        }


# ==================== API 客户端 ====================

class APIClient:
    """
    OpenAI 兼容 API 客户端（单例，线程安全）

    提供三个核心接口：
    - chat_completion(): 替代本地 Qwen GGUF
    - embed_texts(): 替代本地 bge-base-zh-v1.5 ONNX
    - rerank(): 替代本地 bge-reranker-v2-m3
    """

    def __init__(self, config: APIConfig = None):
        self.config = config or APIConfig()
        self._client: Optional[OpenAI] = None
        self._lock = threading.Lock()

    def _get_client(self) -> OpenAI:
        """延迟初始化 OpenAI 客户端"""
        if self._client is None:
            with self._lock:
                if self._client is None:
                    self._client = OpenAI(
                        api_key=self.config.api_key or 'sk-placeholder',
                        base_url=self.config.base_url,
                    )
        return self._client

    # ==================== Chat（替代 Qwen GGUF） ====================

    def chat_completion(
        self,
        messages: list,
        max_tokens: int = 200,
        temperature: float = 0.2,
        **kwargs,
    ) -> str:
        """
        调用 Chat Completions API，返回文本内容

        替代: llm.create_chat_completion(...)['choices'][0]['message']['content']

        参数:
            messages: [{'role': 'user', 'content': '...'}, ...]
            max_tokens: 最大输出 token
            temperature: 采样温度
        返回: 模型回复文本
        """
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.config.chat_model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )
        return response.choices[0].message.content.strip()

    # ==================== Embedding（替代 bge-base-zh-v1.5 ONNX） ====================

    def embed_texts(self, texts: list) -> list:
        """
        调用 Embeddings API，返回向量列表

        替代: 本地 ONNX 模型编码 + mean pooling

        参数:
            texts: 文本列表 (支持批量)
        返回: 向量列表 [[float, ...], ...]
        """
        client = self._get_client()
        response = client.embeddings.create(
            model=self.config.embed_model,
            input=texts,
        )
        # 按输入顺序排序返回
        sorted_data = sorted(response.data, key=lambda x: x.index)
        return [d.embedding for d in sorted_data]

    def embed_single(self, text: str) -> list:
        """单文本向量化"""
        return self.embed_texts([text])[0]

    # ==================== Rerank（替代 bge-reranker-v2-m3） ====================

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int = 3,
    ) -> list[tuple[int, float]]:
        """
        对候选文档精排，返回 (索引, 分数) 列表

        替代: CrossEncoder.predict(pairs) → 取分数排序

        策略:
        - 如果配置了专用 Reranker API (self.config.has_reranker=True)，
          则走专用 API（但大多数 OpenAI 兼容服务不支持，所以默认走 LLM 兜底）
        - LLM 兜底: 让对话模型对每个候选文档打分（1-10），返回分数

        参数:
            query: 用户查询
            documents: 候选文档文本列表
            top_k: 返回前 k 个
        返回: [(doc_index, score), ...] 按分数降序
        """
        if len(documents) <= 1:
            return [(i, 1.0) for i in range(len(documents))]

        # 如果有专用 reranker API，走专用路径
        if self.config.has_reranker:
            return self._rerank_via_api(query, documents, top_k)
        # 否则 LLM 打分兜底
        return self._rerank_via_llm(query, documents, top_k)

    def _rerank_via_api(
        self, query: str, documents: list[str], top_k: int
    ) -> list[tuple[int, float]]:
        """
        专用 Reranker API（预留）

        调用格式按 Jina AI / Cohere Rerank API 的常见模式设计，
        实际行为取决于服务商是否支持
        """
        client = self._get_client()
        try:
            # 尝试用 chat completion 的方式做 rerank（部分服务商支持）
            doc_text = '\n\n---\n\n'.join(
                f'[文档{i+1}]\n{doc[:300]}' for i, doc in enumerate(documents)
            )
            prompt = (
                f'用户问题：{query}\n\n'
                f'以下是候选文档，请按与用户问题的相关性从高到低排序，'
                f'输出前{top_k}个文档的编号（用逗号分隔），只输出数字。\n\n'
                f'{doc_text}'
            )
            response = client.chat.completions.create(
                model=self.config.rerank_model,
                messages=[{'role': 'user', 'content': prompt}],
                max_tokens=50,
                temperature=0.0,
            )
            # 解析返回的序号
            text = response.choices[0].message.content.strip()
            indices = []
            for ch in text:
                if ch.isdigit():
                    idx = int(ch) - 1
                    if 0 <= idx < len(documents) and idx not in indices:
                        indices.append(idx)
            # 补齐未排序的
            for i in range(len(documents)):
                if i not in indices:
                    indices.append(i)
            return [(idx, 1.0 - i * 0.1) for i, idx in enumerate(indices[:top_k])]
        except Exception:
            # 专用 API 失败，回退 LLM 打分
            return self._rerank_via_llm(query, documents, top_k)

    def _rerank_via_llm(
        self, query: str, documents: list[str], top_k: int
    ) -> list[tuple[int, float]]:
        """
        LLM 打分兜底：让对话模型对每个文档打相关性分数（0-10 或 0-1）

        注意：这在生产环境中比专用 Reranker 慢且不太精确，
        但作为无专用 API 时的兜底方案可用
        """
        # 截断每个文档，避免 token 超限
        short_docs = [doc[:300] for doc in documents]

        # 构造打分 prompt
        doc_list = '\n\n'.join(
            f'[文档{i+1}]\n{doc}' for i, doc in enumerate(short_docs)
        )
        prompt = (
            f'用户问题：{query}\n\n'
            f'请对以下{len(short_docs)}个文档，按与用户问题的相关性分别打分（0-10分），'
            f'输出格式：文档编号:分数（一行一个），只输出分数。\n\n'
            f'{doc_list}'
        )

        client = self._get_client()
        response = client.chat.completions.create(
            model=self.config.chat_model,
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=len(short_docs) * 10 + 10,
            temperature=0.0,
        )
        text = response.choices[0].message.content.strip()

        # 解析分数
        scores = {}
        import re
        for line in text.split('\n'):
            # 匹配 "1:8.5" 或 "文档1:8" 或 "[1] 8.5" 等格式
            match = re.search(r'(\d+)\D*[:：]\D*(\d+(?:\.\d+)?)', line)
            if match:
                idx = int(match.group(1)) - 1
                score = float(match.group(2))
                if 0 <= idx < len(documents):
                    scores[idx] = max(0.0, min(10.0, score)) / 10.0  # 归一化到 [0, 1]

        # 未被打分的文档给默认分
        for i in range(len(documents)):
            if i not in scores:
                scores[i] = 0.0

        # 按分数排序
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


# ==================== 全局单例 ====================

_api_client: Optional[APIClient] = None
_client_lock = threading.Lock()


def get_api_client() -> APIClient:
    """获取全局 API 客户端单例"""
    global _api_client
    if _api_client is None:
        with _client_lock:
            if _api_client is None:
                _api_client = APIClient()
                print(f'[APIClient] 配置: {_api_client.config.to_dict()}')
    return _api_client


# ==================== CLI 测试 ====================

if __name__ == '__main__':
    print('=' * 50)
    print('  API Client 配置检查')
    print('=' * 50)
    client = get_api_client()
    for k, v in client.config.to_dict().items():
        print(f'  {k}: {v}')
    print()
    if client.config.api_key:
        print('  API Key 已配置，可以测试连通性')
    else:
        print('  ⚠️  未配置 API Key (RAG_API_KEY)，设置后可测试连通性')
        print('  export RAG_API_KEY=your-key')
        print('  export RAG_BASE_URL=https://your-api.com/v1')
