# RAG_IN 项目架构

## 一、总览架构（离线索引 + 在线查询 + 评估）

```mermaid
flowchart TB
    subgraph OFFLINE["离线索引构建"]
        direction TB
        DOC["原始 .doc 文件<br/>入伙合同 / 项目简介 / 分红基数 / 分红方式 / FAQ"]

        DOC -->|".doc 格式"| LO["LibreOffice 转换 .doc 到 .docx"]

        DOC -->|"FAQ 文档"| OLE["parser/extract_hzhz.py<br/>olefile 二进制解析"]
        OLE --> HZHZ["hzhz_parsed.json<br/>22 条 FAQ, 123 个 answer_points"]
        OLE --> Q20["20qa_parsed.json<br/>21 条 BOSS 直聘 FAQ"]

        LO --> UN["document_intelligence_splitter<br/>unstructured 版面感知解析"]

        subgraph UNSTRUCTURED["unstructured 三阶段"]
            PPDF["partition_pdf / partition_docx<br/>版面元素识别<br/>detectron2/YOLOX + OCR"]
            CBT["chunk_by_title<br/>标题感知切块<br/>表格原子化 / 正文递归切分"]
            FB["_fix_boundaries<br/>中文边界修复<br/>碎片合并"]
            PPDF --> CBT --> FB
        end

        UN --> UNSTRUCTURED

        FB --> CHUNKS["4 个 chunk JSON<br/>contract / project_intro<br/>fenhong_jishu / fenhong_fangshi<br/>共 50 chunks"]

        HZHZ --> INITDB["init_db.py<br/>jieba 分词到 FTS5 全文索引"]
        Q20 --> IMPORT["import_20qa.py<br/>合并 FAQ"]
        CHUNKS --> INITCDB["init_chunks_db.py<br/>chunks 入库 + FTS5 索引"]

        INITDB --> SQLITE[("faq.db<br/>SQLite + FTS5")]
        IMPORT --> SQLITE
        INITCDB --> SQLITE

        FB --> INITCR["init_chroma.py<br/>Embedding API 编码<br/>向量维度由模型决定"]
        INITCR --> CHROMA[("chroma_db<br/>PersistentClient<br/>cosine 距离")]
    end

    subgraph ONLINE["在线检索生成"]
        direction TB
        USER["用户输入"] --> WEB["templates/index.html<br/>聊天 UI"]
        WEB --> API{"api_fastapi.py<br/>FastAPI"}
        API --> CACHE["cache_manager.py<br/>QueryCache TTL 300s"]
        CACHE --> PIPELINE["rag_pipeline.py<br/>核心 RAG 管道"]

        PIPELINE --> API["api_client.py<br/>OpenAI 兼容 API<br/>Chat / Embedding / Rerank"]
        PIPELINE --> CB["circuit_breaker.py<br/>熔断器 + 指数退避"]
        PIPELINE --> QUEUE["request_queue.py<br/>异步队列"]

        PIPELINE --> ANSWER["最终回答<br/>+ 文件下载链接<br/>+ 引导追问"]
        ANSWER --> WEB
    end

    subgraph EVAL["评估体系"]
        CASES["eval_cases.json<br/>27 条测试用例"] --> EVALP["eval_pipeline.py"]
        EVALP --> L1["L1 节点级"]
        EVALP --> L2["L2 端到端"]
        EVALP --> L3["L3 稳定性"]
        EVALP --> L4["L4 并发"]
        EVALP --> REPORT["eval_report.json + .txt"]
    end

    OFFLINE -.->|"喂入"| ONLINE
    EVAL -.->|"验证"| ONLINE
    PIPELINE -.->|"检索"| SQLITE
    PIPELINE -.->|"检索"| CHROMA
```

---

## 二、RAG 管道 5 阶段详解

```mermaid
flowchart TD
    Q["用户查询"] --> BD{"is_query_relevant()<br/>边界检测<br/>关键词白名单"}
    BD -->|"不相关"| REJECT["请咨询相关问题"]
    BD -->|"相关"| FI{"detect_file_intent()<br/>文件意图识别<br/>FILE_INTENT_MAP"}
    FI -->|"命中"| FAST["快速路径<br/>直接返回文件 + 引导语<br/>约 1.7s"]
    FI -->|"未命中"| SPLIT{"split_questions()<br/>多问题拆分"}
    SPLIT -->|"单问题"| S1
    SPLIT -->|"多问题"| S1_M["逐个处理, 合并回答"]

    S1["阶段1: 查询分析<br/>analyze_query()"] --> S1_OUT["输出: keywords, intent, expanded_query<br/>温度 0.2, max 200 tokens<br/>通过 Chat API"]
    S1_OUT --> S2

    S2["阶段2: BM25 / FTS5 检索<br/>search_engine.py"] --> S2_STEP["同义词扩展 35+ 规则<br/>到 jieba 分词<br/>到 FTS5 MATCH<br/>到 bm25() 排序<br/>到 置信度归一化 /15.0"]
    S2_STEP --> DECISION{"top1_conf >= 0.5 ?"}

    DECISION -->|"YES, 置信度高"| S5
    DECISION -->|"NO, 置信度低"| S3

    S3["阶段3: 向量粗排 (条件触发)<br/>Embedding API"] --> S3_STEP["api_client.embed_texts()<br/>到 ChromaDB 查询 top-10"]
    S3_STEP --> S4

    S4["阶段4: 去重 + Reranker 精排<br/>Reranker API / LLM 兜底"] --> S4_STEP["前 200 字符去重<br/>到 Reranker 精排<br/>到 候选 max10, 阈值 0.15<br/>到 截断 512 字符"]
    S4_STEP --> S5

    S5["阶段5: 生成回答<br/>generate_answer()"] --> S5_STEP["system+user 双消息约束<br/>温度 0.1, max 600 tokens<br/>到 _sanitize_answer()<br/>移除禁用词<br/>通过 Chat API"]
    S5_STEP --> HAS_RESULT{"有结果?"}

    HAS_RESULT -->|"YES"| ATTACH{"AUTO_ATTACH_MAP<br/>自动附加文件?"}
    ATTACH -->|"分红等"| FINAL["回答 + 文件链接 + 引导语"]
    ATTACH -->|"无需"| FINAL

    HAS_RESULT -->|"NO"| CLARIFY["追问循环, 最多 2 轮"]
    CLARIFY -->|"仍无结果"| HUMAN["已转接人工客服"]
    CLARIFY -->|"用户补充"| S1
```

---

## 三、文档解析子流程

```mermaid
flowchart LR
    subgraph PDF["PDF 路径"]
        P1["PDF 文件"] --> P2["pdf2image 光栅化<br/>300 DPI PNG"]
        P2 --> P3["detectron2 / YOLOX<br/>版面目标检测"]
        P3 --> P4["OCR 提取文字<br/>启发式重建表格"]
    end

    subgraph DOCX["DOCX 路径"]
        D1["DOCX 文件"] --> D2["python-docx / lxml<br/>解析 document.xml"]
        D2 --> D3["样式推断类别<br/>Heading 到 Title<br/>Normal 到 NarrativeText"]
        D3 --> D4["原生读取 table 结构<br/>含合并单元格"]
    end

    subgraph DOC["老 .doc 路径"]
        O1[".doc 文件"] --> O2["LibreOffice headless<br/>转换 .doc 到 .docx"]
        O2 --> D1
    end

    P4 --> ELEMENTS["Title, Text, Table, ListItem, ..."]
    D4 --> ELEMENTS
    ELEMENTS --> CHUNK["chunk_by_title()<br/>+ _fix_boundaries()<br/>中文边界修复"]
    CHUNK --> OUT["content + metadata 列表"]
```

---

## 脚本对照表

| 图中的模块 | 对应脚本 |
|-----------|---------|
| LibreOffice .doc→.docx | `.claude/skills/document-intelligence-splitter/scripts/document_intelligence_splitter.py` `_convert_doc_to_docx()` |
| olefile 解析 FAQ | `rag_in/parser/extract_hzhz.py` |
| 版面元素识别 | `document_intelligence_splitter.py` `partition_pdf()` / `partition_docx()` |
| 标题感知切块 | `document_intelligence_splitter.py` `chunk_by_title()` |
| 中文边界修复 | `document_intelligence_splitter.py` `_fix_boundaries()` |
| FTS5 全文索引 | `rag_in/init_db.py` + `rag_in/init_chunks_db.py` |
| ChromaDB 向量库 | `rag_in/init_chroma.py` |
| 聊天 UI | `rag_in/templates/index.html` |
| 查询缓存 | `rag_in/cache_manager.py` |
| 核心 RAG 管道 | `rag_in/rag_pipeline.py` |
| FTS5 BM25 检索 | `rag_in/search_engine.py` |
| API 客户端（Chat/Embedding/Rerank） | `rag_in/api_client.py` |
| 熔断器 | `rag_in/circuit_breaker.py` |
| 异步队列 | `rag_in/request_queue.py` |
| FastAPI | `rag_in/api_fastapi.py` |
| 评估管道 | `rag_in/eval_pipeline.py` |

| 阶段 | 在 `rag_pipeline.py` 中的函数 | 模型/API |
|------|---------------------------|----------|
| 边界检测 | `is_query_relevant()` | 规则匹配 |
| 文件意图 | `detect_file_intent()` | 规则匹配 |
| 多问题拆分 | `split_questions()` | 启发式规则 |
| 阶段1 查询分析 | `analyze_query()` → `api_client.chat_completion()` | Chat API (配置项: `RAG_CHAT_MODEL`) |
| 阶段2 BM25 | `search_engine.search_all()` | SQLite FTS5 |
| 阶段3 向量检索 | `search_vector()` → `api_client.embed_texts()` | Embedding API (配置项: `RAG_EMBED_MODEL`) |
| 阶段4 去重+精排 | `deduplicate()` + `rerank()` → `api_client.rerank()` | Reranker API / LLM 打分兜底 |
| 阶段5 生成回答 | `generate_answer()` → `api_client.chat_completion()` | Chat API (配置项: `RAG_CHAT_MODEL`) |
| 回答消毒 | `_sanitize_answer()` | 正则后处理 |
