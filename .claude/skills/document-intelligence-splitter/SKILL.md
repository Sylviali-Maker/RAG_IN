---
name: document-intelligence-splitter
description: Use when processing PDF, DOCX, or MD documents for RAG ingestion — parses layout, detects tables/lists/text, and outputs vector-ready chunks
---

# Document Intelligence Splitter

## Overview

使用 Unstructured 库做版面感知解析，按"表格原子化、正文递归切分"策略生成向量库 Chunks。

## Tool Schema

Agent 调用签名（function calling 格式）：

```json
{
  "name": "document_intelligence_splitter",
  "parameters": {
    "file_path": "string (required) — 支持 PDF, DOCX, MD",
    "chunk_size": "int (default 512) — 正文切块大小（tokens）",
    "chunk_overlap": "int (default 50) — 切块重叠大小（tokens）"
  }
}
```

## Chunking Strategy

| 元素类型 | 策略 | 输出格式 |
|---------|------|---------|
| Table | 整表原子化，绝不拆分 | HTML (`text_as_html`) |
| NarrativeText / Title | 递归字符切分（512 tokens, 50 overlap） | 纯文本 |
| ListItem | 自动合并到上一个块 | 纯文本 |
| FigureCaption | 挂载到前一个 Block | 纯文本 |

## Output Format

```json
[
  {
    "content": "表格 HTML 或文本内容",
    "metadata": {
      "type": "table",
      "order": 1,
      "page": 3,
      "format": "html"
    }
  }
]
```

`metadata.type` 对应 Unstructured 的 element category（小写）：`table`, `narrativetext`, `title`, `listitem`, `figurecaption`。

## Usage

```python
from document_intelligence_splitter import document_intelligence_splitter

# 解析合同 PDF
chunks = document_intelligence_splitter("contract.pdf")

# 自定义切块大小
chunks = document_intelligence_splitter("report.docx", chunk_size=256, chunk_overlap=30)
```

脚本位置：`.claude/skills/document-intelligence-splitter/scripts/document_intelligence_splitter.py`

## Dependencies

```bash
pip install "unstructured[all-docs]"
```

PDF 额外依赖：`pdf2image`, `poppler`
DOCX 额外依赖：`python-docx`（unstructured 自带）

## Common Mistakes

- **拆分表格**：表格必须原子化，拆分后语义丢失
- **忽略 page 元数据**：page 号对检索定位至关重要
- **chunk_size 单位混淆**：代码中用字符数（中文 512 字符 ≈ 256 tokens）
