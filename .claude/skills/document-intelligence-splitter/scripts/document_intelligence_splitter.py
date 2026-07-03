"""
智能文档解析与切块工具
使用 Unstructured 解析 PDF/Word/MD，识别文本、表格、列表，
按照"表格原子化、正文递归切分"的策略生成适合向量库的 Chunks。

支持格式：PDF, DOCX, DOC, MD, PPTX, XLSX 等
注意：.doc 格式需要 LibreOffice（自动转换为 .docx 后解析）
"""
import json
import os
import subprocess
import tempfile
from typing import List, Dict

import re

from unstructured.partition.docx import partition_docx
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title

# 中文句子结束标点
SENTENCE_ENDS = set('。！？；…）)」"】')
# 不应在结尾截断的符号（说明切到了句中）
# 注意：；在法律文书中是合法列表分隔符，不算坏切割
BAD_TAIL_CHARS = set('，：、（(「"【')
# 章节标题模式（不应作为独立 chunk 的尾巴）
HEADING_PATTERN = re.compile(r'^[一二三四五六七八九十]+[、.．]|^㈠|^㈡|^㈢|^㈣|^㈤|^㈥|^㈦|^㈧|^㈨|^㈩|^⒈|^⒉|^⒊|^⒋|^⒍|^⒎|^⒏|^⒐|^⒑')


def _ensure_libreoffice():
    """确保 LibreOffice 在 PATH 中（Windows 常见安装路径）"""
    lo_paths = [
        r'C:\Program Files\LibreOffice\program',
        r'C:\Program Files (x86)\LibreOffice\program',
    ]
    for p in lo_paths:
        if os.path.exists(p) and p not in os.environ.get('PATH', ''):
            os.environ['PATH'] = p + ';' + os.environ.get('PATH', '')


def _convert_doc_to_docx(doc_path: str) -> str:
    """
    用 LibreOffice 将 .doc 转为 .docx，保存到临时目录。
    返回转换后的 .docx 文件路径。
    """
    _ensure_libreoffice()
    tmp_dir = tempfile.mkdtemp(prefix='unstructured_doc_')
    result = subprocess.run(
        ['soffice', '--headless', '--convert-to', 'docx', '--outdir', tmp_dir, doc_path],
        capture_output=True, timeout=120
    )
    if result.returncode != 0:
        raise RuntimeError(f"LibreOffice 转换失败: {result.stderr.decode('utf-8', errors='ignore')}")

    # 找到转换后的文件
    base = os.path.splitext(os.path.basename(doc_path))[0]
    docx_path = os.path.join(tmp_dir, base + '.docx')
    if not os.path.exists(docx_path):
        raise FileNotFoundError(f"转换后文件未找到: {docx_path}")
    return docx_path


def _fix_boundaries(chunks: List[Dict]) -> List[Dict]:
    """
    后处理：修复 chunk 边界切割问题
    1. 检测结尾被截断的 chunk（非标点结尾、以逗号结尾等）
    2. 将截断尾巴合并到下一个 chunk 开头
    3. 合并过短的碎片 chunk（< 50 字符）到相邻 chunk
    """
    if len(chunks) <= 1:
        return chunks

    fixed = []
    i = 0
    while i < len(chunks):
        curr = chunks[i]
        content = curr['content']
        meta = curr['metadata']

        # 跳过表格（HTML 结构不能改）
        if meta.get('format') == 'html':
            fixed.append(curr)
            i += 1
            continue

        stripped = content.rstrip()

        # 检查是否需要修复边界
        need_fix = False
        if stripped and stripped[-1] in BAD_TAIL_CHARS:
            need_fix = True
        elif stripped and len(stripped) > 100 and stripped[-1] not in SENTENCE_ENDS:
            # 长文本非标点结尾 → 可能被截断
            # 排除标题、列表项等自然结束的情况
            last_line = stripped.split('\n')[-1].strip() if '\n' in stripped else stripped[-30:]
            if not HEADING_PATTERN.match(last_line) and not last_line.startswith(('⑴', '⑵', '⑶', '⑷', '⑸', '㈢', '⒈', '⒉', '⒊')):
                need_fix = True

        if need_fix and i + 1 < len(chunks):
            next_chunk = chunks[i + 1]
            next_content = next_chunk['content']
            next_meta = next_chunk['metadata']

            # 表格不做合并
            if next_meta.get('format') != 'html':
                # 从当前 chunk 尾部找句子边界
                cut_pos = _find_sentence_boundary(stripped)
                if cut_pos > 0 and cut_pos < len(stripped):
                    # 把边界后的内容移到下一个 chunk 开头
                    tail = stripped[cut_pos:]
                    head = stripped[:cut_pos].rstrip()

                    if len(tail.strip()) > 0:
                        curr_new = dict(curr)
                        curr_new['content'] = head
                        next_new = dict(next_chunk)
                        next_new['content'] = tail + '\n\n' + next_content
                        fixed.append(curr_new)
                        chunks[i + 1] = next_new
                        i += 1
                        continue

        fixed.append(curr)
        i += 1

    # 第二轮：合并过短碎片（< 50 字符）
    merged = []
    for i, chunk in enumerate(fixed):
        content = chunk['content'].strip()
        meta = chunk['metadata']

        # 过短且非表格 → 合并到前一个
        if len(content) < 50 and meta.get('format') != 'html' and merged:
            prev = merged[-1]
            prev_new = dict(prev)
            prev_new['content'] = prev['content'].rstrip() + '\n\n' + content
            merged[-1] = prev_new
        else:
            merged.append(chunk)

    return merged


def _find_sentence_boundary(text: str) -> int:
    """
    从文本末尾向前找最近的句子结束位置。
    返回切割点（包含标点），找不到则返回 0。
    """
    # 从末尾往前找最近的句号/问号/叹号/分号
    for i in range(len(text) - 1, max(len(text) - 300, 0), -1):
        if text[i] in SENTENCE_ENDS:
            return i + 1
    return 0


def _get_category(chunk) -> str:
    """兼容 unstructured 不同版本的 category 字段"""
    cat = chunk.category
    return cat.lower() if isinstance(cat, str) else cat.value.lower()


def document_intelligence_splitter(
    file_path: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50
) -> List[Dict]:
    """
    执行文档智能解析与切块。

    参数:
        file_path: 待处理的文档路径（支持 PDF, DOCX, DOC, MD 等）
        chunk_size: 正文切块大小（字符数），默认 512
        chunk_overlap: 切块重叠大小（字符数），默认 50

    返回:
        List[Dict]，每个元素包含 content（文本/HTML）和 metadata（类型、顺序、页码）
    """
    ext = os.path.splitext(file_path)[1].lower()
    converted_tmp = None

    # .doc 格式需要先用 LibreOffice 转换
    if ext == '.doc':
        print(f"  .doc 格式，正在用 LibreOffice 转换为 .docx ...")
        file_path = _convert_doc_to_docx(file_path)
        converted_tmp = file_path  # 记录临时文件，用完删除
        ext = '.docx'

    # 1. 版面元素识别（Layout Detection）
    if ext == '.pdf':
        elements = partition_pdf(filename=file_path, strategy="hi_res", infer_table_structure=True)
    else:
        elements = partition_docx(filename=file_path, strategy="hi_res", infer_table_structure=True)

    # 2. 按标题感知切块（Title-Aware Chunking）
    chunks = chunk_by_title(
        elements,
        max_characters=chunk_size * 3,
        new_after_n_chars=chunk_size * 3,
        overlap=chunk_overlap * 3,
        include_orig_elements=True
    )

    results = []
    order_counter = 1

    for chunk in chunks:
        content = str(chunk)
        cat = _get_category(chunk)
        metadata = {
            "type": cat,
            "order": order_counter,
            "page": chunk.metadata.page_number if hasattr(chunk.metadata, 'page_number') else None
        }

        # 3. 表格特殊处理：优先用 HTML 格式保留结构
        if cat == "table" and hasattr(chunk.metadata, 'text_as_html') and chunk.metadata.text_as_html:
            content = chunk.metadata.text_as_html
            metadata["format"] = "html"

        results.append({
            "content": content,
            "metadata": metadata
        })
        order_counter += 1

    # 后处理：修复边界切割 + 合并碎片
    results = _fix_boundaries(results)

    # 重新编号
    for idx, r in enumerate(results):
        r['metadata']['order'] = idx + 1

    # 清理临时转换文件
    if converted_tmp and os.path.exists(converted_tmp):
        os.remove(converted_tmp)
        tmp_dir = os.path.dirname(converted_tmp)
        if os.path.exists(tmp_dir):
            os.rmdir(tmp_dir)

    return results


# --- 命令行入口 ---
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python document_intelligence_splitter.py <文件路径> [chunk_size] [chunk_overlap]")
        print("示例: python document_intelligence_splitter.py contract.pdf 512 50")
        sys.exit(1)

    file_to_process = sys.argv[1]
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    overlap = int(sys.argv[3]) if len(sys.argv) > 3 else 50

    print(f"正在解析: {file_to_process}")
    print(f"切块参数: chunk_size={size}, chunk_overlap={overlap}")

    processed_chunks = document_intelligence_splitter(file_to_process, size, overlap)

    # 统计各类型数量
    type_counts = {}
    for c in processed_chunks:
        t = c["metadata"]["type"]
        type_counts[t] = type_counts.get(t, 0) + 1

    print(f"\n总块数: {len(processed_chunks)}")
    print(f"类型分布: {type_counts}")

    # 输出 JSON 结果到文件同目录
    output_dir = os.path.dirname(os.path.abspath(file_to_process))
    base_name = os.path.splitext(os.path.basename(file_to_process))[0]
    output_path = os.path.join(output_dir, base_name + '_chunks.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(processed_chunks, f, ensure_ascii=False, indent=2)
    print(f"已保存到: {output_path}")
