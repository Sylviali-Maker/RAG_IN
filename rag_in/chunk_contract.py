"""
入伙合同文档分块器
读取 olefile 提取的纯文本，清洗二进制垃圾，按结构分块，输出 JSON。

分块策略：
- Table → 原子 Markdown 块
- NarrativeText / Title → 递归拆分（max 512 tokens, overlap 50）
- ListItem → 合并到上一个 NarrativeText 块
- FigureCaption → 追加到上一个块
"""
import re
import json
import os

INPUT_FILE = os.path.join(os.path.dirname(__file__), 'output', 'rahet_fulltext.txt')
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), 'output', 'contract_chunks.json')


def _is_clean_char(ch: str) -> bool:
    """判断字符是否为可读内容（非二进制垃圾）"""
    cp = ord(ch)
    # ASCII 可见字符（0x20-0x7E）
    if 0x20 <= cp <= 0x7E:
        return True
    # 中日韩统一汉字（基本 + 扩展 A）
    if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
        return True
    # CJK 兼容汉字
    if 0xF900 <= cp <= 0xFAFF:
        return True
    # 全角符号（FF01-FF60, FFE0-FFE6）
    if 0xFF01 <= cp <= 0xFF60 or 0xFFE0 <= cp <= 0xFFE6:
        return True
    # CJK 标点（3000-303F）
    if 0x3000 <= cp <= 0x303F:
        return True
    # 带圈数字（2460-24FF）
    if 0x2460 <= cp <= 0x24FF:
        return True
    # 常用标点补充：— … 《》 【】（）
    if cp in (0x2014, 0x2026, 0x300A, 0x300B, 0x3010, 0x3011, 0xFF08, 0xFF09):
        return True
    # 空白字符
    if ch in ' \t\n\r':
        return True
    return False


def clean_text(raw: str) -> str:
    """去除二进制垃圾，保留中文和常见标点"""
    cleaned = ''.join(ch if _is_clean_char(ch) else ' ' for ch in raw)
    # 压缩连续空白
    cleaned = re.sub(r'[ \t]+', ' ', cleaned)
    # 保留有意义的换行（连续多个换行压缩为一个）
    cleaned = re.sub(r'\n\s*\n', '\n\n', cleaned)
    return cleaned.strip()


def split_sections(text: str) -> list:
    """
    按主章节标题切分文档。
    使用 find 定位标题位置，避免 re.split 的过度切分。
    返回 [(section_title, section_body), ...]
    """
    # 主章节标题列表（按文档顺序）
    section_titles = [
        '二、甲乙双方之间的关系',
        '三、团队使命、项目愿景、做事理念、初衷期望、与慈善公益有关事项',
        '四、奖励措施、修正措施-通用部分、惩罚措施',
        '五、有所发展、变化时的约定',
        '六、甲方试行的模式',
        '七、免责事项',
        '八、其他',
    ]

    # 找到每个标题在文本中的位置
    title_positions = []
    # "基础通用" 部分特殊处理：找 "基  础  通  用" 这个带空格的标题
    m = re.search(r'基\s+础\s+通\s+用', text)
    if m:
        title_positions.append((m.start(), '基础通用'))

    for title in section_titles:
        pos = text.find(title)
        if pos >= 0:
            title_positions.append((pos, title))

    # 附录
    m = re.search(r'附录[：:]', text)
    if m:
        title_positions.append((m.start(), '附录'))

    # 按位置排序
    title_positions.sort(key=lambda x: x[0])

    if not title_positions:
        return [('全文', text)]

    sections = []

    # 前言部分（合同头部 + 模块介绍）
    preamble = text[:title_positions[0][0]].strip()
    if preamble:
        sections.append(('合同头部与模块介绍', preamble))

    # 各章节
    for i, (pos, title) in enumerate(title_positions):
        # 章节内容 = 从当前标题后到下一个标题前
        title_end = pos + len(title)
        if i + 1 < len(title_positions):
            next_pos = title_positions[i + 1][0]
            body = text[title_end:next_pos].strip()
        else:
            body = text[title_end:].strip()
        sections.append((title, body))

    return sections


def detect_blocks(text: str) -> list:
    """
    在一个 section 内部检测结构块：
    - table: 包含明显的表格结构（制表符分隔或固定列模式）
    - list_item: 以数字编号、字母编号、符号开头的短行
    - narrative: 普通段落文本
    - title: 子标题（较短、有编号如 "1." "合伙人制度简述"）
    """
    lines = text.split('\n')
    blocks = []
    current_block_lines = []
    current_type = 'narrative'

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current_block_lines:
                blocks.append({
                    'type': current_type,
                    'text': '\n'.join(current_block_lines)
                })
                current_block_lines = []
                current_type = 'narrative'
            continue

        # 检测子标题模式
        is_subtitle = bool(re.match(
            r'^(合伙人制度简述|合伙人级别|因合伙人级别不同|有限合伙人|LP的筛选|应该具备|应该不具备|'
            r'乙方向甲方输送|甲方向甲方输送|乙方授权给甲方|甲方其他权利|甲方其他义务|乙方其他权利|乙方其他义务|'
            r'保密义务|保密内容|保密措施|竞业禁止|'
            r'团队使命|项目愿景|做事理念|产品理念|服务理念|运营理念|合伙理念|权责理念|初衷期望|'
            r'与慈善公益|概念|不同情况的方案|'
            r'奖励措施|修正措施|惩罚措施|'
            r'减少因变动|对保障|逐年递减|应对将来变动|甲方创始人廖飞|具体变动方式|具体变动形态|'
            r'权利义务的转化|甲方相关项目中决策权|兼职转化为全职|不同项目的合伙人|冬眠机制|'
            r'条款、规则|临界点问题|如果甲方创始人廖飞失去|'
            r'全职到岗的形式|解决合伙人后顾之忧|享受类型|'
            r'建立该奖励机制的原因|与响应外部|与资历|与思想工作|关于末端反馈|对发现企业|职责外资源|'
            r'与他人分享|推荐方面的|自驱力|开源方面的|节流方面的|提高效率|团队利益最大化|'
            r'作为合伙人身份之外|因坚持大团队|敢于质疑|关于不确定|'
            r'修正措施产生的原因|修正措施的实施原则|修正措施需要考量|'
            r'甲乙双方约定如果乙方|不同情况的惩罚规则|行为大类|'
            r'在非工作日|甲乙中任何一方|'
            r'甲乙双方确认|效力|乙方婚姻|偏差和误差|争议处理|通知和送达|可能涉及|签约阶段|概念解释)',
            stripped
        ))

        if is_subtitle:
            if current_block_lines:
                blocks.append({
                    'type': current_type,
                    'text': '\n'.join(current_block_lines)
                })
                current_block_lines = []
            blocks.append({'type': 'subtitle', 'text': stripped})
            current_type = 'narrative'
            continue

        # 检测列表项模式（简单前缀匹配）
        list_prefixes = (
            '甲方', '乙方', '其他', '例外', '正面案例', '负面案例',
            '如果', '需要', '应该', '不得', '采样', '比对',
            '享受', '享用', '收回', '某个', '当',
        )
        is_list = False
        # 数字编号开头
        if re.match(r'^\d+[\.\、]', stripped):
            is_list = True
        # 带圈数字开头
        elif stripped and stripped[0] in '①②③④⑤⑥⑦⑧⑨⑩':
            is_list = True
        # 字母编号
        elif re.match(r'^[A-Z][\.\、]', stripped):
            is_list = True
        # 符号开头
        elif stripped and stripped[0] in '-•·':
            is_list = True
        # 中文数字编号
        elif re.match(r'^[一二三四五六七八九十]+[\.\、]', stripped):
            is_list = True
        # 特定前缀
        elif any(stripped.startswith(p) for p in list_prefixes):
            is_list = True

        # 检测表格模式（用制表符分隔的多列数据）
        is_table = '\t' in stripped and stripped.count('\t') >= 2

        if is_table:
            if current_block_lines and current_type != 'table':
                blocks.append({
                    'type': current_type,
                    'text': '\n'.join(current_block_lines)
                })
                current_block_lines = []
            current_type = 'table'
            current_block_lines.append(stripped)
        elif is_list:
            # 列表项：如果当前块是 narrative，先保存，然后开始列表块
            if current_block_lines and current_type == 'narrative':
                blocks.append({
                    'type': current_type,
                    'text': '\n'.join(current_block_lines)
                })
                current_block_lines = []
            current_type = 'list'
            current_block_lines.append(stripped)
        else:
            # 叙述文本
            if current_block_lines and current_type != 'narrative':
                blocks.append({
                    'type': current_type,
                    'text': '\n'.join(current_block_lines)
                })
                current_block_lines = []
            current_type = 'narrative'
            current_block_lines.append(stripped)

    # 保存最后一个块
    if current_block_lines:
        blocks.append({
            'type': current_type,
            'text': '\n'.join(current_block_lines)
        })

    return blocks


def recursive_split(text: str, max_chars: int = 512, overlap_chars: int = 50) -> list:
    """
    递归字符拆分（中文场景用字符数代替 token 数）。
    max_chars=512 约等于 256 中文 token。
    """
    if len(text) <= max_chars:
        return [text]

    chunks = []
    # 优先按句号、分号、换行切分
    separators = ['。', '；', '\n', '，', '、']
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            # 从 end 往前找最近的分隔符
            best_sep = -1
            for sep in separators:
                pos = text.rfind(sep, start, end)
                if pos > best_sep:
                    best_sep = pos
            if best_sep > start:
                end = best_sep + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        # 下一块从 overlap_chars 之前开始
        start = max(start + 1, end - overlap_chars)
        if start >= len(text):
            break

    return chunks


def chunk_document(input_path: str) -> list:
    """主流程：读取 → 清洗 → 分节 → 分块 → 拆分 → 输出"""
    with open(input_path, 'r', encoding='utf-8') as f:
        raw = f.read()

    # 找到 "PAGE 1/ NUMPAGES 39" 之前的文本（之后是二进制垃圾）
    page_marker = raw.find('PAGE 1/ NUMPAGES')
    if page_marker > 0:
        raw = raw[:page_marker]

    cleaned = clean_text(raw)
    sections = split_sections(cleaned)

    all_chunks = []
    chunk_order = 0

    for section_title, section_body in sections:
        # section 标题本身作为一个 title 块
        chunk_order += 1
        all_chunks.append({
            'content': section_title,
            'metadata': {
                'type': 'title',
                'order': chunk_order,
                'section': section_title,
            }
        })

        # 检测 section_body 内部的结构块
        blocks = detect_blocks(section_body)

        for block in blocks:
            block_type = block['type']
            block_text = block['text']

            if not block_text.strip():
                continue

            if block_type == 'table':
                # 表格：原子块
                chunk_order += 1
                all_chunks.append({
                    'content': block_text,
                    'metadata': {
                        'type': 'table',
                        'order': chunk_order,
                        'section': section_title,
                    }
                })
            elif block_type == 'list':
                # 列表项：合并到上一个 narrative 块，或独立成块
                if all_chunks and all_chunks[-1]['metadata']['type'] in ('narrative', 'list'):
                    all_chunks[-1]['content'] += '\n' + block_text
                    all_chunks[-1]['metadata']['type'] = 'narrative'
                else:
                    chunk_order += 1
                    all_chunks.append({
                        'content': block_text,
                        'metadata': {
                            'type': 'narrative',
                            'order': chunk_order,
                            'section': section_title,
                        }
                    })
            elif block_type == 'subtitle':
                # 子标题：追加到上一个块，或独立
                if all_chunks and all_chunks[-1]['metadata']['type'] in ('narrative', 'title'):
                    all_chunks[-1]['content'] += '\n' + block_text
                else:
                    chunk_order += 1
                    all_chunks.append({
                        'content': block_text,
                        'metadata': {
                            'type': 'title',
                            'order': chunk_order,
                            'section': section_title,
                        }
                    })
            else:
                # narrative：递归拆分
                sub_chunks = recursive_split(block_text, max_chars=512, overlap_chars=50)
                for sc in sub_chunks:
                    chunk_order += 1
                    all_chunks.append({
                        'content': sc,
                        'metadata': {
                            'type': 'narrative',
                            'order': chunk_order,
                            'section': section_title,
                        }
                    })

    return all_chunks


if __name__ == '__main__':
    chunks = chunk_document(INPUT_FILE)

    # 统计
    type_counts = {}
    total_chars = 0
    for c in chunks:
        t = c['metadata']['type']
        type_counts[t] = type_counts.get(t, 0) + 1
        total_chars += len(c['content'])

    print(f"总块数: {len(chunks)}")
    print(f"总字符数: {total_chars}")
    print(f"类型分布: {type_counts}")

    # 保存
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"已保存到: {OUTPUT_FILE}")
