"""
合作模式简介.doc 解析器（olefile 方案）
将 FAQ 表格解析为结构化 JSON：question + answer_points
"""
import json
import re
import os
import struct
import olefile

DOC_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', '1 合作模式简介.doc')
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), '..', 'output', 'hzhz_parsed.json')

# 22 个已知问题分类名（红色字体为问题标题）
FAQ_CATEGORIES = [
    ('1', '公司简介'),
    ('2', '怎么用已经存在于周边的形态来理解'),
    ('3', '项目的来源和处置'),
    ('4', '以要点的形式切入介绍'),
    ('5', '以多方面的角度切入介绍'),
    ('6', '为何让我工作却不发工资'),
    ('7', '涉及岗位'),
    ('8', '关于产品经理的特别说明'),
    ('9', '既然我们看好市场前景，为什么要把分红权分配出去'),
    ('10', '为什么要做一个一开始没有收入的合伙人'),
    ('11', '我们的合伙理念'),
    ('12', '项目何时能有收益'),
    ('13', '成功概率有多大'),
    ('14', '资金支出由谁承担'),
    ('15', '做这个事情有什么保障吗'),
    ('16', '怎么保证分红的透明'),
    ('17', '协作模式'),
    ('18', '运营计划怎么安排'),
    ('19', '项目周期是多久'),
    ('20', '没有设置项目周期，那如何保障项目进度'),
    ('21', '合伙人的社保问题'),
    ('22', '沟通流程'),
]


# ─── 提取 ───

def extract_full_text(doc_path):
    ole = olefile.OleFileIO(doc_path)
    word_stream = ole.openstream('WordDocument').read()
    ole.close()

    search = '合作模式简介'.encode('utf-16-le')
    pos = word_stream.find(search)
    if pos < 0:
        pos = 0

    text_bytes = word_stream[pos:]
    text = ''
    i = 0
    while i < len(text_bytes) - 1:
        code = struct.unpack_from('<H', text_bytes, i)[0]
        if 0x20 <= code <= 0x7E or 0x4E00 <= code <= 0x9FFF or 0x3000 <= code <= 0x303F or 0xFF00 <= code <= 0xFFEF or code in (0x0A, 0x0D, 0x09):
            text += chr(code)
        i += 2
    return text


# ─── 解析 FAQ 结构 ───

def locate_question(seq, cat_name, faq_text):
    """在文本中定位 'seq+cat_name' 或 'seq cat_name' 的位置"""
    for pattern in [f'{seq}{cat_name}', f'{seq} {cat_name}']:
        idx = faq_text.find(pattern)
        if idx >= 0:
            return idx, len(pattern)
    # 前缀匹配（取前 8 字符）
    prefix = cat_name[:8]
    for pattern in [f'{seq}{prefix}', f'{seq} {prefix}']:
        idx = faq_text.find(pattern)
        if idx >= 0:
            return idx, len(pattern)
    return -1, 0


def parse_faq(full_text):
    """用已知的 22 个分类名精确定位每个问题，提取内容"""
    faq_start = full_text.find('分类内容')
    if faq_start < 0:
        faq_start = full_text.find('三、')
    faq_text = full_text[faq_start:]

    # Step 1: 定位所有 22 个问题的位置
    located = []
    for seq, cat_name in FAQ_CATEGORIES:
        pos, match_len = locate_question(seq, cat_name, faq_text)
        if pos >= 0:
            located.append({
                'seq': seq,
                'category': cat_name,
                'pos': pos,
                'content_start': pos + match_len,  # 内容从匹配结束处开始
            })

    # 按位置排序
    located.sort(key=lambda x: x['pos'])

    # Step 2: 提取每个问题的内容（到下一个问题的位置为止）
    results = []
    for i, item in enumerate(located):
        content_start = item['content_start']
        if i + 1 < len(located):
            content_end = located[i + 1]['pos']
        else:
            content_end = len(faq_text)

        content = faq_text[content_start:content_end].strip()
        if content:
            results.append({
                'seq': item['seq'],
                'category': item['category'],
                'raw_content': content
            })

    return results


# ─── 拆分要点 ───

def clean_hyperlink(text):
    """清理 HYPERLINK 标记。URL 从二进制提取时可能已乱码，只保留有效部分"""
    def replace_hl(m):
        rest = m.group(1)
        if 'http' in rest:
            url = rest[rest.find('http'):]
            # 截断到第一个非 ASCII 字符（乱码开始处）
            url_end = re.search(r'[^\x20-\x7E]', url)
            if url_end:
                url = url[:url_end.start()]
            if url:
                return '（链接：' + url + '）'
        return ''

    # 匹配 HYPERLINK + 引号内容或后续内容
    cleaned = re.sub(r'[^\S\r]*HYPERLINK\s+"([^"]*)"\s*', replace_hl, text)
    # 如果上面没匹配到（缺少闭合引号），用更宽松的模式
    if 'HYPERLINK' in cleaned:
        cleaned = re.sub(r'[^\S\r]*HYPERLINK\s+(\S+)', replace_hl, cleaned)
    return cleaned


def split_to_points(raw_content):
    """
    将原始内容拆分为要点列表。
    策略：
    1. 按 \r 切分
    2. 合并被 \r 截断的行（仅限明确的续行情况）
    3. 识别编号要点，把非编号行归入最近的要点
    4. 无编号时按 ； 子切分
    """
    if not raw_content:
        return []

    text = raw_content.strip()

    # 清理 HYPERLINK（保留 URL）
    text = clean_hyperlink(text)
    # 清理开头的 ？
    text = re.sub(r'^？\s*', '', text)

    # Step 1: 按 \r 切分
    raw_lines = text.split('\r')
    lines = []
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        line = re.sub(r'\s{2,}', ' ', line)
        lines.append(line)

    if not lines:
        return []

    # Step 1.5: 过滤二进制乱码行
    # 策略：逐行检查，一旦发现乱码行，后续所有行都丢弃（乱码出现在末尾）
    def is_garbled(line):
        """判断一行是否为二进制乱码"""
        if len(line) < 5:
            return False
        # 检测特征：包含连续的非常用 CJK 字符 + 非中文 ASCII 混排
        # 乱码行特征：泙泙泙... 或 氃愀瑹... 这种重复模式
        # 简单方法：检查是否包含已知的乱码特征串
        garbled_markers = ['沖F鐃', '氃愀瑹', '葤錾氀', '伀儀漀', '瀁h吪', '飿〜最']
        for marker in garbled_markers:
            if marker in line:
                return True
        return False

    # 从后向前检测乱码，截断到第一个乱码行之前
    first_garbled = len(lines)
    for i in range(len(lines) - 1, -1, -1):
        if is_garbled(lines[i]):
            first_garbled = i
        else:
            break
    if first_garbled < len(lines):
        lines = lines[:first_garbled]

    if not lines:
        return []

    # Step 1.6: 检测 Q&A 格式（问：...答：...），不拆分
    full_text_check = ' '.join(lines)
    if '问：' in full_text_check and '答：' in full_text_check:
        return [full_text_check.strip()]

    # Step 2: 合并被 \r 截断的行
    # 关键：区分"段落内换行"（应合并）和"要点间分隔"（不应合并）
    # 判断依据：上一行结尾字符
    CONTINUATION_CHARS = set('，、和或及以及的是在了有不也被就能会要将让把被从对给向往比'
                             '于以为了然而但如果虽然即使因为所以但是而且或者并且以及'
                             '安满失取换出售岗物种具金钱财薪资报酬效两了到到达至')
    merged = [lines[0]]
    for line in lines[1:]:
        prev = merged[-1]
        last_char = prev[-1] if prev else ''

        # 应合并的情况：
        # A. 上一行以续行字符结尾
        # B. 当前行为孤立的括号/标点（≤2 字符）
        # C. 当前行以左括号开头且上一行不以句号结尾
        # D. 上一行很短（≤4 字符），可能是被截断的标题/小节名
        cond_a = last_char in CONTINUATION_CHARS
        cond_b = len(line) <= 2 and line in ('）', '（', '。', '；')
        cond_c = line.startswith('（') and not prev.endswith('。')
        cond_d = len(prev) <= 4 and not prev.endswith(('。', '；', '？'))

        # 不应合并的情况：当前行以编号开头
        is_numbered = bool(re.match(r'^\d{1,2}[.、]', line))

        if (cond_a or cond_b or cond_c or cond_d) and not is_numbered:
            merged[-1] = prev + ' ' + line
        else:
            merged.append(line)

    # Step 3: 检查是否有编号模式
    numbered_count = sum(1 for l in merged if re.match(r'^\d{1,2}[.、]', l))
    if numbered_count >= 2:
        return group_by_numbered_points(merged)

    # Step 4: 无编号行，按 ； 子切分
    result = []
    for line in merged:
        without_parens = re.sub(r'（[^）]*）', '', line)
        semicolon_count = without_parens.count('；')

        if semicolon_count >= 3:
            protected = re.sub(r'（[^）]*）',
                               lambda m: m.group(0).replace('；', '§SEP§'),
                               line)
            sub_parts = [p.strip() for p in protected.split('；') if p.strip()]
            sub_parts = [p.replace('§SEP§', '；') for p in sub_parts]
            if len(sub_parts) >= 2:
                result.extend(sub_parts)
                continue
        result.append(line)

    return result


def group_by_numbered_points(lines):
    """
    按编号要点分组。
    编号行（如 "1.xxx"）作为新要点的开始，
    非编号行归入最近的要点。
    如果非编号行出现在第一个编号行之前，作为独立要点。
    """
    points = []
    current = None

    for line in lines:
        if re.match(r'^\d{1,2}[.、]', line):
            # 新的编号行
            if current:
                points.append(current)
            current = line
        else:
            # 非编号行
            if current:
                # 归入当前要点
                current += ' ' + line
            else:
                # 在第一个编号行之前 → 独立要点
                points.append(line)

    if current:
        points.append(current)

    return points


# ─── 组装 JSON ───

def build_json(faq_items):
    faq_list = []

    for item in faq_items:
        seq = item['seq']
        qid = f"hzhz_Q{seq}"
        question = item['category']
        raw = item['raw_content']

        points = split_to_points(raw)
        answer_points = []
        for idx, pt in enumerate(points, 1):
            answer_points.append({
                'point_id': f"{qid}_p{idx:02d}",
                'content': pt
            })

        faq_list.append({
            'id': qid,
            'page': 1,
            'question': question,
            'answer_points': answer_points
        })

    return {
        'doc_source': '1 合作模式简介.doc',
        'doc_title': '合作模式简介',
        'faq': faq_list
    }


# ─── 校验 ───

def validate(result):
    issues = []
    faq_count = len(result['faq'])
    if faq_count != 22:
        issues.append(f"FAQ 数量异常：期望 22，实际 {faq_count}")

    all_pids = []
    for item in result['faq']:
        if not item['answer_points']:
            issues.append(f"{item['id']} answer_points 为空")
        for p in item['answer_points']:
            all_pids.append(p['point_id'])
            if len(p['content']) < 3:
                issues.append(f"{p['point_id']} 内容过短: '{p['content']}'")

    if len(all_pids) != len(set(all_pids)):
        issues.append("point_id 存在重复")

    total_chars = sum(
        len(p['content'])
        for item in result['faq']
        for p in item['answer_points']
    )

    return {
        'faq_count': faq_count,
        'total_points': len(all_pids),
        'total_chars': total_chars,
        'issues': issues,
        'passed': len(issues) == 0
    }


# ─── Main ───

def main():
    doc_path = os.path.abspath(DOC_PATH)
    output_path = os.path.abspath(OUTPUT_PATH)

    print(f"源文件: {doc_path}")
    print(f"输出到: {output_path}\n")

    print("[1/4] 提取全文...")
    full_text = extract_full_text(doc_path)
    print(f"  {len(full_text)} 字符")

    print("[2/4] 解析 FAQ...")
    faq_items = parse_faq(full_text)
    print(f"  {len(faq_items)} 个 FAQ")

    print("[3/4] 拆分要点 + 组装 JSON...")
    result = build_json(faq_items)
    for item in result['faq']:
        n = len(item['answer_points'])
        print(f"  {item['id']}: {item['question']} ({n} 个要点)")

    print("[4/4] 校验...")
    r = validate(result)
    print(f"  FAQ: {r['faq_count']}, 要点: {r['total_points']}, 字符: {r['total_chars']}")
    if r['issues']:
        for i in r['issues']:
            print(f"  ⚠️ {i}")
    else:
        print("  ✅ 全部通过")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n已保存: {output_path}")


if __name__ == '__main__':
    main()
