"""
Oracle 标注验证工具
逐条查询，用关键词搜索找到真正相关的 chunk，输出内容供人工确认
"""
import json
import os
import re

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')
CHUNK_FILES = [
    'contract_chunks.json',
    'project_intro_chunks.json',
    'fenhong_jishu_chunks.json',
    'fenhong_fangshi_chunks.json',
]

# 查询 + 搜索关键词列表
QUERIES = [
    ("合伙人的保密义务", ["保密", "义务"]),
    ("竞业禁止补偿金怎么算", ["竞业禁止", "补偿"]),
    ("奖励措施有哪些", ["奖励"]),
    ("惩罚措施有哪些", ["惩罚", "处罚", "措施"]),
    ("合伙人级别有哪些", ["级别", "合伙人级别"]),
    ("退伙时分红怎么处理", ["退伙", "分红"]),
    ("团队使命是什么", ["使命", "团队使命"]),
    ("甲方的权利和义务", ["甲方", "权利", "义务"]),
    ("乙方的权利和义务", ["乙方", "权利", "义务"]),
    ("冬眠机制是什么", ["冬眠"]),
    ("公司做什么项目", ["项目", "做什么"]),
    ("公司模式是什么", ["模式", "O2O"]),
    ("分红基数怎么计算", ["分红基数", "计算"]),
    ("分红基数包括哪些", ["分红基数", "包括"]),
    ("分红比率怎么定", ["分红比率", "比率"]),
    ("不同级别的分红比率", ["级别", "比率"]),
    ("修正措施是什么", ["修正", "修正措施"]),
]


def keyword_search(chunks, keywords):
    """搜索包含关键词的 chunk，返回 (index, matched_keywords, preview)"""
    results = []
    for i, c in enumerate(chunks):
        content = c.get('content', '')
        content_lower = content.lower()
        matched = [kw for kw in keywords if kw.lower() in content_lower]
        if matched:
            # 取关键词附近的内容作为预览
            preview = ''
            for kw in keywords:
                idx = content_lower.find(kw.lower())
                if idx >= 0:
                    start = max(0, idx - 30)
                    end = min(len(content), idx + len(kw) + 50)
                    preview = content[start:end].replace('\n', ' ')
                    break
            results.append((i, matched, preview))
    return results


def main():
    # 加载 chunks
    chunks = []
    for fname in CHUNK_FILES:
        path = os.path.join(OUTPUT_DIR, fname)
        if not os.path.exists(path):
            continue
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        chunks.extend(data)

    print(f"📦 加载: {len(chunks)} chunks\n")
    print("=" * 80)

    for query, keywords in QUERIES:
        print(f"\n  查询: {query}")
        print(f"  关键词: {keywords}")
        print(f"  {'─' * 70}")

        results = keyword_search(chunks, keywords)

        if not results:
            print(f"  ❌ 未找到任何包含关键词的 chunk")
            continue

        # 按匹配关键词数量排序
        results.sort(key=lambda x: -len(x[1]))

        for idx, matched, preview in results[:8]:
            meta = chunks[idx].get('metadata', {})
            ctype = meta.get('type', '?')
            content = chunks[idx].get('content', '')
            kw_str = '+'.join(matched)
            print(f"  chunk[{idx:2d}] ({ctype:12s}) 关键词命中: {kw_str}")
            print(f"         {preview[:80]}")
            print()


if __name__ == '__main__':
    main()
