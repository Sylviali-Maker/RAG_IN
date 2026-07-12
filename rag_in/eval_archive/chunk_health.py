"""
Chunk Health 三层评估体系
L1 物理/统计层、L2 语义可回答性、L3 检索沙箱
"""
import json
import os
import math
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple

# === 配置 ===
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')

CHUNK_FILES = [
    'contract_chunks.json',
    'project_intro_chunks.json',
    'fenhong_jishu_chunks.json',
    'fenhong_fangshi_chunks.json',
]

# Oracle 查询集：(query, expected_chunk_indices, 说明)
# expected_chunk_indices 是该查询"应该命中"的 chunk 编号（全局编号）
ORACLE_QUERIES = [
    # 入伙合同
    ("合伙人的保密义务", [3, 4], "合同保密条款"),
    ("竞业禁止补偿金怎么算", [5], "竞业禁止"),
    ("奖励措施有哪些", [10, 11], "奖励措施章节"),
    ("惩罚措施有哪些", [12, 13, 14, 15], "惩罚措施表格"),
    ("合伙人级别有哪些", [1], "级别表格"),
    ("退伙时分红怎么处理", [40, 43], "退伙分红赎回"),
    ("团队使命是什么", [5], "团队使命"),
    ("甲方的权利和义务", [2, 3], "甲方权责"),
    ("乙方的权利和义务", [3, 4], "乙方权责"),
    ("冬眠机制是什么", [20], "冬眠/共享办公"),
    # 项目简介
    ("公司做什么项目", [27, 31], "项目简介"),
    ("公司模式是什么", [33], "O2O模式"),
    # 分红基数
    ("分红基数怎么计算", [34, 35], "分红基数文档"),
    ("分红基数包括哪些", [34, 35], "分红基数表格"),
    # 分红方式
    ("分红比率怎么定", [39, 40], "分红方式文档"),
    ("不同级别的分红比率", [43], "级别分红"),
    ("修正措施是什么", [12, 48], "修正措施"),
]


# ============================================================
# L1: 物理/统计层
# ============================================================
def l1_statistics(chunks: List[Dict]) -> Dict:
    """L1: 块长度分布、重叠率、表格截断率、无意义块检测"""
    stats = {
        'total': len(chunks),
        'lengths': [],
        'type_counts': defaultdict(int),
        'empty': [],
        'too_short': [],       # < 50 字符
        'meaningless': [],     # 内容为"其他"等无意义片段
        'table_truncated': [], # HTML 表格标签不闭合
        'long_tables': [],     # > 1500 字符的表格
    }

    meaningless_patterns = ['㈢其他；', '⒊其他；', '⑶其他；', '⑷其他；', '其他；', '其他']

    for i, c in enumerate(chunks):
        content = c.get('content', '')
        meta = c.get('metadata', {})
        ctype = meta.get('type', 'unknown')

        stats['lengths'].append(len(content))
        stats['type_counts'][ctype] += 1

        # 空内容
        if not content or not content.strip():
            stats['empty'].append(i)

        # 过短
        if len(content.strip()) < 50:
            stats['too_short'].append(i)

        # 无意义
        if content.strip() in meaningless_patterns:
            stats['meaningless'].append(i)

        # 表格截断
        if meta.get('format') == 'html':
            has_open = '<table>' in content
            has_close = '</table>' in content
            if has_open != has_close:
                stats['table_truncated'].append(i)
            if len(content) > 1500:
                stats['long_tables'].append(i)

    # 长度分布
    lengths = stats['lengths']
    if lengths:
        sorted_l = sorted(lengths)
        stats['avg_len'] = sum(lengths) / len(lengths)
        stats['median_len'] = sorted_l[len(sorted_l) // 2]
        stats['min_len'] = min(lengths)
        stats['max_len'] = max(lengths)
        # P10, P90
        stats['p10_len'] = sorted_l[int(len(sorted_l) * 0.1)]
        stats['p90_len'] = sorted_l[int(len(sorted_l) * 0.9)]
        # 标准差
        mean = stats['avg_len']
        stats['std_len'] = math.sqrt(sum((l - mean) ** 2 for l in lengths) / len(lengths))

    return stats


# ============================================================
# L2: 语义可回答性（Oracle Recall + 语义完整性）
# ============================================================
def l2_oracle_recall(chunks: List[Dict], queries: List[Tuple]) -> Dict:
    """L2: Oracle Recall@K — 假想完美检索，检查期望块是否存在于语料中"""
    results = {
        'total': len(queries),
        'found': 0,         # 期望的 chunk 全部存在
        'partial': 0,       # 部分存在
        'missing': 0,       # 全部不存在
        'details': [],
    }

    total_indices = len(chunks)

    for query, expected_ids, desc in queries:
        # 检查期望的 chunk index 是否在范围内
        valid_ids = [idx for idx in expected_ids if idx < total_indices]
        missing_ids = [idx for idx in expected_ids if idx >= total_indices]

        if not missing_ids and len(valid_ids) == len(expected_ids):
            status = '✅'
            results['found'] += 1
        elif valid_ids:
            status = '⚠️'
            results['partial'] += 1
        else:
            status = '❌'
            results['missing'] += 1

        results['details'].append({
            'query': query,
            'desc': desc,
            'expected': expected_ids,
            'valid': valid_ids,
            'missing': missing_ids,
            'status': status,
        })

    return results


def l2_semantic_completeness(chunks: List[Dict]) -> List[Dict]:
    """L2: 语义完整性检查 — 每个 chunk 脱离上下文能懂吗？"""
    issues = []

    for i, c in enumerate(chunks):
        content = c.get('content', '')
        meta = c.get('metadata', {})
        ctype = meta.get('type', 'unknown')
        problems = []

        # 1. 内容太短，脱离上下文无法理解
        if len(content.strip()) < 30:
            problems.append('太短，脱离上下文无法理解')

        # 2. 以省略号或截断开头（被切到了中间）
        stripped = content.strip()
        if stripped.startswith(('；', '。', '，', '、')):
            problems.append('开头可能是截断残留')

        # 3. 表格内容但无表头
        if meta.get('format') == 'html' and '<th>' not in content and '<td>' in content:
            # 检查第一行是否像表头
            first_row = content.split('</tr>')[0] if '</tr>' in content else ''
            if '项目' in first_row or '类型' in first_row or '名称' in first_row:
                pass  # 有隐式表头
            # else:
            #     problems.append('表格可能缺少表头')

        # 4. 纯"其他"类无意义内容
        if stripped in ['㈢其他；', '⒊其他；', '⑶其他；', '⑷其他；', '其他；', '其他', '⒊其他']:
            problems.append('无意义片段')

        # 5. 过长但非表格（embedding 会稀释）
        if len(content) > 1500 and ctype != 'table':
            problems.append(f'过长({len(content)}字符)，embedding 可能稀释')

        if problems:
            issues.append({
                'index': i,
                'type': ctype,
                'length': len(content),
                'preview': content[:60].replace('\n', ' '),
                'problems': problems,
            })

    return issues


# ============================================================
# L3: 检索沙箱（NumPy 暴力余弦）
# ============================================================
def l3_retrieval_sandbox(chunks: List[Dict], queries: List[Tuple]) -> Dict:
    """L3: 本地 NumPy 暴力余弦 + Oracle 测试集"""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return {'error': 'sentence_transformers 未安装'}

    model_name = 'infgrad/stella-base-zh-v3-1792d'
    print(f"  加载模型: {model_name}")
    model = SentenceTransformer(model_name, device='cpu')

    # 编码所有 chunks
    texts = [c['content'] for c in chunks]
    print(f"  编码 {len(texts)} 个 chunks...")
    chunk_embs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    results = {
        'model': model_name,
        'total_queries': len(queries),
        'top1_hit': 0,
        'top3_hit': 0,
        'top5_hit': 0,
        'details': [],
    }

    for query, expected_ids, desc in queries:
        q_emb = model.encode([query], normalize_embeddings=True)[0]
        scores = chunk_embs @ q_emb
        top_idx = np.argsort(scores)[::-1][:5]

        top1_ok = int(top_idx[0]) in expected_ids
        top3_ok = any(int(top_idx[j]) in expected_ids for j in range(min(3, len(top_idx))))
        top5_ok = any(int(top_idx[j]) in expected_ids for j in range(min(5, len(top_idx))))

        if top1_ok: results['top1_hit'] += 1
        if top3_ok: results['top3_hit'] += 1
        if top5_ok: results['top5_hit'] += 1

        results['details'].append({
            'query': query,
            'desc': desc,
            'expected': expected_ids,
            'top1_idx': int(top_idx[0]),
            'top1_score': float(scores[top_idx[0]]),
            'top1_ok': top1_ok,
            'top3_ok': top3_ok,
            'top5_ok': top5_ok,
        })

    n = results['total_queries']
    results['top1_pct'] = results['top1_hit'] / n * 100 if n else 0
    results['top3_pct'] = results['top3_hit'] / n * 100 if n else 0
    results['top5_pct'] = results['top5_hit'] / n * 100 if n else 0

    return results


# ============================================================
# 主函数
# ============================================================
def load_all_chunks():
    chunks = []
    for fname in CHUNK_FILES:
        path = os.path.join(OUTPUT_DIR, fname)
        if not os.path.exists(path):
            continue
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        chunks.extend(data)
    return chunks


def main():
    print("=" * 70)
    print("  Chunk Health 三层评估体系")
    print("=" * 70)

    chunks = load_all_chunks()
    print(f"\n📦 加载: {len(chunks)} chunks\n")

    # ── L1 ──
    print("┌" + "─" * 68 + "┐")
    print("│  L1  物理/统计层" + " " * 50 + "│")
    print("├" + "─" * 68 + "┤")

    l1 = l1_statistics(chunks)

    type_str = ', '.join(f'{k}:{v}' for k, v in l1['type_counts'].items())
    print(f"│  总块数: {l1['total']}{' ' * 56}")
    print(f"│  类型分布: {type_str}{' ' * max(0, 55 - len(type_str))}│")
    print(f"│  平均长度: {l1['avg_len']:.0f} 字符{' ' * 52}│")
    print(f"│  中位长度: {l1['median_len']} 字符{' ' * 53}│")
    print(f"│  标准差: {l1['std_len']:.0f} 字符{' ' * 54}│")
    print(f"│  P10-P90: {l1['p10_len']} ~ {l1['p90_len']} 字符{' ' * 44}│")
    print(f"│  最短: {l1['min_len']} / 最长: {l1['max_len']}{' ' * 44}│")
    print(f"│{'─' * 68}│")

    # L1 问题
    l1_issues = 0
    if l1['empty']:
        s = str(l1['empty'])
        print(f"│  ❌ 空内容: {s}")
        l1_issues += len(l1['empty'])
    if l1['too_short']:
        s = str(l1['too_short'])
        print(f"│  ⚠️ 过短(<50): {s}")
        l1_issues += len(l1['too_short'])
    if l1['meaningless']:
        s = str(l1['meaningless'])
        print(f"│  ❌ 无意义: {s}")
        l1_issues += len(l1['meaningless'])
    if l1['table_truncated']:
        s = str(l1['table_truncated'])
        print(f"│  ❌ 表格截断: {s}")
        l1_issues += len(l1['table_truncated'])
    if l1['long_tables']:
        s = str(l1['long_tables'])
        print(f"│  ⚠️ 过长表格(>1500): {s}")
        l1_issues += len(l1['long_tables'])
    if l1_issues == 0:
        print(f"│  ✅ 无问题")
    print(f"│  问题总计: {l1_issues}")
    print("└" + "─" * 68 + "┘")

    # ── L2 语义完整性 ──
    print(f"\n┌{'─' * 68}┐")
    print(f"│  L2  语义完整性（脱离上下文能懂吗？）{' ' * 30}│")
    print(f"├{'─' * 68}┤")

    l2_issues = l2_semantic_completeness(chunks)
    if l2_issues:
        for issue in l2_issues:
            probs = ', '.join(issue['problems'])
            print(f"│  [{issue['index']:2d}] {issue['type']:12s} len={issue['length']:5d} │")
            print(f"│       {probs:<59}│")
            print(f"│       {issue['preview'][:64]:<64}│")
    else:
        print(f"│  ✅ 所有 chunk 语义完整{' ' * 44}│")
    print(f"│  问题块: {len(l2_issues)}/{len(chunks)}{' ' * 52}│")
    print(f"└{'─' * 68}┘")

    # ── L2 Oracle Recall ──
    print(f"\n┌{'─' * 68}┐")
    print(f"│  L2  Oracle Recall（期望块是否在语料中？）{' ' * 26}│")
    print(f"├{'─' * 68}┤")

    l2_oracle = l2_oracle_recall(chunks, ORACLE_QUERIES)
    for d in l2_oracle['details']:
        exp_str = str(d['expected'])
        print(f"│  {d['status']} {d['query']:<20s} 期望={exp_str:<20s} {d['desc']:<12s}│")
    print(f"│{'─' * 68}│")
    print(f"│  全部存在: {l2_oracle['found']}/{l2_oracle['total']}  部分: {l2_oracle['partial']}  缺失: {l2_oracle['missing']:<20}│")
    print(f"└{'─' * 68}┘")

    # ── L3 检索沙箱 ──
    print(f"\n┌{'─' * 68}┐")
    print(f"│  L3  检索沙箱（NumPy 暴力余弦 + 小模型）{' ' * 27}│")
    print(f"├{'─' * 68}┤")

    l3 = l3_retrieval_sandbox(chunks, ORACLE_QUERIES)
    if 'error' in l3:
        print(f"│  ❌ {l3['error']:<64}│")
    else:
        for d in l3['details']:
            s1 = "✅" if d['top1_ok'] else "❌"
            s3 = "✅" if d['top3_ok'] else "❌"
            s5 = "✅" if d['top5_ok'] else "❌"
            print(f"│  {s1}{s3}{s5} [{d['top1_score']:.3f}] {d['query']:<20s} → chunk[{d['top1_idx']}]{' ' * 14}│")
        print(f"│{'─' * 68}│")
        print(f"│  Top-1: {l3['top1_pct']:.1f}%  Top-3: {l3['top3_pct']:.1f}%  Top-5: {l3['top5_pct']:.1f}%{' ' * 30}│")
    print(f"└{'─' * 68}┘")

    # ── 总结 ──
    print(f"\n{'=' * 70}")
    print(f"  总结")
    print(f"{'=' * 70}")
    print(f"  L1 物理层: {l1_issues} 个问题")
    print(f"  L2 语义完整性: {len(l2_issues)} 个 chunk 脱离上下文不可理解")
    print(f"  L2 Oracle Recall: {l2_oracle['found']}/{l2_oracle['total']} 期望块存在")
    if 'error' not in l3:
        print(f"  L3 检索沙箱: Top-1={l3['top1_pct']:.1f}% Top-3={l3['top3_pct']:.1f}% Top-5={l3['top5_pct']:.1f}%")


if __name__ == '__main__':
    main()
