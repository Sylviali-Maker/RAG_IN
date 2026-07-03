"""
Chunk Health CI — pytest 自动化质量门禁
三层评估: L1 物理统计 / L2 语义可回答性 / L3 检索沙箱
"""
import json
import os
import math
import numpy as np
import pytest
from collections import defaultdict

# === 路径配置 ===
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')

CHUNK_FILES = [
    'contract_chunks.json',
    'project_intro_chunks.json',
    'fenhong_jishu_chunks.json',
    'fenhong_fangshi_chunks.json',
]

# Oracle 查询集: (query, expected_chunk_indices, 说明)
ORACLE_QUERIES = [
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
    ("公司做什么项目", [27, 31], "项目简介"),
    ("公司模式是什么", [33], "O2O模式"),
    ("分红基数怎么计算", [34, 35], "分红基数文档"),
    ("分红基数包括哪些", [34, 35], "分红基数表格"),
    ("分红比率怎么定", [39, 40], "分红方式文档"),
    ("不同级别的分红比率", [43], "级别分红"),
    ("修正措施是什么", [12, 48], "修正措施"),
]

# 无意义内容模式
MEANINGLESS_PATTERNS = ['㈢其他；', '⒊其他；', '⑶其他；', '⑷其他；', '其他；', '其他']


# === Fixtures ===
@pytest.fixture(scope='module')
def all_chunks():
    """加载全部 chunks"""
    chunks = []
    for fname in CHUNK_FILES:
        path = os.path.join(OUTPUT_DIR, fname)
        if not os.path.exists(path):
            continue
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        chunks.extend(data)
    return chunks


@pytest.fixture(scope='module')
def l1_stats(all_chunks):
    """L1 物理统计"""
    stats = {
        'total': len(all_chunks),
        'lengths': [],
        'type_counts': defaultdict(int),
        'empty': [],
        'too_short': [],
        'meaningless': [],
        'table_truncated': [],
        'long_tables': [],
    }
    for i, c in enumerate(all_chunks):
        content = c.get('content', '')
        meta = c.get('metadata', {})
        ctype = meta.get('type', 'unknown')
        stats['lengths'].append(len(content))
        stats['type_counts'][ctype] += 1
        if not content or not content.strip():
            stats['empty'].append(i)
        if len(content.strip()) < 50:
            stats['too_short'].append(i)
        if content.strip() in MEANINGLESS_PATTERNS:
            stats['meaningless'].append(i)
        if meta.get('format') == 'html':
            has_open = '<table>' in content
            has_close = '</table>' in content
            if has_open != has_close:
                stats['table_truncated'].append(i)
            if len(content) > 1500:
                stats['long_tables'].append(i)
    return stats


# ============================================================
# L1: 物理/统计层测试
# ============================================================
class TestL1Physical:
    """L1: 物理/统计层质量门禁"""

    def test_no_empty_chunks(self, l1_stats):
        """不应有空内容 chunk"""
        assert l1_stats['empty'] == [], f"空内容 chunk: {l1_stats['empty']}"

    def test_no_meaningless_chunks(self, l1_stats):
        """无意义 chunk（纯'其他'等）不超过 1 个"""
        assert len(l1_stats['meaningless']) <= 1, \
            f"无意义 chunk({len(l1_stats['meaningless'])}个)超限: {l1_stats['meaningless']}"

    def test_no_table_truncation(self, l1_stats):
        """HTML 表格标签必须闭合"""
        assert l1_stats['table_truncated'] == [], f"表格截断: {l1_stats['table_truncated']}"

    def test_too_short_limit(self, l1_stats):
        """过短 chunk 不超过 2 个"""
        assert len(l1_stats['too_short']) <= 2, \
            f"过短 chunk({len(l1_stats['too_short'])}个)超限: {l1_stats['too_short']}"

    def test_long_tables_limit(self, l1_stats):
        """过长表格(>1500字符)不超过 5 个"""
        assert len(l1_stats['long_tables']) <= 5, \
            f"过长表格({len(l1_stats['long_tables'])}个)超限: {l1_stats['long_tables']}"

    def test_avg_length_reasonable(self, l1_stats):
        """平均长度应在 300~2000 字符之间"""
        avg = sum(l1_stats['lengths']) / len(l1_stats['lengths'])
        assert 300 <= avg <= 2000, f"平均长度 {avg:.0f} 超出合理范围"

    def test_total_chunks_exist(self, l1_stats):
        """至少有 30 个 chunk"""
        assert l1_stats['total'] >= 30, f"总 chunk 数 {l1_stats['total']} 太少"


# ============================================================
# L2: 语义可回答性测试
# ============================================================
class TestL2Semantic:
    """L2: 语义完整性 + Oracle Recall"""

    def test_oracle_recall_all_exist(self, all_chunks):
        """所有 Oracle 查询的期望 chunk 都必须存在于语料中"""
        total = len(all_chunks)
        missing_all = []
        for query, expected_ids, desc in ORACLE_QUERIES:
            missing = [idx for idx in expected_ids if idx >= total]
            if missing:
                missing_all.append(f"{query}: 缺失 {missing}")
        assert missing_all == [], f"Oracle Recall 缺失:\n" + "\n".join(missing_all)

    def test_oracle_recall_coverage(self, all_chunks):
        """Oracle Recall 覆盖率 100%（所有期望块存在）"""
        total = len(all_chunks)
        found = 0
        for query, expected_ids, desc in ORACLE_QUERIES:
            valid = [idx for idx in expected_ids if idx < total]
            if len(valid) == len(expected_ids):
                found += 1
        rate = found / len(ORACLE_QUERIES) * 100
        assert rate == 100.0, f"Oracle Recall 覆盖率 {rate:.1f}% < 100%"

    def test_no_truncation_artifacts(self, all_chunks):
        """以截断符号开头的 chunk 不超过 1 个"""
        bad = []
        for i, c in enumerate(all_chunks):
            stripped = c.get('content', '').strip()
            if stripped.startswith(('；', '。', '，', '、')):
                bad.append(i)
        assert len(bad) <= 1, f"截断残留 chunk({len(bad)}个)超限: {bad}"

    def test_semantic_completeness_limit(self, all_chunks):
        """脱离上下文不可理解的 chunk 不超过 6 个（约 12%）"""
        issues = []
        for i, c in enumerate(all_chunks):
            content = c.get('content', '')
            meta = c.get('metadata', {})
            ctype = meta.get('type', 'unknown')
            problems = []
            if len(content.strip()) < 30:
                problems.append('太短')
            stripped = content.strip()
            if stripped in MEANINGLESS_PATTERNS:
                problems.append('无意义')
            if len(content) > 1500 and ctype != 'table':
                problems.append('过长稀释')
            if problems:
                issues.append(i)
        assert len(issues) <= 6, \
            f"语义问题 chunk({len(issues)}个)超限: {issues}"


# ============================================================
# L3: 检索沙箱测试
# ============================================================
class TestL3Retrieval:
    """L3: NumPy 暴力余弦检索质量门禁"""

    @pytest.fixture(scope='class')
    def retrieval_results(self, all_chunks):
        """计算检索结果（仅在需要时加载模型）"""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            pytest.skip("sentence_transformers 未安装")

        model_name = 'infgrad/stella-base-zh-v3-1792d'
        model = SentenceTransformer(model_name, device='cpu')

        texts = [c['content'] for c in all_chunks]
        chunk_embs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

        results = {'top1_hit': 0, 'top3_hit': 0, 'top5_hit': 0, 'total': len(ORACLE_QUERIES)}
        for query, expected_ids, desc in ORACLE_QUERIES:
            q_emb = model.encode([query], normalize_embeddings=True)[0]
            scores = chunk_embs @ q_emb
            top_idx = np.argsort(scores)[::-1][:5]
            if int(top_idx[0]) in expected_ids:
                results['top1_hit'] += 1
            if any(int(top_idx[j]) in expected_ids for j in range(min(3, len(top_idx)))):
                results['top3_hit'] += 1
            if any(int(top_idx[j]) in expected_ids for j in range(min(5, len(top_idx)))):
                results['top5_hit'] += 1

        n = results['total']
        results['top1_pct'] = results['top1_hit'] / n * 100
        results['top3_pct'] = results['top3_hit'] / n * 100
        results['top5_pct'] = results['top5_hit'] / n * 100
        return results

    def test_top3_recall_minimum(self, retrieval_results):
        """Top-3 召回率不低于 35%"""
        assert retrieval_results['top3_pct'] >= 35.0, \
            f"Top-3 召回率 {retrieval_results['top3_pct']:.1f}% < 35%"

    def test_top5_recall_minimum(self, retrieval_results):
        """Top-5 召回率不低于 40%"""
        assert retrieval_results['top5_pct'] >= 40.0, \
            f"Top-5 召回率 {retrieval_results['top5_pct']:.1f}% < 40%"
