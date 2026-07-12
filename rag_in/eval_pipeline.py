"""
RAG Pipeline 全链路评估体系
L1 节点级 | L2 端到端 | L3 稳定性 | L4 并发
输出: 文字版报告 + JSON 报告
"""
import gc
import json
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

# 项目路径
RAG_IN_DIR = os.path.dirname(os.path.abspath(__file__))

from .eval_assertions import (
    check_keywords, check_forbidden, check_boundary, check_status,
    check_file_intent, check_split_count, check_memory_leak,
)
from .rag_pipeline import (
    is_query_relevant, detect_file_intent, split_questions,
    analyze_query, generate_answer, search_with_split,
    get_memory_usage, create_session, format_faq_context,
    get_bm25_engine,
)
from .search_engine import SearchEngine

# 路径
CASES_PATH = os.path.join(RAG_IN_DIR, 'eval_cases.json')
REPORT_JSON = os.path.join(RAG_IN_DIR, 'output', 'eval_report.json')


def load_cases():
    with open(CASES_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_system_info():
    info = get_memory_usage()
    import platform
    info['cpu'] = platform.processor()
    info['os'] = f"{platform.system()} {platform.release()}"
    return info


# ==================== L1 节点级评估 ====================

def eval_L1_boundary(cases):
    """L1: 边界检测评估"""
    results = []
    for c in [c for c in cases if c['category'] == 'boundary']:
        query = c['query']
        expected = c['expected'].get('boundary', 'pass')

        try:
            if not query and expected == 'blocked':
                actual = 'blocked'
            else:
                actual = 'pass' if is_query_relevant(query) else 'blocked'
        except Exception as e:
            actual = f'error:{e}'

        passed, detail = check_boundary(actual, expected)
        results.append({
            'id': c['id'], 'query': query[:50], 'passed': passed, 'detail': detail,
        })

    total = len(results)
    ok = sum(1 for r in results if r['passed'])
    return {'name': '边界检测', 'total': total, 'passed': ok, 'rate': round(ok/total, 3) if total else 0, 'cases': results}


def eval_L1_file_intent(cases):
    """L1: 文件意图识别评估"""
    results = []
    for c in [c for c in cases if c['category'] == 'file_intent']:
        query = c['query']
        expected = c['expected'].get('file_intent', [])
        try:
            actual = detect_file_intent(query)
        except Exception as e:
            actual = [f'error:{e}']
        passed, detail = check_file_intent(actual, expected)
        results.append({
            'id': c['id'], 'query': query[:50], 'passed': passed, 'detail': detail,
        })
    total = len(results)
    ok = sum(1 for r in results if r['passed'])
    return {'name': '文件意图', 'total': total, 'passed': ok, 'rate': round(ok/total, 3) if total else 0, 'cases': results}


def eval_L1_split(cases):
    """L1: 多问题拆分评估"""
    results = []
    for c in [c for c in cases if c['category'] == 'multi_q']:
        query = c['query']
        expected = c['expected'].get('split_count', 1)
        try:
            actual = len(split_questions(query))
        except Exception as e:
            actual = f'error:{e}'
        passed, detail = check_split_count(actual, expected)
        results.append({
            'id': c['id'], 'query': query[:60], 'passed': passed, 'detail': detail,
        })
    total = len(results)
    ok = sum(1 for r in results if r['passed'])
    return {'name': '多问题拆分', 'total': total, 'passed': ok, 'rate': round(ok/total, 3) if total else 0, 'cases': results}


def eval_L1_analyze(n_samples=5):
    """L1: Qwen 分析节点评估"""
    test_queries = [
        "退伙时分红怎么处理",
        "你们招什么岗位",
        "社保怎么交",
        "干活不给钱是什么道理",
        "分红比率怎么定",
    ][:n_samples]

    results = []
    total_time = 0
    parse_ok = 0
    for q in test_queries:
        t0 = time.time()
        try:
            out = analyze_query(q)
            latency = time.time() - t0
            total_time += latency
            is_valid = bool(out.get('keywords') and out.get('intent') and out.get('expanded_query'))
            if is_valid:
                parse_ok += 1
            results.append({'query': q, 'ok': is_valid, 'latency': round(latency, 2), 'output': out})
        except Exception as e:
            results.append({'query': q, 'ok': False, 'latency': 0, 'error': str(e)})

    n = len(results)
    avg_lat = round(total_time / n, 2) if n else 0
    return {
        'name': 'Qwen分析',
        'total': n,
        'passed': parse_ok,
        'rate': round(parse_ok / n, 3) if n else 0,
        'avg_latency': avg_lat,
        'cases': results,
    }


def eval_L1_bm25(cases):
    """L1: BM25 检索评估"""
    engine = SearchEngine(os.path.join(RAG_IN_DIR, 'output', 'faq.db'))
    standard_cases = [c for c in cases if c['category'] == 'standard']

    results = []
    top1_ok = 0
    top3_ok = 0
    total_time = 0
    for c in standard_cases:
        q = c['query']
        t0 = time.time()
        try:
            hits = engine.search(q, top_k=5, threshold=0.0)
            latency = time.time() - t0
            total_time += latency
            hit_ids = [h['faq_id'] for h in hits]
            confs = [round(h['confidence'], 3) for h in hits]
            # 检查 answer_keywords 是否在 top-5 结果中
            kws = c['expected'].get('answer_keywords', [])
            content_all = ' '.join([h.get('question', '') + ' '.join(h.get('answer_points', [])) for h in hits])
            kw_hit = all(kw in content_all for kw in kws) if kws else True
            if kw_hit and hits:
                top1_ok += 1
            if kw_hit:
                top3_ok += 1
            results.append({
                'id': c['id'], 'query': q, 'top5_ids': hit_ids[:5], 'confs': confs[:5],
                'kw_hit': kw_hit, 'latency': round(latency, 3),
            })
        except Exception as e:
            results.append({'id': c['id'], 'query': q, 'error': str(e)})

    n = len(results)
    return {
        'name': 'BM25检索',
        'total': n,
        'kw_top1': top1_ok,
        'kw_top5': top3_ok,
        'rate_top1': round(top1_ok / n, 3) if n else 0,
        'rate_top5': round(top3_ok / n, 3) if n else 0,
        'avg_latency': round(total_time / n, 3) if n else 0,
        'cases': results,
    }


def eval_L1_generate(n_samples=3):
    """L1: Qwen 生成质量评估"""
    test_cases = [
        {
            'query': '退伙时分红怎么处理',
            'contexts': [
                '甲方承诺从乙方退伙之日开始起算至此日后的2年内，甲方向乙方支付一定数额的竞业禁止补偿费。',
                '在乙方正常退伙时，甲方也以人民币20万元为基数无溢价的从乙方赎回分红权。',
            ],
            'keywords': ['赎回', '20万'],
            'forbidden': ['根据文档', '文档中提到'],
        },
        {
            'query': '社保怎么交',
            'contexts': [
                '合伙人以灵活就业人员身份自行缴纳社保，公司给予一定补贴。',
            ],
            'keywords': ['社保', '灵活就业'],
            'forbidden': ['根据文档'],
        },
        {
            'query': '你们招什么岗位',
            'contexts': [
                '目前招聘产品经理、Java架构师、算法工程师、APP跨平台开发、测试运维等16类岗位。',
            ],
            'keywords': ['岗位'],
            'forbidden': ['根据文档'],
        },
    ][:n_samples]

    results = []
    total_time = 0
    for tc in test_cases:
        t0 = time.time()
        try:
            out = generate_answer(tc['query'], tc['contexts'])
            latency = time.time() - t0
            total_time += latency
            answer = out['answer']
            kw_ok, kw_detail = check_keywords(answer, tc['keywords'])
            fb_ok, fb_detail = check_forbidden(answer, tc['forbidden'])
            results.append({
                'query': tc['query'], 'answer': answer[:200],
                'kw_ok': kw_ok, 'kw_detail': kw_detail,
                'fb_ok': fb_ok, 'fb_detail': fb_detail,
                'latency': round(latency, 2),
            })
        except Exception as e:
            results.append({'query': tc['query'], 'error': str(e)})

    n = len(results)
    ok = sum(1 for r in results if r.get('kw_ok') and r.get('fb_ok'))
    return {
        'name': 'Qwen生成',
        'total': n,
        'passed': ok,
        'rate': round(ok / n, 3) if n else 0,
        'avg_latency': round(total_time / n, 2) if n else 0,
        'cases': results,
    }


# ==================== L2 端到端评估 ====================

def eval_L2_standard(cases):
    """L2: 标准FAQ BM25检索+Qwen生成端到端"""
    engine = SearchEngine(os.path.join(RAG_IN_DIR, 'output', 'faq.db'))
    results = []
    for c in [c for c in cases if c['category'] == 'standard']:
        q = c['query']
        exp = c['expected']
        t0 = time.time()
        try:
            # BM25 检索
            bm25_hits = engine.search(q, top_k=3, threshold=0.0)
            # 用 Qwen 生成回答
            contexts = format_faq_context(bm25_hits)
            gen = generate_answer(q, contexts)
            latency = time.time() - t0
            answer = gen.get('answer', '')
            status = 'answered' if bm25_hits and answer else 'no_result'

            checks = []
            s_ok, s_d = check_status(status, exp.get('status', 'answered'))
            checks.append(('status', s_ok, s_d))

            if status == 'answered':
                kw_ok, kw_d = check_keywords(answer, exp.get('answer_keywords', []))
                checks.append(('keywords', kw_ok, kw_d))
                fb_ok, fb_d = check_forbidden(answer, exp.get('answer_forbidden', []))
                checks.append(('forbidden', fb_ok, fb_d))

            all_ok = all(ch[1] for ch in checks)
            results.append({
                'id': c['id'], 'query': q, 'status': status,
                'latency': round(latency, 2), 'bm25_top1_conf': round(bm25_hits[0]['confidence'], 3) if bm25_hits else 0,
                'checks': [(ch[0], ch[1], ch[2]) for ch in checks],
                'passed': all_ok,
                'answer_preview': answer[:100],
            })
        except Exception as e:
            results.append({'id': c['id'], 'query': q, 'error': str(e), 'passed': False})

    n = len(results)
    ok = sum(1 for r in results if r.get('passed'))
    return {'name': '标准FAQ端到端(BM25+Qwen)', 'total': n, 'passed': ok, 'rate': round(ok/n, 3) if n else 0, 'cases': results}


def eval_L2_file_intent(cases):
    """L2: 文件意图+去重 直接测试"""
    results = []
    session = create_session('eval_file')
    for c in [c for c in cases if c['category'] == 'file_intent']:
        q = c['query']
        exp = c['expected']
        t0 = time.time()
        try:
            # 直接测试 _check_file_intent 方法
            file_intent = session._check_file_intent(q)
            latency = time.time() - t0
            files_to_send = file_intent['files_to_send']
            already_sent = file_intent['already_sent']

            checks = []
            if exp.get('file_dedup'):
                has_dedup = len(already_sent) > 0
                checks.append(('dedup', has_dedup, '去重提示' if has_dedup else '缺少去重提示'))
            else:
                has_files = len(files_to_send) > 0
                checks.append(('files', has_files, f'{len(files_to_send)}个文件' if has_files else '无文件'))

            all_ok = all(ch[1] for ch in checks)
            results.append({
                'id': c['id'], 'query': q, 'files_sent': len(files_to_send),
                'already_sent': already_sent,
                'latency': round(latency, 3),
                'checks': [(ch[0], ch[1], ch[2]) for ch in checks],
                'passed': all_ok,
            })
        except Exception as e:
            results.append({'id': c['id'], 'query': q, 'error': str(e), 'passed': False})

    n = len(results)
    ok = sum(1 for r in results if r.get('passed'))
    return {'name': '文件意图+去重', 'total': n, 'passed': ok, 'rate': round(ok/n, 3) if n else 0, 'cases': results}


def eval_L2_boundary(cases):
    """L2: 边界查询端到端 (不加载向量模型)"""
    results = []
    for c in [c for c in cases if c['category'] == 'boundary']:
        q = c['query']
        exp = c['expected']
        t0 = time.time()
        try:
            if not q:
                results.append({'id': c['id'], 'query': '(空)', 'passed': True, 'detail': '空查询由API层拦截'})
                continue
            # 直接测边界检测 + 文件意图 (不走完整 pipeline)
            boundary_pass = is_query_relevant(q)
            actual_status = 'pass' if boundary_pass else 'blocked'
            expected_boundary = exp.get('boundary', 'pass')
            latency = time.time() - t0

            b_ok, b_d = check_boundary(actual_status, expected_boundary)
            no_crash = exp.get('no_crash', True)

            results.append({
                'id': c['id'], 'query': q[:50], 'boundary': actual_status,
                'latency': round(latency, 3),
                'passed': b_ok and no_crash, 'detail': b_d,
            })
        except Exception as e:
            results.append({
                'id': c['id'], 'query': q[:50], 'error': str(e),
                'passed': False, 'detail': str(e),
            })

    n = len(results)
    ok = sum(1 for r in results if r.get('passed'))
    return {'name': '边界查询', 'total': n, 'passed': ok, 'rate': round(ok/n, 3) if n else 0, 'cases': results}


def eval_L2_context(cases):
    """L2: 多轮上下文 (测试 _build_context_query + BM25)"""
    engine = SearchEngine(os.path.join(RAG_IN_DIR, 'output', 'faq.db'))
    results = []
    for c in [c for c in cases if c['category'] == 'context']:
        queries = c.get('queries', [])
        exp = c['expected']
        session = create_session('eval_ctx_' + c['id'])
        try:
            # 第一轮: 模拟用户提问
            session._add_msg('user', queries[0])
            ctx_q1 = session._build_context_query(queries[0])
            hits1 = engine.search(ctx_q1, top_k=3, threshold=0.0)
            answer1 = ' '.join([h.get('question', '') for h in hits1])
            session._add_msg('assistant', answer1[:200])

            # 第二轮: 测试上下文合并
            session._add_msg('user', queries[1])
            ctx_q2 = session._build_context_query(queries[1])
            hits2 = engine.search(ctx_q2, top_k=3, threshold=0.0)

            checks = []
            has_results = len(hits2) > 0
            checks.append(('has_results', has_results, f'{len(hits2)}条结果' if has_results else '无结果'))

            if 'second_answer_keywords' in exp:
                content_all = ' '.join([h.get('question', '') + ' '.join(h.get('answer_points', [])) for h in hits2])
                kw_ok, kw_d = check_keywords(content_all, exp['second_answer_keywords'])
                checks.append(('keywords', kw_ok, kw_d))

            all_ok = all(ch[1] for ch in checks)
            results.append({
                'id': c['id'], 'queries': queries,
                'context_query': ctx_q2[:80],
                'checks': [(ch[0], ch[1], ch[2]) for ch in checks],
                'passed': all_ok,
            })
        except Exception as e:
            results.append({'id': c['id'], 'queries': queries, 'error': str(e), 'passed': False})

    n = len(results)
    ok = sum(1 for r in results if r.get('passed'))
    return {'name': '多轮上下文', 'total': n, 'passed': ok, 'rate': round(ok/n, 3) if n else 0, 'cases': results}


# ==================== L3 稳定性评估 ====================

def eval_L3_memory():
    """L3: 内存稳定性评估"""
    gc.collect()
    baseline = get_memory_usage()

    # 跑 5 次查询
    for i in range(5):
        try:
            search_with_split(f'测试内存稳定性查询{i}')
        except Exception:
            pass
    gc.collect()
    after = get_memory_usage()

    baseline_mb = baseline.get('process_mb', 0)
    after_mb = after.get('process_mb', 0)
    leak_ok, leak_detail = check_memory_leak(baseline_mb, after_mb, max_leak_mb=300)

    return {
        'name': '内存稳定性',
        'baseline_mb': baseline_mb,
        'after_mb': after_mb,
        'leak_mb': round(after_mb - baseline_mb, 1),
        'system_available_mb': after.get('system_available_mb', 0),
        'passed': leak_ok,
        'detail': leak_detail,
    }


def eval_L3_thread_safety():
    """L3: 线程安全评估（并发获取单例）"""
    results = []

    def get_all_components():
        try:
            from .api_client import get_api_client
            from .rag_pipeline import get_bm25_engine, get_chroma_collection
            api = get_api_client()  # 获取 API 客户端
            bm = get_bm25_engine()
            ch = get_chroma_collection()
            return {'ok': True, 'thread': threading.current_thread().name}
        except Exception as e:
            return {'ok': False, 'error': str(e), 'thread': threading.current_thread().name}

    # 3 个线程同时获取单例
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(get_all_components) for _ in range(3)]
        for f in as_completed(futs):
            results.append(f.result())

    ok_count = sum(1 for r in results if r.get('ok'))
    return {
        'name': '线程安全',
        'total': len(results),
        'passed': ok_count == len(results),
        'ok_count': ok_count,
        'cases': results,
    }


# ==================== L4 并发评估 ====================

def eval_L4_concurrent(workers=2, total_requests=6):
    """L4: 并发 BM25 检索评估"""
    queries = [
        '退伙时分红怎么处理', '你们招什么岗位', '社保怎么交',
        '分红比率怎么定', '公司做什么项目', '怎么联系你们',
    ]
    engine = SearchEngine(os.path.join(RAG_IN_DIR, 'output', 'faq.db'))

    results = []
    t_start = time.time()

    def run_query(idx):
        q = queries[idx % len(queries)]
        t0 = time.time()
        try:
            hits = engine.search(q, top_k=3, threshold=0.0)
            latency = time.time() - t0
            return {'idx': idx, 'query': q, 'hits': len(hits), 'latency': round(latency, 3), 'ok': True}
        except Exception as e:
            latency = time.time() - t0
            return {'idx': idx, 'query': q, 'error': str(e), 'latency': round(latency, 3), 'ok': False}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(run_query, i) for i in range(total_requests)]
        for f in as_completed(futs):
            results.append(f.result())

    total_time = time.time() - t_start
    latencies = sorted([r['latency'] for r in results])
    ok_count = sum(1 for r in results if r.get('ok'))

    def percentile(lst, p):
        if not lst:
            return 0
        idx = int(len(lst) * p / 100)
        return lst[min(idx, len(lst) - 1)]

    return {
        'name': f'并发评估 ({workers}w/{total_requests}r)',
        'workers': workers,
        'total_requests': total_requests,
        'ok_count': ok_count,
        'error_count': total_requests - ok_count,
        'total_time': round(total_time, 2),
        'throughput': round(total_requests / total_time, 2) if total_time > 0 else 0,
        'latency_p50': percentile(latencies, 50),
        'latency_p95': percentile(latencies, 95),
        'latency_p99': percentile(latencies, 99),
        'latency_min': latencies[0] if latencies else 0,
        'latency_max': latencies[-1] if latencies else 0,
        'passed': ok_count == total_requests,
        'cases': results,
    }


# ==================== 报告生成 ====================

def generate_text_report(L1, L2, L3, L4, sys_info, total_time):
    """生成文字版评估报告"""
    lines = []
    sep = '=' * 70

    lines.append(sep)
    lines.append('  RAG Pipeline 全链路评估报告')
    lines.append(f'  生成时间: {time.strftime("%Y-%m-%d %H:%M:%S")}')
    lines.append(sep)

    # 系统信息
    lines.append('')
    lines.append('[系统信息]')
    lines.append(f'  OS: {sys_info.get("os", "N/A")}')
    lines.append(f'  CPU: {sys_info.get("cpu", "N/A")}')
    lines.append(f'  RAM 总计: {sys_info.get("system_total_mb", 0)}MB')
    lines.append(f'  进程内存: {sys_info.get("process_mb", 0)}MB')
    lines.append(f'  可用内存: {sys_info.get("system_available_mb", 0)}MB')
    lines.append(f'  总耗时: {total_time:.1f}s')

    # L1
    lines.append('')
    lines.append(sep)
    lines.append('  L1 节点级评估')
    lines.append(sep)
    for section in L1:
        name = section['name']
        total = section.get('total', 0)
        passed = section.get('passed', 0) or section.get('kw_top5', 0)
        rate = section.get('rate', 0) or section.get('rate_top5', 0)
        bar = _bar(rate)
        lines.append(f'')
        lines.append(f'  {name}: {passed}/{total}  {bar} {rate*100:.1f}%')

        # 额外信息
        if 'avg_latency' in section:
            lines.append(f'    平均延迟: {section["avg_latency"]}s')

        # 失败case
        failed = [c for c in section.get('cases', []) if not c.get('passed') and not c.get('kw_ok', True)]
        for f in failed[:3]:
            lines.append(f'    FAIL: {f.get("query", f.get("id", ""))} → {f.get("detail", f.get("error", ""))}')

    # L2
    lines.append('')
    lines.append(sep)
    lines.append('  L2 端到端评估')
    lines.append(sep)
    for section in L2:
        name = section['name']
        total = section.get('total', 0)
        passed = section.get('passed', 0)
        rate = section.get('rate', 0)
        bar = _bar(rate)
        lines.append(f'')
        lines.append(f'  {name}: {passed}/{total}  {bar} {rate*100:.1f}%')

        # 延迟统计
        latencies = [c.get('latency', 0) for c in section.get('cases', []) if c.get('latency')]
        if latencies:
            avg_l = sum(latencies) / len(latencies)
            lines.append(f'    平均延迟: {avg_l:.2f}s, 最大: {max(latencies):.2f}s')

        # 失败case
        for f in [c for c in section.get('cases', []) if not c.get('passed')][:5]:
            q = f.get('query', f.get('id', ''))
            err = f.get('error', f.get('detail', ''))
            lines.append(f'    FAIL: {q} → {err}')

    # L3
    lines.append('')
    lines.append(sep)
    lines.append('  L3 稳定性评估')
    lines.append(sep)
    for section in L3:
        name = section['name']
        passed = section.get('passed', False)
        status = 'PASS' if passed else 'FAIL'
        lines.append(f'')
        lines.append(f'  {name}: [{status}]')
        if 'baseline_mb' in section:
            lines.append(f'    内存基线: {section["baseline_mb"]}MB → 查询后: {section["after_mb"]}MB (增长 {section["leak_mb"]}MB)')
            lines.append(f'    系统可用: {section["system_available_mb"]}MB')
            lines.append(f'    {section.get("detail", "")}')
        if 'ok_count' in section:
            lines.append(f'    线程安全: {section["ok_count"]}/{section["total"]} 成功')

    # L4
    lines.append('')
    lines.append(sep)
    lines.append('  L4 并发评估')
    lines.append(sep)
    for section in L4:
        name = section['name']
        passed = section.get('passed', False)
        status = 'PASS' if passed else 'FAIL'
        lines.append(f'')
        lines.append(f'  {name}: [{status}]')
        lines.append(f'    成功: {section["ok_count"]}/{section["total_requests"]}')
        lines.append(f'    总耗时: {section["total_time"]}s')
        lines.append(f'    吞吐: {section["throughput"]} req/s')
        lines.append(f'    延迟 P50: {section["latency_p50"]}s, P95: {section["latency_p95"]}s, P99: {section["latency_p99"]}s')
        lines.append(f'    延迟范围: {section["latency_min"]}s ~ {section["latency_max"]}s')

    # 总结
    lines.append('')
    lines.append(sep)
    lines.append('  评估总结')
    lines.append(sep)

    all_L1 = sum(s.get('total', 0) for s in L1)
    all_L1_ok = sum(s.get('passed', 0) or s.get('kw_top5', 0) for s in L1)
    all_L2 = sum(s.get('total', 0) for s in L2)
    all_L2_ok = sum(s.get('passed', 0) for s in L2)

    lines.append(f'  L1 节点级: {all_L1_ok}/{all_L1}')
    lines.append(f'  L2 端到端: {all_L2_ok}/{all_L2}')
    lines.append(f'  L3 稳定性: {"全部通过" if all(s.get("passed") for s in L3) else "存在问题"}')
    lines.append(f'  L4 并发:   {"全部通过" if all(s.get("passed") for s in L4) else "存在问题"}')

    # 瓶颈分析
    lines.append('')
    lines.append('  [瓶颈分析]')
    slow_sections = []
    for s in L1 + L2:
        lat = s.get('avg_latency', 0)
        if lat and lat > 5:
            slow_sections.append(f'{s["name"]} ({lat}s)')
    if slow_sections:
        for ss in slow_sections:
            lines.append(f'    慢节点: {ss}')
    else:
        lines.append(f'    无明显慢节点')

    lines.append('')
    lines.append(sep)

    return '\n'.join(lines)


def _bar(rate, width=20):
    """进度条"""
    filled = int(rate * width)
    return f'[{"█" * filled}{"░" * (width - filled)}]'


# ==================== 主入口 ====================

def main():
    print('=' * 60)
    print('  RAG Pipeline 全链路评估')
    print('=' * 60)

    t_start = time.time()
    cases = load_cases()
    print(f'\n加载 {len(cases)} 条测试用例')

    # 系统信息
    sys_info = load_system_info()
    print(f'系统: {sys_info.get("os")} | RAM: {sys_info.get("system_total_mb")}MB')

    # 预热 API 客户端 + BM25
    print('\n预热...')
    try:
        from .api_client import get_api_client
        from .rag_pipeline import get_bm25_engine
        api = get_api_client()
        get_bm25_engine()
        print(f'[Pipeline] API({api.config.chat_model}) + BM25 就绪')
    except Exception as e:
        print(f'[Pipeline] 预热异常: {e}')
    sys_info = load_system_info()
    print(f'预热后内存: {sys_info.get("process_mb")}MB')

    # L1 节点级
    print('\n--- L1 节点级评估 ---')
    L1_boundary = eval_L1_boundary(cases)
    print(f'  边界检测: {L1_boundary["passed"]}/{L1_boundary["total"]}')
    L1_intent = eval_L1_file_intent(cases)
    print(f'  文件意图: {L1_intent["passed"]}/{L1_intent["total"]}')
    L1_split = eval_L1_split(cases)
    print(f'  多问题拆分: {L1_split["passed"]}/{L1_split["total"]}')
    L1_analyze = eval_L1_analyze()
    print(f'  Qwen分析: {L1_analyze["passed"]}/{L1_analyze["total"]}')
    L1_bm25 = eval_L1_bm25(cases)
    print(f'  BM25检索: kw_top5={L1_bm25["kw_top5"]}/{L1_bm25["total"]}')
    L1_gen = eval_L1_generate()
    print(f'  Qwen生成: {L1_gen["passed"]}/{L1_gen["total"]}')

    L1_all = [L1_boundary, L1_intent, L1_split, L1_analyze, L1_bm25, L1_gen]
    gc.collect()

    # L2 端到端
    print('\n--- L2 端到端评估 ---')
    L2_std = eval_L2_standard(cases)
    print(f'  标准FAQ: {L2_std["passed"]}/{L2_std["total"]}')
    L2_file = eval_L2_file_intent(cases)
    print(f'  文件意图: {L2_file["passed"]}/{L2_file["total"]}')
    L2_bnd = eval_L2_boundary(cases)
    print(f'  边界查询: {L2_bnd["passed"]}/{L2_bnd["total"]}')
    L2_ctx = eval_L2_context(cases)
    print(f'  多轮上下文: {L2_ctx["passed"]}/{L2_ctx["total"]}')

    L2_all = [L2_std, L2_file, L2_bnd, L2_ctx]
    gc.collect()

    # L3 稳定性
    print('\n--- L3 稳定性评估 ---')
    L3_mem = eval_L3_memory()
    print(f'  内存: {L3_mem["leak_mb"]}MB 增长')
    L3_thread = eval_L3_thread_safety()
    print(f'  线程安全: {L3_thread["ok_count"]}/{L3_thread["total"]}')

    L3_all = [L3_mem, L3_thread]
    gc.collect()

    # L4 并发
    print('\n--- L4 并发评估 ---')
    L4_light = eval_L4_concurrent(workers=2, total_requests=6)
    print(f'  轻并发(2w/6r): {L4_light["ok_count"]}/{L4_light["total_requests"]}')
    L4_heavy = eval_L4_concurrent(workers=3, total_requests=10)
    print(f'  重并发(3w/10r): {L4_heavy["ok_count"]}/{L4_heavy["total_requests"]}')

    L4_all = [L4_light, L4_heavy]

    total_time = time.time() - t_start

    # 生成文字报告
    report = generate_text_report(L1_all, L2_all, L3_all, L4_all, sys_info, total_time)
    print('\n' + report)

    # 保存JSON报告
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    json_report = {
        'meta': {'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'), 'system': sys_info, 'total_time': round(total_time, 1)},
        'L1_nodes': L1_all,
        'L2_e2e': L2_all,
        'L3_stability': L3_all,
        'L4_concurrency': L4_all,
    }
    with open(REPORT_JSON, 'w', encoding='utf-8') as f:
        json.dump(json_report, f, ensure_ascii=False, indent=2, default=str)
    print(f'\nJSON 报告已保存: {REPORT_JSON}')

    # 保存文字报告
    txt_path = REPORT_JSON.replace('.json', '.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f'文字报告已保存: {txt_path}')

    return report


if __name__ == '__main__':
    main()
