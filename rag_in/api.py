"""
FAQ 检索 API
POST /search       - 单条查询，返回 top-k 结果（含置信度过滤）
POST /rag          - 单次 RAG 检索 (无 session)
POST /rag/chat     - Session 模式 RAG 对话 (含追问+人工触发)
GET  /eval         - 跑完整评测集，返回自动化指标
GET  /rag/status   - 查看系统状态
"""
import os
import threading
import time
from urllib.parse import quote
from flask import Flask, request, jsonify, render_template, send_file
from .search_engine import SearchEngine, CONFIDENCE_THRESHOLD

DB_PATH = os.path.join(os.path.dirname(__file__), 'output', 'faq.db')

app = Flask(__name__, template_folder='templates')
engine = SearchEngine(DB_PATH)

# Session 池 (内存中, 重启丢失)
_sessions = {}


def _cleanup_task():
    """后台清理任务：每60秒清理过期缓存和会话"""
    from .cache_manager import get_query_cache, get_session_manager
    while True:
        time.sleep(60)
        try:
            cache = get_query_cache()
            session_mgr = get_session_manager()
            cache_expired = cache.cleanup()
            session_expired = session_mgr.cleanup()
            if cache_expired or session_expired:
                print(f'[Cleanup] 缓存过期: {cache_expired}, 会话超时: {session_expired}')
        except Exception as e:
            print(f'[Cleanup] 错误: {e}')


# 启动后台清理线程
_cleanup_thread = threading.Thread(target=_cleanup_task, daemon=True)
_cleanup_thread.start()


@app.route('/')
def index():
    return render_template('index.html')

# ─── 评测数据 ───
QUERY_VARIANTS = {
    "hzhz_Q1": ["你们公司是做什么的", "公司基本情况介绍一下", "你们是什么公司", "公司背景是什么"],
    "hzhz_Q2": ["你们的合作模式怎么理解", "有没有类似的公司可以参考", "华为合伙制和你们一样吗", "怎么理解你们的分享协作模式", "用什么例子能理解你们的模式"],
    "hzhz_Q3": ["项目是哪里来的", "是外包项目还是自研", "项目来源是什么", "你们做的项目是自己开发的吗"],
    "hzhz_Q4": ["具体工作是什么样的", "工作有什么要求", "能远程办公吗", "有底薪吗", "要交押金吗"],
    "hzhz_Q5": ["从多个角度介绍一下公司", "公司从经济角度怎么理解", "你们的公平性怎么保证", "公司理念是什么"],
    "hzhz_Q6": ["为什么不发工资", "干活不给钱是什么道理", "没有工资怎么活", "合伙人和员工有什么区别", "为什么是分红不是工资"],
    "hzhz_Q7": ["你们招什么岗位", "有哪些职位可以做", "需要什么技术栈", "有前端开发的岗位吗", "测试工程师招不招"],
    "hzhz_Q8": ["产品经理具体做什么", "产品经理需要什么经验", "PM的职责是什么", "产品经理岗位详细说明"],
    "hzhz_Q9": ["为什么要分分红权", "看好市场为什么还要分出去", "分红权分配的原因", "自己留着不好吗"],
    "hzhz_Q10": ["没有收入怎么做合伙人", "前期没工资怎么坚持", "做合伙人有什么好处", "35岁危机怎么应对", "职业瓶颈怎么办"],
    "hzhz_Q11": ["合伙理念是什么", "你们怎么看待合伙人关系", "长期合作的理念是什么", "公司和员工是什么关系"],
    "hzhz_Q12": ["什么时候能赚钱", "项目多久能有收益", "什么时候能分红", "收益预期是多少"],
    "hzhz_Q13": ["成功率高吗", "创业成功的概率大不大", "项目能做成吗", "失败的可能性有多大"],
    "hzhz_Q14": ["钱谁出", "公司运营费用谁承担", "需要我投钱吗", "资金从哪里来"],
    "hzhz_Q15": ["有什么保障", "我的权益怎么保证", "靠谱吗", "能保证赚钱吗", "合作可靠吗"],
    "hzhz_Q16": ["分红怎么保证透明", "会不会拖欠分红", "怎么知道分红算得对不对", "逾期分红怎么处理"],
    "hzhz_Q17": ["怎么协作", "工作时间自由吗", "需要坐班吗", "怎么安排工作", "多人沟通怎么做"],
    "hzhz_Q18": ["运营怎么做", "产品怎么推广", "运营计划是什么", "怎么让用户知道产品"],
    "hzhz_Q19": ["项目要做多久", "有时间限制吗", "什么时候能上线", "项目周期多长"],
    "hzhz_Q20": ["怎么保证项目进度", "没有截止日期怎么推进", "进度怎么管控", "拖延了怎么办"],
    "hzhz_Q21": ["社保怎么交", "五险一金怎么办", "兼职有社保吗", "灵活就业社保怎么处理"],
    "hzhz_Q22": ["怎么联系你们", "下一步怎么做", "沟通流程是什么", "想加入怎么操作", "签约流程是什么"],
}


@app.route('/search', methods=['POST'])
def search():
    data = request.get_json(force=True)
    query = data.get('query', '').strip()
    top_k = data.get('top_k', 3)
    threshold = data.get('threshold', CONFIDENCE_THRESHOLD)

    if not query:
        return jsonify({'error': 'query 不能为空'}), 400

    results = engine.search(query, top_k=top_k, threshold=threshold)
    return jsonify({
        'query': query,
        'top_k': top_k,
        'threshold': threshold,
        'hit': len(results) > 0,
        'results': results,
    })


@app.route('/rag', methods=['POST'])
def rag():
    """单次 RAG 检索 (支持多问题拆分+并行检索)"""
    data = request.get_json(force=True)
    query = data.get('query', '').strip()
    threshold = data.get('threshold', 0.8)

    if not query:
        return jsonify({'error': 'query 不能为空'}), 400

    from .rag_pipeline import search_with_split
    result = search_with_split(query, bm25_threshold=threshold)

    return jsonify({
        'query': query,
        'status': result.get('status'),
        'answer': result.get('answer'),
        'sub_questions': result.get('sub_questions', []),
        'total_time': result.get('total_time'),
    })


@app.route('/rag/memory', methods=['GET'])
def rag_memory():
    """查看内存使用状态"""
    from .rag_pipeline import get_memory_usage
    return jsonify(get_memory_usage())


@app.route('/rag/status', methods=['GET'])
def rag_status():
    """查看系统状态（熔断器+队列+缓存）"""
    from .rag_pipeline import get_all_circuit_breakers, get_memory_usage
    from .request_queue import get_request_queue
    from .cache_manager import get_query_cache, get_session_manager

    cb_status = get_all_circuit_breakers()
    mem_status = get_memory_usage()

    try:
        queue = get_request_queue()
        queue_stats = queue.get_stats()
    except:
        queue_stats = {'note': '队列未初始化'}

    cache_stats = get_query_cache().get_stats()
    session_stats = get_session_manager().get_stats()

    return jsonify({
        'memory': mem_status,
        'circuit_breakers': cb_status,
        'queue': queue_stats,
        'cache': cache_stats,
        'sessions': session_stats,
    })


# 任务结果存储（内存中）
_task_results = {}


@app.route('/rag/chat/async', methods=['POST'])
def rag_chat_async():
    """
    异步 RAG 对话（消息队列模式）
    请求: {query, session_id?}
    响应: {task_id, status: 'queued'}
    客户端轮询 GET /rag/task/{task_id} 获取结果
    """
    import uuid
    data = request.get_json(force=True)
    query = data.get('query', '').strip()
    session_id = data.get('session_id', '')

    if not query:
        return jsonify({'error': 'query 不能为空'}), 400

    # 生成任务ID
    task_id = str(uuid.uuid4())[:8]

    # 检查缓存
    from .cache_manager import get_query_cache
    cache = get_query_cache()
    cached_result = cache.get(query)
    if cached_result and not session_id:
        _task_results[task_id] = {'status': 'completed', 'result': cached_result}
        return jsonify({'task_id': task_id, 'status': 'completed', 'result': cached_result})

    # 提交到队列
    from .request_queue import get_request_queue
    queue = get_request_queue()

    def process_task():
        """处理任务"""
        try:
            from .rag_pipeline import create_session
            from .cache_manager import get_session_manager

            session_mgr = get_session_manager()

            # 获取或创建 session
            session = None
            if session_id:
                session = session_mgr.get(session_id)
                if session is None:
                    session = create_session(session_id)
                    session_mgr.set(session_id, session)
            else:
                session = create_session(session_id)
                session_mgr.set(session.session_id, session)

            # 处理请求
            result = session.chat_with_retry(query)

            # 新 session 首次响应附带欢迎语
            if session.is_new:
                from .rag_pipeline import WELCOME_MSG
                result['welcome'] = WELCOME_MSG
                session.is_new = False

            # 文件意图: 将绝对路径转为下载 URL
            if result.get('files'):
                result['file_urls'] = [
                    f'/download/{quote(os.path.basename(f))}' for f in result['files']
                ]
                del result['files']

            # 人工触发时返回对话记录路径
            if result.get('need_human'):
                result['chat_log'] = session._save_path

            # 缓存结果
            if result.get('status') == 'answered' and not session_id:
                cache.set(query, result)

            # 存储结果
            _task_results[task_id] = {'status': 'completed', 'result': result}

        except Exception as e:
            _task_results[task_id] = {'status': 'failed', 'error': str(e)}

    # 提交到队列
    try:
        future = queue.submit(process_task)
        _task_results[task_id] = {'status': 'queued', 'future': future}
        return jsonify({'task_id': task_id, 'status': 'queued'})
    except Exception as e:
        return jsonify({'error': f'队列提交失败: {e}'}), 500


@app.route('/rag/task/<task_id>', methods=['GET'])
def get_task_result(task_id):
    """
    获取异步任务结果
    响应: {status: 'queued'|'processing'|'completed'|'failed', result?: {...}}
    """
    if task_id not in _task_results:
        return jsonify({'error': '任务不存在'}), 404

    task = _task_results[task_id]

    if task['status'] == 'queued':
        # 检查是否已完成
        if 'future' in task and task['future'].done():
            try:
                task['future'].result()  # 触发异常（如果有）
                task['status'] = 'completed'
            except Exception as e:
                task['status'] = 'failed'
                task['error'] = str(e)

    if task['status'] == 'completed':
        result = task.get('result', {})
        # 清理任务
        del _task_results[task_id]
        return jsonify({'status': 'completed', 'result': result})
    elif task['status'] == 'failed':
        error = task.get('error', '未知错误')
        del _task_results[task_id]
        return jsonify({'status': 'failed', 'error': error})
    else:
        return jsonify({'status': task['status']})


@app.route('/rag/chat', methods=['POST'])
def rag_chat():
    """
    Session 模式 RAG 对话
    请求: {query, session_id?}
    响应: {status, answer, need_human, session_id, chat_log?}
    """
    data = request.get_json(force=True)
    query = data.get('query', '').strip()
    session_id = data.get('session_id', '')

    if not query:
        return jsonify({'error': 'query 不能为空'}), 400

    from .rag_pipeline import create_session
    from .cache_manager import get_query_cache, get_session_manager

    cache = get_query_cache()
    session_mgr = get_session_manager()

    # 检查查询缓存（相同问题直接返回缓存结果）
    cached_result = cache.get(query)
    if cached_result and not session_id:
        return jsonify(cached_result)

    # 复用或创建 session（支持超时管理）
    session = None
    if session_id:
        session = session_mgr.get(session_id)
        if session is None:
            # 会话超时，创建新会话
            session = create_session(session_id)
            session_mgr.set(session_id, session)
    else:
        session = create_session(session_id)
        session_mgr.set(session.session_id, session)

    result = session.chat_with_retry(query)

    # 新 session 首次响应附带欢迎语
    if session.is_new:
        from .rag_pipeline import WELCOME_MSG
        result['welcome'] = WELCOME_MSG
        session.is_new = False

    # 文件意图: 将绝对路径转为下载 URL (URL编码文件名)
    if result.get('files'):
        result['file_urls'] = [
            f'/download/{quote(os.path.basename(f))}' for f in result['files']
        ]
        del result['files']

    # 人工触发时返回对话记录路径
    if result.get('need_human'):
        result['chat_log'] = session._save_path

    # 缓存结果（只缓存成功回答，不缓存追问）
    if result.get('status') == 'answered' and not session_id:
        cache.set(query, result)

    return jsonify(result)


@app.route('/download/<path:filename>', methods=['GET'])
def download(filename):
    """下载 data 目录下的文件"""
    from urllib.parse import unquote
    filename = unquote(filename)
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    filepath = os.path.join(data_dir, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': '文件不存在'}), 404
    return send_file(filepath, as_attachment=True)


@app.route('/eval', methods=['GET'])
def eval():
    total = 0
    top1_correct = 0
    top3_correct = 0
    no_hit = 0       # 置信度过滤后无结果
    detail = []

    for expected_id, variants in QUERY_VARIANTS.items():
        for query in variants:
            total += 1
            results = engine.search(query, top_k=3)
            top_ids = [r['faq_id'] for r in results]

            if not results:
                no_hit += 1
                detail.append({
                    'query': query,
                    'expected': expected_id,
                    'got_top1': None,
                    'top1_score': 0,
                    'top1_confidence': 0,
                    'top3': [],
                    'reason': 'below_threshold',
                })
                continue

            hit_top1 = (top_ids[0] == expected_id)
            hit_top3 = (expected_id in top_ids)

            if hit_top1:
                top1_correct += 1
            if hit_top3:
                top3_correct += 1

            if not hit_top1:
                detail.append({
                    'query': query,
                    'expected': expected_id,
                    'got_top1': top_ids[0],
                    'top1_score': results[0]['score'],
                    'top1_confidence': results[0]['confidence'],
                    'top3': top_ids,
                    'reason': 'wrong_match',
                })

    # 按问题统计
    per_question = {}
    for expected_id, variants in QUERY_VARIANTS.items():
        q_total = len(variants)
        q_top1 = 0
        q_top3 = 0
        q_nohit = 0
        for query in variants:
            results = engine.search(query, top_k=3)
            top_ids = [r['faq_id'] for r in results]
            if not results:
                q_nohit += 1
            else:
                if top_ids[0] == expected_id:
                    q_top1 += 1
                if expected_id in top_ids:
                    q_top3 += 1
        per_question[expected_id] = {
            'top1': q_top1,
            'top3': q_top3,
            'no_hit': q_nohit,
            'total': q_total,
            'top1_rate': round(q_top1 / q_total, 3),
            'top3_rate': round(q_top3 / q_total, 3),
        }

    responded = total - no_hit
    return jsonify({
        'threshold': CONFIDENCE_THRESHOLD,
        'total_queries': total,
        'responded': responded,
        'no_hit': no_hit,
        'coverage': round(responded / total, 3),
        'top1_correct': top1_correct,
        'top3_correct': top3_correct,
        'top1_precision': round(top1_correct / responded, 3) if responded else 0,
        'top3_precision': round(top3_correct / responded, 3) if responded else 0,
        'top1_recall': round(top1_correct / total, 3),
        'top3_recall': round(top3_correct / total, 3),
        'per_question': per_question,
        'failures': detail,
    })


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
