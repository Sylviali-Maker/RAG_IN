"""
BM25 检索评估脚本
基于 22 个 FAQ question 的变体查询，评估召回率、精确率、F1
"""
import json
import os
import jieba
from rank_bm25 import BM25Okapi

# ─── 变体数据 ───
# 每个 question_id 对应 4-5 条用户可能的提问变体
QUERY_VARIANTS = {
    "hzhz_Q1": [
        "你们公司是做什么的",
        "公司基本情况介绍一下",
        "你们是什么公司",
        "公司背景是什么",
    ],
    "hzhz_Q2": [
        "你们的合作模式怎么理解",
        "有没有类似的公司可以参考",
        "华为合伙制和你们一样吗",
        "怎么理解你们的分享协作模式",
        "用什么例子能理解你们的模式",
    ],
    "hzhz_Q3": [
        "项目是哪里来的",
        "是外包项目还是自研",
        "项目来源是什么",
        "你们做的项目是自己开发的吗",
    ],
    "hzhz_Q4": [
        "具体工作是什么样的",
        "工作有什么要求",
        "能远程办公吗",
        "有底薪吗",
        "要交押金吗",
    ],
    "hzhz_Q5": [
        "从多个角度介绍一下公司",
        "公司从经济角度怎么理解",
        "你们的公平性怎么保证",
        "公司理念是什么",
    ],
    "hzhz_Q6": [
        "为什么不发工资",
        "干活不给钱是什么道理",
        "没有工资怎么活",
        "合伙人和员工有什么区别",
        "为什么是分红不是工资",
    ],
    "hzhz_Q7": [
        "你们招什么岗位",
        "有哪些职位可以做",
        "需要什么技术栈",
        "有前端开发的岗位吗",
        "测试工程师招不招",
    ],
    "hzhz_Q8": [
        "产品经理具体做什么",
        "产品经理需要什么经验",
        "PM的职责是什么",
        "产品经理岗位详细说明",
    ],
    "hzhz_Q9": [
        "为什么要分分红权",
        "看好市场为什么还要分出去",
        "分红权分配的原因",
        "自己留着不好吗",
    ],
    "hzhz_Q10": [
        "没有收入怎么做合伙人",
        "前期没工资怎么坚持",
        "做合伙人有什么好处",
        "35岁危机怎么应对",
        "职业瓶颈怎么办",
    ],
    "hzhz_Q11": [
        "合伙理念是什么",
        "你们怎么看待合伙人关系",
        "长期合作的理念是什么",
        "公司和员工是什么关系",
    ],
    "hzhz_Q12": [
        "什么时候能赚钱",
        "项目多久能有收益",
        "什么时候能分红",
        "收益预期是多少",
    ],
    "hzhz_Q13": [
        "成功率高吗",
        "创业成功的概率大不大",
        "项目能做成吗",
        "失败的可能性有多大",
    ],
    "hzhz_Q14": [
        "钱谁出",
        "公司运营费用谁承担",
        "需要我投钱吗",
        "资金从哪里来",
    ],
    "hzhz_Q15": [
        "有什么保障",
        "我的权益怎么保证",
        "靠谱吗",
        "能保证赚钱吗",
        "合作可靠吗",
    ],
    "hzhz_Q16": [
        "分红怎么保证透明",
        "会不会拖欠分红",
        "怎么知道分红算得对不对",
        "逾期分红怎么处理",
    ],
    "hzhz_Q17": [
        "怎么协作",
        "工作时间自由吗",
        "需要坐班吗",
        "怎么安排工作",
        "多人沟通怎么做",
    ],
    "hzhz_Q18": [
        "运营怎么做",
        "产品怎么推广",
        "运营计划是什么",
        "怎么让用户知道产品",
    ],
    "hzhz_Q19": [
        "项目要做多久",
        "有时间限制吗",
        "什么时候能上线",
        "项目周期多长",
    ],
    "hzhz_Q20": [
        "怎么保证项目进度",
        "没有截止日期怎么推进",
        "进度怎么管控",
        "拖延了怎么办",
    ],
    "hzhz_Q21": [
        "社保怎么交",
        "五险一金怎么办",
        "兼职有社保吗",
        "灵活就业社保怎么处理",
    ],
    "hzhz_Q22": [
        "怎么联系你们",
        "下一步怎么做",
        "沟通流程是什么",
        "想加入怎么操作",
        "签约流程是什么",
    ],
}

# ─── 同义词映射（查询端扩展）───
SYNONYM_MAP = {
    "靠谱": "保障",
    "稳不稳": "保障",
    "稳当": "保障",
    "可靠": "保障",
    "赚钱": "收益",
    "挣钱": "收益",
    "盈利": "收益",
    "坐班": "全职到岗",
    "上班": "全职到岗",
    "打卡": "全职到岗",
    "工资": "薪资",
    "薪水": "薪资",
    "月薪": "薪资",
    "押金": "投资",
    "交钱": "投资",
    "社保": "五险一金",
    "保险": "五险一金",
    "拖": "拖欠",
    "欠": "拖欠",
    "招": "岗位",
    "职位": "岗位",
    "岗位": "岗位",
    "PM": "产品经理",
    "怎么做": "流程",
    "怎么操作": "流程",
    "步骤": "流程",
    "多久": "周期",
    "多长时间": "周期",
    "什么时候": "何时",
    "啥时候": "何时",
    "成功率": "概率",
    "可能性": "概率",
    "失败": "风险",
    "风险": "风险",
    "好处": "优势",
    "优点": "优势",
    "前景": "市场前景",
    "未来": "前景",
    "推广": "运营",
    "用户": "运营",
    "沟通": "协作",
    "远程": "远程办公",
    "居家": "远程办公",
    "在家": "远程办公",
    "分红": "分红权",
    "分钱": "分红",
    "透明": "分红透明",
    "外包": "自研",
    "兼职": "兼职",
    "全职": "全职",
    "加入": "签约",
    "签约": "签约",
    "合同": "签约",
    "进度": "项目进度",
    "截止": "项目进度",
    "拖延": "项目进度",
    "保障": "保障",
    "权益": "保障",
    "背景": "公司背景",
    "简介": "公司简介",
    "介绍": "公司简介",
}


def expand_query(query):
    """用同义词表扩展查询词，追加到原 query 后面"""
    expanded = [query]
    for slang, standard in SYNONYM_MAP.items():
        if slang in query and standard not in query:
            expanded.append(standard)
    return ' '.join(expanded)


def load_corpus(json_path):
    """加载 FAQ 语料库（question + answer 全文检索）"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    corpus = []
    id_map = []
    for item in data['faq']:
        qid = item['id']
        question = item['question']
        keywords = item.get('keywords', '')
        answers = ' '.join(p['content'] for p in item['answer_points'])
        text = question + ' ' + keywords + ' ' + answers
        corpus.append(text)
        id_map.append(qid)
    return corpus, id_map


def tokenize(text):
    """jieba 分词"""
    return list(jieba.cut(text))


def evaluate(corpus_path):
    """运行 BM25 评估"""
    corpus, id_map = load_corpus(corpus_path)

    # 构建 BM25 索引
    tokenized_corpus = [tokenize(doc) for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)

    # 评估 top-k
    top1_correct = 0
    top3_correct = 0
    total_queries = 0
    results_detail = []

    for qid, variants in QUERY_VARIANTS.items():
        for query in variants:
            total_queries += 1
            expanded = expand_query(query)
            tokenized_query = tokenize(expanded)
            scores = bm25.get_scores(tokenized_query)

            # top-3 索引
            top3_idx = scores.argsort()[-3:][::-1]
            top3_ids = [id_map[i] for i in top3_idx]
            top3_scores = [round(scores[i], 2) for i in top3_idx]

            is_top1 = (top3_ids[0] == qid)
            is_top3 = (qid in top3_ids)

            if is_top1:
                top1_correct += 1
            if is_top3:
                top3_correct += 1

            results_detail.append({
                'query': query,
                'expected': qid,
                'top1': top3_ids[0],
                'top1_score': top3_scores[0],
                'top3': top3_ids,
                'correct_top1': is_top1,
                'correct_top3': is_top3,
            })

    return {
        'total_queries': total_queries,
        'top1_correct': top1_correct,
        'top3_correct': top3_correct,
        'top1_recall': round(top1_correct / total_queries, 3),
        'top3_recall': round(top3_correct / total_queries, 3),
        'detail': results_detail,
    }


def main():
    corpus_path = os.path.join(os.path.dirname(__file__), 'output', 'hzhz_parsed.json')
    print(f"语料库: {corpus_path}\n")

    result = evaluate(corpus_path)

    print(f"总查询数: {result['total_queries']}")
    print(f"Top-1 命中: {result['top1_correct']} (召回率: {result['top1_recall']})")
    print(f"Top-3 命中: {result['top3_correct']} (召回率: {result['top3_recall']})")
    print()

    # 按 question 统计
    from collections import defaultdict
    q_stats = defaultdict(lambda: {'total': 0, 'top1': 0, 'top3': 0})
    for r in result['detail']:
        qid = r['expected']
        q_stats[qid]['total'] += 1
        if r['correct_top1']:
            q_stats[qid]['top1'] += 1
        if r['correct_top3']:
            q_stats[qid]['top3'] += 1

    print("各问题召回率:")
    for qid in sorted(q_stats.keys(), key=lambda x: int(x.split('Q')[1])):
        s = q_stats[qid]
        t1r = s['top1'] / s['total']
        t3r = s['top3'] / s['total']
        mark = '✅' if t1r == 1.0 else ('⚠️' if t3r > 0 else '❌')
        print(f"  {mark} {qid}: top1={s['top1']}/{s['total']}({t1r:.0%}) top3={s['top3']}/{s['total']}({t3r:.0%})")

    # 打印 top-1 失败的查询
    failures = [r for r in result['detail'] if not r['correct_top1']]
    if failures:
        print(f"\nTop-1 失败 ({len(failures)} 条):")
        for f in failures:
            print(f"  [{f['expected']}] \"{f['query']}\"")
            print(f"    -> top1: {f['top1']}({f['top1_score']}), top3: {f['top3']}")
    else:
        print("\n全部通过!")


if __name__ == '__main__':
    main()
