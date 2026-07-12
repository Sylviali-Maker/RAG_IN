"""
FTS5 检索引擎
SQLite FTS5 全文索引 + bm25() 排名，不依赖 Python 内存 BM25
"""
import sqlite3
import jieba

# ─── 配置 ───
CONFIDENCE_THRESHOLD = 0.1

# ─── 同义词映射 ───
SYNONYM_MAP = {
    "靠谱": "保障", "稳不稳": "保障", "稳当": "保障", "可靠": "保障",
    "赚钱": "收益", "挣钱": "收益", "盈利": "收益",
    "坐班": "全职到岗", "上班": "全职到岗", "打卡": "全职到岗",
    "工资": "薪资", "薪水": "薪资", "月薪": "薪资",
    "押金": "投资", "交钱": "投资",
    "社保": "五险一金", "保险": "五险一金",
    "拖": "拖欠", "欠": "拖欠",
    "招": "岗位", "职位": "岗位",
    "PM": "产品经理",
    "怎么做": "流程", "怎么操作": "流程", "步骤": "流程",
    "多久": "周期", "多长时间": "周期",
    "什么时候": "何时", "啥时候": "何时",
    "成功率": "概率", "可能性": "概率",
    "好处": "优势", "优点": "优势",
    "前景": "市场前景",
    "推广": "运营",
    "沟通": "协作", "远程": "远程办公", "居家": "远程办公", "在家": "远程办公",
    "分红": "分红权", "分钱": "分红",
    "加入": "签约", "合同": "签约",
    "进度": "项目进度", "截止": "项目进度", "拖延": "项目进度",
    "背景": "公司背景", "简介": "公司简介", "介绍": "公司简介",
    "退出": "退伙", "退出机制": "退伙", "怎么退": "退伙", "想退": "退伙",
    "没有底薪": "底薪", "无底薪": "底薪", "不发工资": "底薪", "没有工资": "底薪", "工资": "底薪薪资", "底薪": "工资",
    "模式": "合作模式 公司模式", "怎么合作": "合作模式", "运作": "合作模式",
}


def expand_query(query):
    expanded = [query]
    for slang, standard in SYNONYM_MAP.items():
        if slang in query and standard not in query:
            expanded.append(standard)
    return ' '.join(expanded)


FTS5_SPECIAL = set('*+-"():^?!~')

def sanitize_token(token):
    """移除 FTS5 特殊字符"""
    return ''.join(c for c in token if c not in FTS5_SPECIAL)


def tokenize_query(query):
    """jieba 分词，返回 FTS5 MATCH 用的 OR 查询（过滤特殊字符）"""
    tokens = []
    for t in jieba.cut(query):
        t = sanitize_token(t.strip())
        if t and len(t) > 0:
            tokens.append(t)
    return ' OR '.join(tokens)


class SearchEngine:
    def __init__(self, db_path):
        self.db_path = db_path
        self._load_faq_map()

    def _load_faq_map(self):
        """加载 FAQ 完整信息（用于返回结果）"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row

        self.faq_map = {}
        for faq in conn.execute("SELECT * FROM faq").fetchall():
            points = conn.execute(
                "SELECT content FROM answer_points WHERE faq_id=? ORDER BY seq",
                (faq['id'],)
            ).fetchall()
            self.faq_map[faq['id']] = {
                'id': faq['id'],
                'page': faq['page'],
                'question': faq['question'],
                'keywords': faq['keywords'],
                'answer_points': [p['content'] for p in points],
            }

        conn.close()

    def search(self, query, top_k=3, threshold=CONFIDENCE_THRESHOLD):
        """
        检索流程（全部在 SQLite 内完成）：
        1. 同义词扩展 + jieba 分词
        2. FTS5 MATCH 检索
        3. bm25() 排名（分数取负，越大越好）
        4. 置信度归一化 + 阈值过滤
        """
        expanded = expand_query(query)
        fts_query = tokenize_query(expanded)

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row

        try:
            rows = conn.execute("""
                SELECT faq_id, bm25(faq_fts) as raw_score
                FROM faq_fts
                WHERE faq_fts MATCH ?
                ORDER BY raw_score
                LIMIT ?
            """, (fts_query, top_k)).fetchall()
        except Exception:
            conn.close()
            return []

        conn.close()

        if not rows:
            return []

        # bm25() 返回负数，越小越好；取反后越大越好
        scores = [-r['raw_score'] for r in rows]
        max_score = max(scores) if scores else 1.0

        # 固定尺度归一化
        SCALE = 15.0
        results = []
        for i, row in enumerate(rows):
            raw_score = scores[i]
            confidence = round(raw_score / SCALE, 3)

            if confidence < threshold:
                continue

            faq_id = row['faq_id']
            if faq_id not in self.faq_map:
                continue

            results.append({
                'faq_id': faq_id,
                'score': round(raw_score, 2),
                'confidence': confidence,
                'question': self.faq_map[faq_id]['question'],
                'answer_points': self.faq_map[faq_id]['answer_points'],
            })

        return results

    def search_chunks(self, query, top_k=5):
        """搜索 chunk 文档（合同、项目简介、分红等）"""
        expanded = expand_query(query)
        fts_query = tokenize_query(expanded)

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row

        try:
            rows = conn.execute("""
                SELECT chunk_id, source, content, bm25(chunks_fts) as raw_score
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY raw_score
                LIMIT ?
            """, (fts_query, top_k)).fetchall()
        except Exception:
            conn.close()
            return []

        conn.close()

        results = []
        SCALE = 15.0
        CHUNK_CONFIDENCE_THRESHOLD = 0.2  # 过滤低相关性 chunk
        for row in rows:
            raw_score = -row['raw_score']  # 取反，越大越好
            confidence = round(raw_score / SCALE, 3)
            if confidence < CHUNK_CONFIDENCE_THRESHOLD:
                continue
            results.append({
                'chunk_id': row['chunk_id'],
                'source': row['source'],
                'content': row['content'],
                'score': round(raw_score, 2),
                'confidence': confidence,
            })

        return results

    def search_all(self, query, top_k=3):
        """同时搜索 FAQ + chunk 文档，合并返回"""
        faq_results = self.search(query, top_k=top_k, threshold=0.0)
        chunk_results = self.search_chunks(query, top_k=top_k)

        # 统一格式
        combined = []
        for r in faq_results:
            combined.append({
                'type': 'faq',
                'faq_id': r['faq_id'],
                'question': r['question'],
                'content': '\n'.join(r['answer_points']),
                'answer_points': r['answer_points'],
                'score': r['score'],
                'confidence': r['confidence'],
            })
        for r in chunk_results:
            combined.append({
                'type': 'chunk',
                'chunk_id': r['chunk_id'],
                'source': r['source'],
                'content': r['content'],
                'score': r['score'],
                'confidence': r['confidence'],
            })

        # 按 score 排序
        combined.sort(key=lambda x: x['score'], reverse=True)
        return combined[:top_k * 2]
