"""
初始化 SQLite 数据库
1. faq + answer_points 结构化表
2. faq_fts FTS5 全文索引表（jieba 分词后存储）
"""
import json
import os
import sqlite3
import jieba

DB_PATH = os.path.join(os.path.dirname(__file__), 'output', 'faq.db')
JSON_PATH = os.path.join(os.path.dirname(__file__), 'output', 'hzhz_parsed.json')


def create_schema(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS faq (
            id          TEXT PRIMARY KEY,
            page        INTEGER,
            question    TEXT NOT NULL,
            keywords    TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS answer_points (
            point_id    TEXT PRIMARY KEY,
            faq_id      TEXT NOT NULL REFERENCES faq(id),
            seq         INTEGER NOT NULL,
            content     TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_ap_faq ON answer_points(faq_id);
    """)


def create_fts(conn):
    """创建 FTS5 虚拟表，存储 jieba 分词后的文本"""
    conn.executescript("""
        DROP TABLE IF EXISTS faq_fts;
        CREATE VIRTUAL TABLE faq_fts USING fts5(
            faq_id,
            question,
            keywords,
            content,
            tokenize='unicode61'
        );
    """)


def tokenize_text(text):
    """jieba 分词，返回空格分隔的字符串（FTS5 用空格做分词边界）"""
    return ' '.join(jieba.cut(text))


def import_data(conn, json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    conn.execute("DELETE FROM answer_points")
    conn.execute("DELETE FROM faq")

    for item in data['faq']:
        conn.execute(
            "INSERT INTO faq (id, page, question, keywords) VALUES (?, ?, ?, ?)",
            (item['id'], item['page'], item['question'], item.get('keywords', ''))
        )
        for seq, pt in enumerate(item['answer_points'], 1):
            conn.execute(
                "INSERT INTO answer_points (point_id, faq_id, seq, content) VALUES (?, ?, ?, ?)",
                (pt['point_id'], item['id'], seq, pt['content'])
            )

    conn.commit()


def build_fts_index(conn):
    """从 faq + answer_points 构建 FTS5 索引"""
    faqs = conn.execute("SELECT id, question, keywords FROM faq").fetchall()
    for faq_id, question, keywords in faqs:
        points = conn.execute(
            "SELECT content FROM answer_points WHERE faq_id=? ORDER BY seq",
            (faq_id,)
        ).fetchall()
        answers = ' '.join(p[0] for p in points)

        # jieba 分词后存入 FTS5
        tok_question = tokenize_text(question)
        tok_keywords = tokenize_text(keywords)
        tok_content = tokenize_text(answers)

        conn.execute(
            "INSERT INTO faq_fts (faq_id, question, keywords, content) VALUES (?, ?, ?, ?)",
            (faq_id, tok_question, tok_keywords, tok_content)
        )

    conn.commit()


def verify(conn):
    faq_count = conn.execute("SELECT COUNT(*) FROM faq").fetchone()[0]
    pt_count = conn.execute("SELECT COUNT(*) FROM answer_points").fetchone()[0]
    fts_count = conn.execute("SELECT COUNT(*) FROM faq_fts").fetchone()[0]
    print(f"  faq: {faq_count} 条")
    print(f"  answer_points: {pt_count} 条")
    print(f"  faq_fts: {fts_count} 条")

    orphans = conn.execute("""
        SELECT ap.point_id FROM answer_points ap
        LEFT JOIN faq f ON ap.faq_id = f.id
        WHERE f.id IS NULL
    """).fetchall()
    if orphans:
        print(f"  ⚠️ 孤立要点: {len(orphans)}")
    else:
        print("  ✅ 外键完整")

    # FTS5 检索测试
    test_query = tokenize_text("社保")
    rows = conn.execute(
        "SELECT faq_id, bm25(faq_fts) as score FROM faq_fts WHERE faq_fts MATCH ? ORDER BY score LIMIT 3",
        (test_query,)
    ).fetchall()
    print(f"  FTS5 测试 \"社保\": {[(r[0], round(r[1], 3)) for r in rows]}")

    rows = conn.execute(
        "SELECT faq_id, bm25(faq_fts) as score FROM faq_fts WHERE faq_fts MATCH ? ORDER BY score LIMIT 3",
        (tokenize_text("靠谱"),)
    ).fetchall()
    print(f"  FTS5 测试 \"靠谱\": {[(r[0], round(r[1], 3)) for r in rows]}")


def main():
    db_path = os.path.abspath(DB_PATH)
    json_path = os.path.abspath(JSON_PATH)

    print(f"数据库: {db_path}")
    print(f"数据源: {json_path}\n")

    conn = sqlite3.connect(db_path)

    print("[1/4] 创建表结构...")
    create_schema(conn)

    print("[2/4] 导入数据...")
    import_data(conn, json_path)

    print("[3/4] 构建 FTS5 索引...")
    create_fts(conn)
    build_fts_index(conn)

    print("[4/4] 校验...")
    verify(conn)

    conn.close()
    print(f"\n完成: {db_path}")


if __name__ == '__main__':
    main()
