"""
导入 20个问答 数据到 SQLite + FTS5
"""
import json
import os
import sqlite3
import jieba

DB_PATH = os.path.join(os.path.dirname(__file__), 'rag_in', 'output', 'faq.db')
JSON_PATH = os.path.join(os.path.dirname(__file__), 'rag_in', 'output', '20qa_parsed.json')


def tokenize_text(text):
    """jieba 分词，返回空格分隔的字符串"""
    return ' '.join(jieba.cut(text))


def import_data(conn, json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    imported = 0
    for item in data['faq']:
        faq_id = item['id']

        # 检查是否已存在
        existing = conn.execute("SELECT id FROM faq WHERE id=?", (faq_id,)).fetchone()
        if existing:
            print(f'  跳过 {faq_id} (已存在)')
            continue

        # 插入 faq
        conn.execute(
            "INSERT INTO faq (id, page, question, keywords) VALUES (?, ?, ?, ?)",
            (faq_id, item.get('page', 1), item['question'], item.get('keywords', ''))
        )

        # 插入 answer_points
        for seq, point_content in enumerate(item.get('answer_points', []), 1):
            point_id = f'{faq_id}_P{seq}'
            conn.execute(
                "INSERT INTO answer_points (point_id, faq_id, seq, content) VALUES (?, ?, ?, ?)",
                (point_id, faq_id, seq, point_content)
            )

        imported += 1
        print(f'  导入 {faq_id}: {item["question"][:30]}...')

    conn.commit()
    return imported


def rebuild_fts(conn):
    """重建 FTS5 索引"""
    conn.execute("DROP TABLE IF EXISTS faq_fts")
    conn.execute("""
        CREATE VIRTUAL TABLE faq_fts USING fts5(
            faq_id,
            question,
            keywords,
            content,
            tokenize='unicode61'
        );
    """)

    faqs = conn.execute("SELECT id, question, keywords FROM faq").fetchall()
    for faq_id, question, keywords in faqs:
        points = conn.execute(
            "SELECT content FROM answer_points WHERE faq_id=? ORDER BY seq",
            (faq_id,)
        ).fetchall()
        answers = ' '.join(p[0] for p in points)

        tok_question = tokenize_text(question)
        tok_keywords = tokenize_text(keywords)
        tok_content = tokenize_text(answers)

        conn.execute(
            "INSERT INTO faq_fts (faq_id, question, keywords, content) VALUES (?, ?, ?, ?)",
            (faq_id, tok_question, tok_keywords, tok_content)
        )

    conn.commit()
    print(f'  FTS5 索引: {len(faqs)} 条')


def verify(conn):
    """验证导入结果"""
    faq_count = conn.execute("SELECT COUNT(*) FROM faq").fetchone()[0]
    pt_count = conn.execute("SELECT COUNT(*) FROM answer_points").fetchone()[0]

    print(f'\n统计:')
    print(f'  faq: {faq_count} 条')
    print(f'  answer_points: {pt_count} 条')

    # 测试搜索
    test_queries = ['简单介绍', '远程', '工资', '分红']
    for query in test_queries:
        tok = tokenize_text(query)
        rows = conn.execute(
            "SELECT faq_id, bm25(faq_fts) as score FROM faq_fts WHERE faq_fts MATCH ? ORDER BY score LIMIT 3",
            (tok,)
        ).fetchall()
        print(f'  搜索 "{query}": {[(r[0], round(r[1], 3)) for r in rows]}')


def main():
    db_path = os.path.abspath(DB_PATH)
    json_path = os.path.abspath(JSON_PATH)

    print(f'数据库: {db_path}')
    print(f'数据源: {json_path}')
    print('=' * 60)

    conn = sqlite3.connect(db_path)

    print('\n[1/3] 导入数据...')
    imported = import_data(conn, json_path)
    print(f'  新增: {imported} 条')

    print('\n[2/3] 重建 FTS5 索引...')
    rebuild_fts(conn)

    print('\n[3/3] 验证...')
    verify(conn)

    conn.close()
    print('\n完成!')


if __name__ == '__main__':
    main()
