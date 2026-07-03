"""
将 chunk 文档导入 SQLite + FTS5 索引
补充 BM25 检索的文档覆盖（合同、项目简介、分红基数、分红方式）
"""
import json
import os
import sqlite3
import jieba

DB_PATH = os.path.join(os.path.dirname(__file__), 'output', 'faq.db')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')

# chunk 文件 → 来源标签
CHUNK_FILES = {
    'contract_chunks.json': '入伙合同',
    'project_intro_chunks.json': '项目简介',
    'fenhong_jishu_chunks.json': '分红基数',
    'fenhong_fangshi_chunks.json': '分红方式',
}


def tokenize_text(text):
    return ' '.join(jieba.cut(text))


def create_chunk_tables(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id    TEXT PRIMARY KEY,
            source      TEXT NOT NULL,
            content     TEXT NOT NULL,
            chunk_order INTEGER DEFAULT 0
        );

        DROP TABLE IF EXISTS chunks_fts;
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            chunk_id,
            source,
            content,
            tokenize='unicode61'
        );
    """)


def import_chunks(conn):
    conn.execute("DELETE FROM chunks")
    conn.execute("DELETE FROM chunks_fts")

    total = 0
    for filename, source in CHUNK_FILES.items():
        path = os.path.join(OUTPUT_DIR, filename)
        if not os.path.exists(path):
            print(f"  跳过: {filename} (文件不存在)")
            continue

        with open(path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)

        for i, chunk in enumerate(chunks):
            content = chunk.get('content', '').strip()
            if not content:
                continue

            chunk_id = f"{source}_{i+1:03d}"
            order = chunk.get('metadata', {}).get('order', i + 1)

            conn.execute(
                "INSERT INTO chunks (chunk_id, source, content, chunk_order) VALUES (?, ?, ?, ?)",
                (chunk_id, source, content, order)
            )

            tok_content = tokenize_text(content)
            conn.execute(
                "INSERT INTO chunks_fts (chunk_id, source, content) VALUES (?, ?, ?)",
                (chunk_id, source, tok_content)
            )
            total += 1

        print(f"  {source}: {len(chunks)} chunks")

    conn.commit()
    return total


def main():
    db_path = os.path.abspath(DB_PATH)
    print(f"数据库: {db_path}\n")

    conn = sqlite3.connect(db_path)

    print("[1/2] 创建 chunk 表结构...")
    create_chunk_tables(conn)

    print("[2/2] 导入 chunk 数据...")
    total = import_chunks(conn)

    # 验证
    chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    fts_count = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
    print(f"\n  chunks: {chunk_count} 条")
    print(f"  chunks_fts: {fts_count} 条")

    # 测试
    test_query = tokenize_text("项目简介")
    rows = conn.execute(
        "SELECT chunk_id, source, bm25(chunks_fts) as score FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score LIMIT 3",
        (test_query,)
    ).fetchall()
    print(f"\n  FTS5 测试 \"项目简介\":")
    for r in rows:
        print(f"    {r[0]} ({r[1]}) score={r[2]:.3f}")

    conn.close()
    print(f"\n完成: {db_path}")


if __name__ == '__main__':
    main()
