"""
ChromaDB 向量库初始化
将 5 个已处理的数据文件向量化并导入 ChromaDB
数据源: 4 个 chunk 文件 + 1 个 FAQ 文件
Embedding: BAAI/bge-base-zh-v1.5 ONNX int8 (dense, 768维)
"""
import json
import os
import time
import chromadb

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')
CHROMA_DIR = os.path.join(os.path.dirname(__file__), 'chroma_db')

# chunk 文件列表
CHUNK_FILES = [
    'contract_chunks.json',
    'project_intro_chunks.json',
    'fenhong_jishu_chunks.json',
    'fenhong_fangshi_chunks.json',
]

# FAQ 文件
FAQ_FILE = 'hzhz_parsed.json'


def load_chunks():
    """加载 4 个 chunk 文件，返回扁平列表"""
    all_chunks = []
    for fname in CHUNK_FILES:
        path = os.path.join(OUTPUT_DIR, fname)
        if not os.path.exists(path):
            print(f"  跳过: {fname} (不存在)")
            continue
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        source = fname.replace('_chunks.json', '')
        for i, chunk in enumerate(data):
            chunk['_source'] = source
            chunk['_chunk_idx'] = i
            all_chunks.append(chunk)
        print(f"  {fname}: {len(data)} chunks")
    return all_chunks


def load_faq():
    """加载 FAQ 文件，每个 FAQ 条目合并为一个 chunk"""
    path = os.path.join(OUTPUT_DIR, FAQ_FILE)
    if not os.path.exists(path):
        print(f"  跳过: {FAQ_FILE} (不存在)")
        return []
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    chunks = []
    for faq in data.get('faq', []):
        # 合并问题 + 所有答案要点为一个文本
        answer_texts = [p['content'] for p in faq.get('answer_points', [])]
        content = f"问题：{faq['question']}\n回答：\n" + '\n'.join(answer_texts)

        chunks.append({
            'content': content,
            'metadata': {
                'type': 'faq',
                'faq_id': faq['id'],
                'page': faq.get('page', 0),
                'question': faq['question'],
                'keywords': faq.get('keywords', ''),
            },
            '_source': 'faq',
            '_chunk_idx': faq['id'],
        })
    print(f"  {FAQ_FILE}: {len(chunks)} FAQ 条目")
    return chunks


def main():
    print("=" * 55)
    print("  ChromaDB 向量库初始化")
    print("=" * 55)

    # 1. 加载数据
    print("\n加载数据:")
    chunks = load_chunks()
    faq_chunks = load_faq()
    all_items = chunks + faq_chunks
    total = len(all_items)
    print(f"\n总计: {total} 条待向量化")

    # 2. bge-base-zh-v1.5 ONNX int8 编码 (dense, 768维)
    print(f"\n加载 bge-base-zh-v1.5 ONNX int8 模型...")
    from optimum.onnxruntime import ORTModelForFeatureExtraction
    from transformers import AutoTokenizer
    import numpy as np
    import gc
    gc.collect()
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'bge-base-zh-v1.5-onnx-int8')
    t0 = time.time()
    model = ORTModelForFeatureExtraction.from_pretrained(model_path, file_name="model_quantized.onnx")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    print(f"模型加载: {time.time()-t0:.1f}s")

    texts = [item['content'] for item in all_items]
    print(f"编码 {total} 条文本...")
    t0 = time.time()
    # 批量编码
    batch_size = 32
    embeddings = []
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_texts = texts[start:end]
        inputs = tokenizer(batch_texts, padding=True, truncation=True, return_tensors="np")
        outputs = model(**inputs)
        # mean pooling
        batch_emb = np.mean(outputs.last_hidden_state, axis=1)
        embeddings.extend([e.tolist() for e in batch_emb])
        print(f"  编码 {start+1}-{end}/{total}")
    print(f"编码耗时: {time.time()-t0:.1f}s")
    print(f"向量维度: {len(embeddings[0])}")

    # 3. 导入 ChromaDB
    print(f"\n导入 ChromaDB: {CHROMA_DIR}")
    os.makedirs(CHROMA_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # 创建 collection（如果已存在则删除重建）
    try:
        client.delete_collection('rag_bgem3')
    except Exception:
        pass
    collection = client.create_collection(
        name='rag_bgem3',
        metadata={'hnsw:space': 'cosine'},
    )

    # 批量写入（ChromaDB 单批上限 ~5000）
    batch_size = 100
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        ids = []
        docs = []
        embs = []
        metas = []

        for i in range(start, end):
            item = all_items[i]
            # 构建 ID: source_chunkidx
            uid = f"{item['_source']}_{item['_chunk_idx']}"
            ids.append(uid)
            docs.append(item['content'][:2000])  # ChromaDB 文档截断
            emb = embeddings[i]
            embs.append(emb.tolist() if hasattr(emb, 'tolist') else emb)

            meta = {
                'source': item['_source'],
                'type': item.get('metadata', {}).get('type', 'unknown'),
                'length': len(item['content']),
            }
            # FAQ 额外字段
            if item['_source'] == 'faq':
                meta['faq_id'] = item.get('metadata', {}).get('faq_id', '')
                meta['question'] = item.get('metadata', {}).get('question', '')[:100]
                meta['keywords'] = item.get('metadata', {}).get('keywords', '')[:100]
            metas.append(meta)

        collection.add(
            ids=ids,
            documents=docs,
            embeddings=embs,
            metadatas=metas,
        )
        print(f"  写入 {start+1}-{end}/{total}")

    # 4. 验证
    print(f"\n验证:")
    print(f"  Collection: {collection.name}")
    print(f"  总条目: {collection.count()}")

    # 测试查询
    test_query = "退伙时分红怎么处理"
    test_inputs = tokenizer([test_query], padding=True, truncation=True, return_tensors="np")
    test_outputs = model(**test_inputs)
    test_emb = np.mean(test_outputs.last_hidden_state, axis=1)[0].tolist()
    results = collection.query(
        query_embeddings=[test_emb],
        n_results=3,
        include=['documents', 'distances', 'metadatas'],
    )
    print(f"\n  测试查询: '{test_query}'")
    for i, (doc, dist, meta) in enumerate(zip(
        results['documents'][0], results['distances'][0], results['metadatas'][0]
    )):
        print(f"  [{i+1}] dist={dist:.4f} source={meta['source']} type={meta['type']}")
        print(f"      {doc[:80]}...")

    print(f"\n{'=' * 55}")
    print(f"  完成! ChromaDB 存储在: {CHROMA_DIR}")
    print(f"{'=' * 55}")


if __name__ == '__main__':
    main()
