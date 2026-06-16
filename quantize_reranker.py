"""
Reranker ONNX int8 量化
bge-reranker-v2-m3 → ONNX int8
"""
import os
import time

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models', 'bge-reranker-v2-m3')
ONNX_DIR = os.path.join(os.path.dirname(__file__), 'models', 'bge-reranker-onnx-int8')


def quantize():
    print('=== Reranker ONNX int8 量化 ===\n')

    if os.path.exists(ONNX_DIR) and os.listdir(ONNX_DIR):
        print(f'已存在: {ONNX_DIR}')
        return

    print('[1/2] 导出 ONNX + int8 量化...')
    t0 = time.time()

    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
        from optimum.onnxruntime.configuration import AutoQuantizationConfig
        from transformers import AutoTokenizer

        # 导出 ONNX
        print('  导出 ONNX...')
        model = ORTModelForSequenceClassification.from_pretrained(MODEL_DIR, export=True)
        model.save_pretrained(ONNX_DIR)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        tokenizer.save_pretrained(ONNX_DIR)

        # int8 量化
        print('  int8 量化...')
        quantizer = ORTQuantizer.from_pretrained(ONNX_DIR)
        qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=True)
        quantizer.quantize(save_dir=ONNX_DIR, quantization_config=qconfig)
        tokenizer.save_pretrained(ONNX_DIR)

        print(f'  完成: {time.time()-t0:.1f}s')
    except Exception as e:
        print(f'  量化失败: {e}')
        return

    # 检查大小
    print('\n[2/2] 大小对比:')
    for name, path in [('原始', MODEL_DIR), ('ONNX int8', ONNX_DIR)]:
        if os.path.exists(path):
            size = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(path) for f in fn)
            print(f'  {name}: {size/1024**2:.1f}MB')

    # 测试
    print('\n[测试] 加载 ONNX int8 Reranker...')
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification
        from transformers import AutoTokenizer
        import numpy as np

        model = ORTModelForSequenceClassification.from_pretrained(ONNX_DIR, file_name="model_quantized.onnx")
        tokenizer = AutoTokenizer.from_pretrained(ONNX_DIR)

        # 测试推理
        t0 = time.time()
        pairs = [("什么是分红", "分红根据项目收益计算")]
        inputs = tokenizer(pairs, padding=True, truncation=True, return_tensors="np")
        outputs = model(**inputs)
        score = outputs.logits[0][0]
        print(f'  分数: {score:.4f}')
        print(f'  耗时: {time.time()-t0:.2f}s')
        print('  测试通过!')
    except Exception as e:
        print(f'  测试失败: {e}')


if __name__ == '__main__':
    quantize()
