"""
下载 bge-base-zh-v1.5 + ONNX int8 量化
模型大小: ~400MB → ONNX int8 ~100MB
"""
import os
import time

MODEL_NAME = "BAAI/bge-base-zh-v1.5"
# ModelScope 下载到 models/BAAI/ 目录
SAVE_DIR = os.path.join(os.path.dirname(__file__), 'models', 'BAAI', 'bge-base-zh-v1.5')
ONNX_DIR = os.path.join(os.path.dirname(__file__), 'models', 'bge-base-zh-v1.5-onnx-int8')


def step1_download():
    """下载模型"""
    print("[1/3] 下载 bge-base-zh-v1.5...")
    if os.path.exists(SAVE_DIR) and os.listdir(SAVE_DIR):
        print(f"  已存在: {SAVE_DIR}")
        return True

    from huggingface_hub import snapshot_download
    t0 = time.time()
    try:
        snapshot_download(
            repo_id=MODEL_NAME,
            local_dir=SAVE_DIR,
            # 从 modelscope 镜像下载 (国内加速)
            local_dir_use_symlinks=False,
        )
        print(f"  下载完成: {time.time()-t0:.1f}s")
        return True
    except Exception as e:
        print(f"  下载失败: {e}")
        # 尝试 modelscope
        try:
            print("  尝试 ModelScope...")
            from modelscope import snapshot_download as ms_download
            ms_download(MODEL_NAME.replace('/', '/'), cache_dir=os.path.dirname(SAVE_DIR))
            print(f"  ModelScope 下载完成")
            return True
        except Exception as e2:
            print(f"  ModelScope 也失败: {e2}")
            return False


def step2_onnx_quantize():
    """ONNX int8 量化"""
    print("[2/3] ONNX int8 量化...")
    if os.path.exists(ONNX_DIR) and os.listdir(ONNX_DIR):
        print(f"  已存在: {ONNX_DIR}")
        return True

    t0 = time.time()
    try:
        from optimum.onnxruntime import ORTModelForFeatureExtraction, ORTQuantizer
        from optimum.onnxruntime.configuration import AutoQuantizationConfig
        from transformers import AutoTokenizer

        # 导出 ONNX
        print("  导出 ONNX...")
        model = ORTModelForFeatureExtraction.from_pretrained(SAVE_DIR, export=True)
        model.save_pretrained(ONNX_DIR)
        tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)
        tokenizer.save_pretrained(ONNX_DIR)

        # int8 量化
        print("  int8 量化...")
        quantizer = ORTQuantizer.from_pretrained(ONNX_DIR)
        qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=True)
        quantizer.quantize(save_dir=ONNX_DIR, quantization_config=qconfig)
        tokenizer.save_pretrained(ONNX_DIR)

        print(f"  完成: {time.time()-t0:.1f}s")
        return True
    except Exception as e:
        print(f"  量化失败: {e}")
        return False


def step3_check_sizes():
    """检查大小"""
    print("[3/3] 大小对比:")
    for name, path in [('原始', SAVE_DIR), ('ONNX int8', ONNX_DIR)]:
        if os.path.exists(path):
            size = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(path) for f in fn)
            print(f"  {name}: {size/1024**2:.1f}MB")


def step4_test():
    """测试量化模型"""
    print("\n[测试] 加载 ONNX int8 模型...")
    try:
        from optimum.onnxruntime import ORTModelForFeatureExtraction
        from transformers import AutoTokenizer
        import numpy as np

        # 加载 ONNX 模型和 tokenizer
        model = ORTModelForFeatureExtraction.from_pretrained(ONNX_DIR, file_name="model_quantized.onnx")
        tokenizer = AutoTokenizer.from_pretrained(ONNX_DIR)

        # 测试编码
        t0 = time.time()
        texts = ["测试向量化"]
        inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="np")
        outputs = model(**inputs)
        # mean pooling
        emb = np.mean(outputs.last_hidden_state, axis=1)
        print(f"  向量维度: {emb.shape[1]}")
        print(f"  编码耗时: {time.time()-t0:.2f}s")
        print("  测试通过!")
        return True
    except Exception as e:
        print(f"  测试失败: {e}")
        return False


if __name__ == '__main__':
    print("=== bge-base-zh-v1.5 ONNX int8 量化 ===\n")
    ok1 = step1_download()
    if ok1:
        step2_onnx_quantize()
    step3_check_sizes()
    step4_test()
