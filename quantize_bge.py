"""
BGE-M3 ONNX 导出 + int8 动态量化
目标: 4.27GB → ~1GB, 推理速度提升, 内存占用降低
"""
import os
import shutil
import time

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models', 'bge-m3')
ONNX_DIR = os.path.join(os.path.dirname(__file__), 'models', 'bge-m3-onnx')
ONNX_QUANT_DIR = os.path.join(os.path.dirname(__file__), 'models', 'bge-m3-onnx-int8')


def step1_export_onnx():
    """导出 ONNX 格式"""
    print("[1/3] 导出 ONNX 格式...")
    if os.path.exists(ONNX_DIR):
        print(f"  已存在: {ONNX_DIR}, 跳过")
        return True

    from optimum.onnxruntime import ORTModelForFeatureExtraction

    t0 = time.time()
    try:
        model = ORTModelForFeatureExtraction.from_pretrained(
            MODEL_DIR,
            export=True,
        )
        model.save_pretrained(ONNX_DIR)
        # 复制 tokenizer 文件
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        tokenizer.save_pretrained(ONNX_DIR)
        print(f"  导出完成: {time.time()-t0:.1f}s")
        return True
    except Exception as e:
        print(f"  导出失败: {e}")
        return False


def step2_quantize_int8():
    """int8 动态量化"""
    print("[2/3] int8 动态量化...")
    if os.path.exists(ONNX_QUANT_DIR):
        print(f"  已存在: {ONNX_QUANT_DIR}, 跳过")
        return True

    from optimum.onnxruntime import ORTQuantizer
    from optimum.onnxruntime.configuration import AutoQuantizationConfig

    t0 = time.time()
    try:
        quantizer = ORTQuantizer.from_pretrained(ONNX_DIR)
        qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=True)
        quantizer.quantize(
            save_dir=ONNX_QUANT_DIR,
            quantization_config=qconfig,
        )
        # 复制 tokenizer
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(ONNX_DIR)
        tokenizer.save_pretrained(ONNX_QUANT_DIR)
        print(f"  量化完成: {time.time()-t0:.1f}s")
        return True
    except Exception as e:
        print(f"  量化失败: {e}")
        return False


def step3_check_sizes():
    """检查文件大小"""
    print("[3/3] 文件大小对比:")
    for name, path in [('原始 BGE-M3', MODEL_DIR), ('ONNX fp16', ONNX_DIR), ('ONNX int8', ONNX_QUANT_DIR)]:
        if os.path.exists(path):
            size = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(path) for f in fn)
            print(f"  {name}: {size/1024**3:.2f}GB")
        else:
            print(f"  {name}: 不存在")


if __name__ == '__main__':
    print("=== BGE-M3 ONNX int8 量化 ===\n")
    ok1 = step1_export_onnx()
    if ok1:
        ok2 = step2_quantize_int8()
    step3_check_sizes()
