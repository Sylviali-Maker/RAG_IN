"""
下载目标检查 Hook
1. 禁止下载 >100M 文件到 C 盘
2. 项目下载文件应放在项目目录下，否则提示用户决定
"""
import sys
import os
import json
import re

PROJECT_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
# D:\path\program\RAG_IN
PROJECT_MODELS = os.path.join(PROJECT_DIR, 'rag_in', 'models')

# 匹配下载命令的模式
DOWNLOAD_PATTERNS = [
    r'hf_hub_download',
    r'snapshot_download',
    r'from_pretrained',
    r'curl\s+.*-o',
    r'wget\s+',
    r'pip\s+download',
    r'git\s+clone',
    r'git\s+lfs\s+pull',
    r'modelscope',
    r'huggingface',
    r'\.gguf',
    r'\.safetensors',
    r'\.bin',
    r'pytorch_model',
    r'model\.safetensors',
]

# C 盘敏感路径
C_DRIVE_SENSITIVE = [
    r'C:\\Users\\.*\\.cache\\huggingface',
    r'C:\\Users\\.*\\.cache\\modelscope',
    r'C:\\Users\\.*\\.cache\\pip',
    r'C:\\Users\\.*\\Downloads',
]

# 已知大模型文件扩展名
LARGE_FILE_EXTS = ['.gguf', '.safetensors', '.bin', '.onnx', '.pt', '.pth']


def is_download_command(cmd_str):
    """检查是否是下载相关命令"""
    cmd_lower = cmd_str.lower()
    for pattern in DOWNLOAD_PATTERNS:
        if re.search(pattern, cmd_lower):
            return True
    return False


def is_large_file_download(cmd_str):
    """检查是否涉及大文件下载"""
    for ext in LARGE_FILE_EXTS:
        if ext in cmd_str.lower():
            return True
    # 检查模型名称模式
    model_patterns = ['bge-', 'qwen', 'llama', 'bert', 'gpt', 'model']
    for p in model_patterns:
        if p in cmd_str.lower():
            return True
    return False


def targets_c_drive(cmd_str):
    """检查是否目标是 C 盘"""
    if 'C:\\' in cmd_str or 'C:/' in cmd_str or 'C:/Users' in cmd_str:
        return True
    # 检查环境变量展开后是否是 C 盘
    for pattern in C_DRIVE_SENSITIVE:
        if re.search(pattern, cmd_str):
            return True
    return False


def has_project_path(cmd_str):
    """检查是否已经指定了项目目录路径"""
    project_norm = PROJECT_DIR.lower().replace('\\', '/')
    cmd_norm = cmd_str.lower().replace('\\', '/')
    return project_norm in cmd_norm or 'models/' in cmd_norm or 'rag_in/' in cmd_norm


def main():
    if len(sys.argv) < 2:
        sys.exit(0)

    # TOOL_INPUT 是 JSON 字符串
    try:
        tool_input = json.loads(sys.argv[1])
    except (json.JSONDecodeError, IndexError):
        sys.exit(0)

    cmd_str = json.dumps(tool_input, ensure_ascii=False)

    # 只检查 Bash 命令
    command = tool_input.get('command', '')
    if not command:
        sys.exit(0)

    # 检查是否是下载命令
    if not is_download_command(command):
        sys.exit(0)

    # 检查是否涉及大文件
    if not is_large_file_download(command):
        sys.exit(0)

    # 检查是否目标是 C 盘
    if targets_c_drive(command):
        result = {
            "decision": "block",
            "reason": (
                f"禁止下载大模型文件到 C 盘。请将下载目标改为项目目录：\n"
                f"  {PROJECT_MODELS}\n"
                f"示例：local_dir=r'{PROJECT_MODELS}'"
            )
        }
        print(json.dumps(result, ensure_ascii=False))
        sys.exit(0)

    # 检查是否指定了项目目录
    if not has_project_path(command):
        result = {
            "decision": "ask",
            "reason": (
                f"检测到可能的模型/大文件下载，但未指定项目目录。\n"
                f"建议下载到：{PROJECT_MODELS}\n"
                f"如果确认下载到当前指定位置，请回复同意。"
            )
        }
        print(json.dumps(result, ensure_ascii=False))
        sys.exit(0)

    sys.exit(0)


if __name__ == '__main__':
    main()
