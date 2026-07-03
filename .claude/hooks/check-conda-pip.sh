#!/bin/bash
# PreToolUse hook: 拦截 pip install，强制校验 conda 环境
# 如果 pip install 不在 conda 环境中执行，直接拒绝

TOOL_INPUT="$1"

# 只检查包含 pip install 的命令
if echo "$TOOL_INPUT" | grep -qE "pip\s+install|pip3\s+install"; then
    # 检查当前 python 是否在 conda 环境中
    PYTHON_PATH=$(python -c "import sys; print(sys.executable)" 2>/dev/null)
    if ! echo "$PYTHON_PATH" | grep -qE "Anaconda|conda|envs"; then
        echo "BLOCKED: pip install 检测到非 conda 环境！"
        echo "当前 Python: $PYTHON_PATH"
        echo "请使用: conda run -n <env_name> pip install ..."
        echo "或: D:/path/ai_tool/Anaconda/envs/<env_name>/python.exe -m pip install ..."
        exit 1
    fi
    echo "OK: conda 环境校验通过 ($PYTHON_PATH)"
fi
exit 0
