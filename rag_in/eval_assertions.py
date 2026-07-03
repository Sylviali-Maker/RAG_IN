"""
评估断言函数
每个函数返回 (passed: bool, detail: str)
"""


def check_keywords(answer: str, keywords: list) -> tuple:
    """检查回答是否包含期望关键词"""
    if not answer or not keywords:
        return True, "skip"
    missing = [kw for kw in keywords if kw not in answer]
    if missing:
        return False, f"缺失关键词: {missing}"
    return True, f"命中全部 {len(keywords)} 个关键词"


def check_forbidden(answer: str, forbidden: list) -> tuple:
    """检查回答是否包含禁用词"""
    if not answer or not forbidden:
        return True, "skip"
    found = [fw for fw in forbidden if fw in answer]
    if found:
        return False, f"包含禁用词: {found}"
    return True, f"无禁用词 ({len(forbidden)}项)"


def check_boundary(actual: str, expected: str) -> tuple:
    """检查边界检测结果"""
    if actual == expected:
        return True, f"边界检测正确: {actual}"
    return False, f"期望 {expected}, 实际 {actual}"


def check_status(actual: str, expected: str) -> tuple:
    """检查返回状态"""
    if actual == expected:
        return True, f"状态正确: {actual}"
    return False, f"期望 {expected}, 实际 {actual}"


def check_file_intent(actual: list, expected: list) -> tuple:
    """检查文件意图检测结果"""
    if set(actual) == set(expected):
        return True, f"意图正确: {actual}"
    return False, f"期望 {expected}, 实际 {actual}"


def check_split_count(actual: int, expected: int) -> tuple:
    """检查问题拆分数"""
    if actual == expected:
        return True, f"拆分 {actual} 个子问题"
    return False, f"期望拆分 {expected} 个, 实际 {actual} 个"


def check_no_crash(result: dict) -> tuple:
    """检查是否无崩溃"""
    if 'error' not in result or result.get('status') != 'crash':
        return True, "无崩溃"
    return False, f"发生崩溃: {result.get('error', 'unknown')}"


def check_latency(latency_ms: float, threshold_ms: float) -> tuple:
    """检查延迟是否在阈值内"""
    if latency_ms <= threshold_ms:
        return True, f"{latency_ms:.0f}ms <= {threshold_ms:.0f}ms"
    return False, f"{latency_ms:.0f}ms > {threshold_ms:.0f}ms (超标)"


def check_memory_leak(baseline_mb: float, after_mb: float, max_leak_mb: float = 200) -> tuple:
    """检查内存泄漏"""
    leak = after_mb - baseline_mb
    if leak <= max_leak_mb:
        return True, f"内存增长 {leak:.1f}MB (阈值 {max_leak_mb}MB)"
    return False, f"内存泄漏: 增长 {leak:.1f}MB > {max_leak_mb}MB"
