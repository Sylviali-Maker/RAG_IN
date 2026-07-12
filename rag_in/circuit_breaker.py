"""
熔断器 + 重试 + 降级
- 熔断器: 连续失败N次后自动熔断，一段时间后尝试恢复
- 重试: 失败后自动重试（指数退避）
- 降级: 主路径失败时自动切换到备用路径
"""
import time
import threading
from functools import wraps


class CircuitBreaker:
    """
    熔断器
    状态: CLOSED（正常）→ OPEN（熔断）→ HALF_OPEN（试探）
    """

    def __init__(self, name: str, failure_threshold: int = 5,
                 recovery_timeout: int = 30, half_open_max: int = 1):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max = half_open_max

        self.state = 'CLOSED'
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = 0
        self.half_open_count = 0
        self._lock = threading.Lock()

    def can_execute(self) -> bool:
        """检查是否可以执行"""
        with self._lock:
            if self.state == 'CLOSED':
                return True
            elif self.state == 'OPEN':
                # 检查是否可以进入半开状态
                if time.time() - self.last_failure_time >= self.recovery_timeout:
                    self.state = 'HALF_OPEN'
                    self.half_open_count = 0
                    print(f'[CircuitBreaker] {self.name} OPEN → HALF_OPEN')
                    return True
                return False
            elif self.state == 'HALF_OPEN':
                return self.half_open_count < self.half_open_max
        return False

    def record_success(self):
        """记录成功"""
        with self._lock:
            if self.state == 'HALF_OPEN':
                self.success_count += 1
                if self.success_count >= self.half_open_max:
                    self.state = 'CLOSED'
                    self.failure_count = 0
                    self.success_count = 0
                    print(f'[CircuitBreaker] {self.name} HALF_OPEN → CLOSED')
            else:
                self.failure_count = 0

    def record_failure(self):
        """记录失败"""
        with self._lock:
            self.failure_count += 1
            self.last_failure_time = time.time()

            if self.state == 'HALF_OPEN':
                self.state = 'OPEN'
                print(f'[CircuitBreaker] {self.name} HALF_OPEN → OPEN')
            elif self.failure_count >= self.failure_threshold:
                self.state = 'OPEN'
                print(f'[CircuitBreaker] {self.name} CLOSED → OPEN (失败{self.failure_count}次)')

    def get_state(self) -> dict:
        """获取状态"""
        return {
            'name': self.name,
            'state': self.state,
            'failure_count': self.failure_count,
            'last_failure_time': self.last_failure_time,
        }


def retry_with_backoff(max_retries: int = 3, base_delay: float = 1.0,
                       max_delay: float = 10.0, exceptions: tuple = (Exception,)):
    """
    重试装饰器（指数退避）
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        delay = min(base_delay * (2 ** attempt), max_delay)
                        print(f'[Retry] {func.__name__} 第{attempt+1}次失败，{delay:.1f}s后重试: {e}')
                        time.sleep(delay)
            raise last_exception
        return wrapper
    return decorator


class FallbackChain:
    """
    降级链
    主路径失败时自动切换到备用路径
    """

    def __init__(self, name: str):
        self.name = name
        self.paths = []

    def add_path(self, func, label: str = ''):
        """添加降级路径"""
        self.paths.append({
            'func': func,
            'label': label or func.__name__,
        })
        return self

    def execute(self, *args, **kwargs):
        """
        执行降级链
        依次尝试每个路径，直到成功
        """
        errors = []
        for i, path in enumerate(self.paths):
            try:
                result = path['func'](*args, **kwargs)
                if i > 0:
                    print(f'[Fallback] {self.name} 使用降级路径: {path["label"]}')
                return result
            except Exception as e:
                errors.append(f'{path["label"]}: {e}')
                print(f'[Fallback] {self.name} 路径{i+1}({path["label"]})失败: {e}')

        raise Exception(f'{self.name} 所有路径都失败: {errors}')


# 全局熔断器实例
_circuit_breakers = {}


def get_circuit_breaker(name: str, **kwargs) -> CircuitBreaker:
    """获取或创建熔断器"""
    if name not in _circuit_breakers:
        _circuit_breakers[name] = CircuitBreaker(name, **kwargs)
    return _circuit_breakers[name]


def get_all_circuit_breakers() -> dict:
    """获取所有熔断器状态"""
    return {name: cb.get_state() for name, cb in _circuit_breakers.items()}
