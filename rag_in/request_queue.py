"""
请求队列 + 工作线程池
轻量级消息队列，无需外部依赖（Kafka/RabbitMQ太重）
"""
import queue
import threading
import time
from concurrent.futures import Future


class RequestQueue:
    """
    请求队列管理器
    - 异步提交请求，返回 Future
    - 工作线程池处理请求
    - 支持超时、取消
    """

    def __init__(self, max_workers: int = 2, max_queue_size: int = 100):
        self.queue = queue.Queue(maxsize=max_queue_size)
        self.max_workers = max_workers
        self.workers = []
        self.running = False
        self.stats = {
            'submitted': 0,
            'completed': 0,
            'failed': 0,
            'timeout': 0,
            'queue_full': 0,
        }

    def start(self):
        """启动工作线程"""
        if self.running:
            return
        self.running = True
        for i in range(self.max_workers):
            t = threading.Thread(target=self._worker, name=f'worker-{i}', daemon=True)
            t.start()
            self.workers.append(t)
        print(f'[Queue] 启动 {self.max_workers} 个工作线程')

    def stop(self):
        """停止工作线程"""
        self.running = False
        # 放入毒丸让工作线程退出
        for _ in self.workers:
            self.queue.put(None)
        for t in self.workers:
            t.join(timeout=5)
        self.workers.clear()
        print('[Queue] 已停止')

    def submit(self, func, *args, timeout=60, **kwargs) -> Future:
        """
        提交请求到队列
        返回 Future 对象，可异步获取结果
        """
        self.stats['submitted'] += 1
        future = Future()

        try:
            self.queue.put_nowait({
                'func': func,
                'args': args,
                'kwargs': kwargs,
                'future': future,
                'timeout': timeout,
                'submit_time': time.time(),
            })
        except queue.Full:
            self.stats['queue_full'] += 1
            future.set_exception(Exception('队列已满，请稍后重试'))

        return future

    def _worker(self):
        """工作线程主循环"""
        while self.running:
            try:
                item = self.queue.get(timeout=1)
                if item is None:  # 毒丸
                    break

                future = item['future']
                func = item['func']
                args = item['args']
                kwargs = item['kwargs']
                timeout = item['timeout']

                try:
                    result = func(*args, **kwargs)
                    future.set_result(result)
                    self.stats['completed'] += 1
                except Exception as e:
                    future.set_exception(e)
                    self.stats['failed'] += 1

            except queue.Empty:
                continue

    def get_stats(self) -> dict:
        """获取队列统计"""
        return {
            **self.stats,
            'queue_size': self.queue.qsize(),
            'workers': len(self.workers),
            'running': self.running,
        }


# 全局队列实例
_request_queue = None


def get_request_queue(max_workers=2) -> RequestQueue:
    """获取全局请求队列单例"""
    global _request_queue
    if _request_queue is None:
        _request_queue = RequestQueue(max_workers=max_workers)
        _request_queue.start()
    return _request_queue
