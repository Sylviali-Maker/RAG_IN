"""
缓存管理器
- 查询结果缓存（TTL 5分钟）
- 会话超时管理（5分钟无活动自动清理）
"""
import time
import threading
from functools import lru_cache


class QueryCache:
    """
    查询结果缓存
    - 相同查询直接返回缓存结果
    - TTL 5分钟自动过期
    """

    def __init__(self, ttl=300):
        self.cache = {}
        self.ttl = ttl
        self._lock = threading.Lock()
        self.stats = {'hits': 0, 'misses': 0}

    def get(self, query: str):
        """获取缓存结果"""
        with self._lock:
            if query in self.cache:
                entry = self.cache[query]
                if time.time() - entry['time'] < self.ttl:
                    self.stats['hits'] += 1
                    return entry['result']
                else:
                    del self.cache[query]
            self.stats['misses'] += 1
            return None

    def set(self, query: str, result: dict):
        """设置缓存"""
        with self._lock:
            self.cache[query] = {
                'result': result,
                'time': time.time()
            }

    def cleanup(self):
        """清理过期缓存"""
        with self._lock:
            now = time.time()
            expired = [q for q, e in self.cache.items() if now - e['time'] >= self.ttl]
            for q in expired:
                del self.cache[q]
            return len(expired)

    def get_stats(self) -> dict:
        """获取统计"""
        total = self.stats['hits'] + self.stats['misses']
        hit_rate = self.stats['hits'] / total if total > 0 else 0
        return {
            **self.stats,
            'size': len(self.cache),
            'hit_rate': round(hit_rate, 3)
        }


class SessionManager:
    """
    会话超时管理
    - 5分钟无活动自动清理
    """

    def __init__(self, timeout=300):
        self.sessions = {}
        self.timeout = timeout
        self._lock = threading.Lock()

    def get(self, session_id: str):
        """获取会话"""
        with self._lock:
            if session_id in self.sessions:
                session = self.sessions[session_id]
                if time.time() - session['last_active'] < self.timeout:
                    session['last_active'] = time.time()
                    return session['data']
                else:
                    del self.sessions[session_id]
            return None

    def set(self, session_id: str, data):
        """设置会话"""
        with self._lock:
            self.sessions[session_id] = {
                'data': data,
                'last_active': time.time()
            }

    def cleanup(self) -> int:
        """清理超时会话"""
        with self._lock:
            now = time.time()
            expired = [s for s, v in self.sessions.items() if now - v['last_active'] >= self.timeout]
            for s in expired:
                del self.sessions[s]
            return len(expired)

    def get_stats(self) -> dict:
        """获取统计"""
        return {
            'active_sessions': len(self.sessions),
            'timeout_seconds': self.timeout
        }


# 全局实例
_query_cache = QueryCache(ttl=300)
_session_manager = SessionManager(timeout=300)


def get_query_cache() -> QueryCache:
    return _query_cache


def get_session_manager() -> SessionManager:
    return _session_manager
