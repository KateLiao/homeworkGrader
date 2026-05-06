"""
简易任务事件总线，用于同进程内的 SSE 推送。
"""
from __future__ import annotations

from queue import Queue
from threading import Lock


_lock = Lock()
_subscribers: dict[str, list[Queue]] = {}


def subscribe(task_id: str) -> Queue:
    q: Queue = Queue()
    with _lock:
        _subscribers.setdefault(task_id, []).append(q)
    return q


def unsubscribe(task_id: str, q: Queue) -> None:
    with _lock:
        queues = _subscribers.get(task_id, [])
        if q in queues:
            queues.remove(q)
        if not queues and task_id in _subscribers:
            _subscribers.pop(task_id, None)


def publish(task_id: str, event: str, data: dict) -> None:
    with _lock:
        queues = list(_subscribers.get(task_id, []))
    message = {"event": event, "data": data}
    for q in queues:
        q.put(message)
