from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass
class QueueStats:
    dropped: int = 0
    put: int = 0
    got: int = 0


class LatestQueue(Generic[T]):
    def __init__(self, maxsize: int = 4) -> None:
        self._queue: queue.Queue[T] = queue.Queue(maxsize=max(1, maxsize))
        self._stats = QueueStats()
        self._lock = threading.Lock()

    def put_latest(self, item: T) -> None:
        while True:
            try:
                self._queue.put_nowait(item)
                with self._lock:
                    self._stats.put += 1
                return
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    with self._lock:
                        self._stats.dropped += 1
                except queue.Empty:
                    return

    def put_blocking(self, item: T) -> None:
        self._queue.put(item)
        with self._lock:
            self._stats.put += 1

    def get(self, timeout: float | None = None) -> T:
        item = self._queue.get(timeout=timeout)
        with self._lock:
            self._stats.got += 1
        return item

    def get_nowait(self) -> T:
        item = self._queue.get_nowait()
        with self._lock:
            self._stats.got += 1
        return item

    def drain_latest(self) -> T | None:
        latest: T | None = None
        while True:
            try:
                latest = self.get_nowait()
            except queue.Empty:
                return latest

    def empty(self) -> bool:
        return self._queue.empty()

    def qsize(self) -> int:
        return self._queue.qsize()

    def stats(self) -> QueueStats:
        with self._lock:
            return QueueStats(self._stats.dropped, self._stats.put, self._stats.got)

