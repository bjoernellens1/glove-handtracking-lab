from __future__ import annotations

from collections import defaultdict, deque
from contextlib import contextmanager
from time import perf_counter


class StageProfiler:
    def __init__(self, history: int = 120) -> None:
        self._samples: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=history))
        self._latest: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        start = perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (perf_counter() - start) * 1000.0
            self._latest[name] = elapsed_ms
            self._samples[name].append(elapsed_ms)

    def add(self, name: str, elapsed_ms: float) -> None:
        self._latest[name] = elapsed_ms
        self._samples[name].append(elapsed_ms)

    def latest(self) -> dict[str, float]:
        return dict(self._latest)

    def averages(self) -> dict[str, float]:
        return {
            name: sum(samples) / len(samples)
            for name, samples in self._samples.items()
            if samples
        }

