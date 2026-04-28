from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np

from glove_handtracking.runtime.queues import LatestQueue, QueueStats

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FramePacket:
    frame_id: int
    timestamp_ms: float
    bgr: np.ndarray
    source_timestamp_ms: float


class AsyncOpenCvCapture:
    def __init__(
        self,
        source: str,
        queue_size: int = 4,
        drop_old: bool = True,
        benchmark_mode: bool = False,
        realtime: bool = False,
        playback_rate: float = 1.0,
    ) -> None:
        self.source = int(source) if source.isdigit() else source
        self.drop_old = drop_old and not benchmark_mode
        self.benchmark_mode = benchmark_mode
        self.playback_rate = max(0.01, playback_rate)
        # Auto-enable realtime when a non-default playback rate is set.
        self.realtime = (realtime or self.playback_rate != 1.0) and not benchmark_mode
        self.frames: LatestQueue[FramePacket] = LatestQueue(queue_size)
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._thread: threading.Thread | None = None
        self._capture: cv2.VideoCapture | None = None
        self._frame_id = 0
        self._last_timestamp_ms = -1.0
        self._eof = False

    def start(self) -> None:
        if self._thread is not None:
            return
        self._capture = cv2.VideoCapture(self.source)
        if self._capture is not None:
            self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self._capture is None or not self._capture.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source}")
        self._thread = threading.Thread(target=self._run, name="opencv-decoder", daemon=True)
        self._thread.start()

    def read(self, timeout: float = 0.25) -> FramePacket | None:
        latest = self.frames.drain_latest()
        if latest is not None:
            return latest
        if self._eof:
            return None
        try:
            return self.frames.get(timeout=timeout)
        except Exception:
            return None

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._capture is not None:
            self._capture.release()

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()
        # Reset playback clock so resume doesn't jump ahead.
        if hasattr(self, "_clock") and self._clock is not None:
            self._clock.reset()

    @property
    def eof(self) -> bool:
        return self._eof

    def stats(self) -> QueueStats:
        return self.frames.stats()

    def _run(self) -> None:
        assert self._capture is not None
        fps = float(self._capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_period_ms = 1000.0 / fps if fps > 0 else 1.0
        self._clock = _PlaybackClock(self.playback_rate)
        clock = self._clock
        while not self._stop.is_set():
            if self._paused.is_set():
                self._stop.wait(0.01)
                continue
            ok, image = self._capture.read()
            if not ok:
                self._eof = True
                break
            timestamp_ms = float(self._capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if timestamp_ms <= 0:
                timestamp_ms = self._frame_id * frame_period_ms
            if timestamp_ms <= self._last_timestamp_ms:
                timestamp_ms = self._last_timestamp_ms + max(1.0, frame_period_ms)
            self._last_timestamp_ms = timestamp_ms
            packet = FramePacket(
                frame_id=self._frame_id,
                timestamp_ms=timestamp_ms,
                source_timestamp_ms=timestamp_ms,
                bgr=image,
            )
            if self.realtime and not clock.wait(timestamp_ms, self._stop):
                break
            if self.drop_old:
                self.frames.put_latest(packet)
            else:
                self.frames.put_blocking(packet)
            self._frame_id += 1
            if self.benchmark_mode:
                sleep(0)
        log.info("decoder stopped at frame %s", self._frame_id)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class _PlaybackClock:
    def __init__(self, rate: float) -> None:
        self.rate = rate
        self._base_source_ms: float | None = None
        self._base_wall_s: float | None = None

    def reset(self) -> None:
        """Reset clock base so next wait() starts fresh (used on resume)."""
        self._base_source_ms = None
        self._base_wall_s = None

    def wait(self, source_timestamp_ms: float, stop_event: threading.Event) -> bool:
        now = monotonic()
        if self._base_source_ms is None or self._base_wall_s is None:
            self._base_source_ms = source_timestamp_ms
            self._base_wall_s = now
            return not stop_event.is_set()
        elapsed_source_s = max(0.0, (source_timestamp_ms - self._base_source_ms) / 1000.0)
        target_wall_s = self._base_wall_s + elapsed_source_s / self.rate
        delay = target_wall_s - now
        return not stop_event.wait(delay) if delay > 0 else not stop_event.is_set()
