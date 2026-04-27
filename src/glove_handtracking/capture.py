from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True)
class Frame:
    frame_id: int
    timestamp_ms: float
    image: object


class VideoSource:
    def __init__(self, source: str) -> None:
        self.source = int(source) if source.isdigit() else source
        self.capture = cv2.VideoCapture(self.source)
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")
        self.frame_id = 0
        fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0.0)
        self.frame_period_ms = 1000.0 / fps if fps > 0 else 1.0
        self.last_timestamp_ms = -1.0

    def read(self) -> Frame | None:
        ok, image = self.capture.read()
        if not ok:
            return None
        timestamp_ms = self.capture.get(cv2.CAP_PROP_POS_MSEC)
        if timestamp_ms <= 0:
            timestamp_ms = self.frame_id * self.frame_period_ms
        if timestamp_ms <= self.last_timestamp_ms:
            timestamp_ms = self.last_timestamp_ms + max(1.0, self.frame_period_ms)
        self.last_timestamp_ms = timestamp_ms
        frame = Frame(self.frame_id, timestamp_ms, image)
        self.frame_id += 1
        return frame

    def release(self) -> None:
        self.capture.release()


def ensure_session_dirs(session_dir: str | None) -> Path | None:
    if not session_dir:
        return None
    root = Path(session_dir)
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "processed").mkdir(parents=True, exist_ok=True)
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    return root
