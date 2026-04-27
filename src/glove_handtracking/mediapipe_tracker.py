from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HandTracker:
    def __init__(self, model_path: str, config: dict[str, Any], mode: str = "video") -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found at {path}. Run: python scripts/download_model.py"
            )
        tracker_cfg = config.get("tracker", {})
        running_mode = {
            "image": vision.RunningMode.IMAGE,
            "video": vision.RunningMode.VIDEO,
            "live_stream": vision.RunningMode.LIVE_STREAM,
        }[mode]
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(path)),
            running_mode=running_mode,
            num_hands=int(tracker_cfg.get("num_hands", 2)),
            min_hand_detection_confidence=float(
                tracker_cfg.get("min_hand_detection_confidence", 0.5)
            ),
            min_hand_presence_confidence=float(tracker_cfg.get("min_hand_presence_confidence", 0.5)),
            min_tracking_confidence=float(tracker_cfg.get("min_tracking_confidence", 0.5)),
        )
        self.mode = mode
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_timestamp_ms = -1

    def detect(self, bgr_image, timestamp_ms: int):
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.mode == "image":
            return self.landmarker.detect(mp_image)
        timestamp_ms = self._monotonic_timestamp(timestamp_ms)
        return self.landmarker.detect_for_video(mp_image, timestamp_ms)

    def _monotonic_timestamp(self, timestamp_ms: int) -> int:
        if timestamp_ms <= self.last_timestamp_ms:
            timestamp_ms = self.last_timestamp_ms + 1
        self.last_timestamp_ms = timestamp_ms
        return timestamp_ms

    def close(self) -> None:
        self.landmarker.close()
