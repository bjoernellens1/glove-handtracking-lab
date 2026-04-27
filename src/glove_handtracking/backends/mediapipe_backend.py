from __future__ import annotations

from typing import Any

from glove_handtracking.mediapipe_tracker import HandTracker


class MediaPipeLandmarkTracker:
    name = "mediapipe"

    def __init__(self, model_path: str, config: dict[str, Any], mode: str = "video") -> None:
        self.tracker = HandTracker(model_path, config, mode=mode)

    def track(self, frame, boxes: Any | None = None, timestamp_ms: int = 0):
        if boxes is not None:
            # MediaPipe Tasks Python HandLandmarker does not accept external ROIs.
            # Detector-guided cropping will be implemented as a separate adapter.
            pass
        return self.tracker.detect(frame, timestamp_ms)

    def close(self) -> None:
        self.tracker.close()

