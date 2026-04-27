from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any


@dataclass
class FpsMeter:
    samples: deque[float] = field(default_factory=lambda: deque(maxlen=60))
    last: float | None = None

    def tick(self) -> float:
        now = perf_counter()
        if self.last is not None:
            delta = now - self.last
            if delta > 0:
                self.samples.append(1.0 / delta)
        self.last = now
        return self.fps

    @property
    def fps(self) -> float:
        if not self.samples:
            return 0.0
        return sum(self.samples) / len(self.samples)


def summarize_result(result: Any) -> dict[str, Any]:
    hand_landmarks = getattr(result, "hand_landmarks", None) or []
    handedness = getattr(result, "handedness", None) or []
    confidences = []
    labels = []
    for hand in handedness:
        if hand:
            confidences.append(float(hand[0].score))
            labels.append(str(hand[0].category_name))
    return {
        "num_hands_detected": len(hand_landmarks),
        "handedness": labels,
        "handedness_confidence": confidences,
        "bbox_sizes": [_bbox_size(landmarks) for landmarks in hand_landmarks],
    }


def _bbox_size(landmarks: Any) -> dict[str, float]:
    xs = [float(point.x) for point in landmarks]
    ys = [float(point.y) for point in landmarks]
    if not xs or not ys:
        return {"width": 0.0, "height": 0.0, "area": 0.0}
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    return {"width": width, "height": height, "area": width * height}

