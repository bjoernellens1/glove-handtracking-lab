from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from glove_handtracking.segmentation.models import Segment, SegmentationResult


class HsvGloveSegmenter:
    name = "hsv-glove"

    def __init__(self, config: dict[str, Any], min_area: int = 700) -> None:
        self.config = config
        self.min_area = min_area

    def segment(self, frame: np.ndarray) -> SegmentationResult:
        mask_config = self.config["preprocessing"]["mask"]
        mask = self._build_mask(frame, mask_config)
        segments = segments_from_mask(mask, self.min_area)
        return SegmentationResult(segments=segments)

    def _build_mask(self, frame: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array(
            [int(cfg.get("h_min", 0)), int(cfg.get("s_min", 0)), int(cfg.get("v_min", 0))],
            dtype=np.uint8,
        )
        upper = np.array(
            [int(cfg.get("h_max", 179)), int(cfg.get("s_max", 255)), int(cfg.get("v_max", 255))],
            dtype=np.uint8,
        )
        mask = cv2.inRange(hsv, lower, upper)
        open_size = int(cfg.get("morph_open", 0))
        close_size = int(cfg.get("morph_close", 0))
        if open_size > 0:
            kernel = np.ones((open_size * 2 + 1, open_size * 2 + 1), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if close_size > 0:
            kernel = np.ones((close_size * 2 + 1, close_size * 2 + 1), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask


def segments_from_mask(mask: np.ndarray, min_area: int) -> list[Segment]:
    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segments: list[Segment] = []
    for contour in contours:
        area = int(cv2.contourArea(contour))
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        segment_mask = np.zeros_like(mask)
        cv2.drawContours(segment_mask, [contour], -1, 255, thickness=cv2.FILLED)
        segments.append(
            Segment(
                mask=segment_mask,
                bbox=(x, y, w, h),
                area=area,
                confidence=min(1.0, area / max(1, mask.shape[0] * mask.shape[1])),
            )
        )
    return sorted(segments, key=lambda segment: segment.area, reverse=True)
