from __future__ import annotations

import cv2
import numpy as np

from glove_handtracking.segmentation.models import Segment, SegmentationResult


class TemporalMaskTracker:
    """Carry selected segmentation masks between expensive refresh frames."""

    def __init__(
        self,
        min_points: int = 8,
        max_points: int = 120,
        max_motion: float = 180.0,
        confidence_decay: float = 0.97,
    ) -> None:
        self.min_points = min_points
        self.max_points = max_points
        self.max_motion = max_motion
        self.confidence_decay = confidence_decay
        self.previous_gray: np.ndarray | None = None
        self.previous_segments: list[Segment] = []

    def reset(self) -> None:
        self.previous_gray = None
        self.previous_segments = []

    def refresh(self, frame: np.ndarray, segmentation: SegmentationResult | None) -> SegmentationResult | None:
        self.previous_gray = _gray(frame)
        self.previous_segments = list(segmentation.segments) if segmentation else []
        return segmentation

    def track(self, frame: np.ndarray) -> SegmentationResult | None:
        current_gray = _gray(frame)
        if self.previous_gray is None or not self.previous_segments:
            self.previous_gray = current_gray
            return None

        tracked = [
            segment
            for segment in (
                _track_one_segment(
                    self.previous_gray,
                    current_gray,
                    segment,
                    self.min_points,
                    self.max_points,
                    self.max_motion,
                    self.confidence_decay,
                )
                for segment in self.previous_segments
            )
            if segment is not None and segment.area > 0
        ]
        self.previous_gray = current_gray
        self.previous_segments = tracked
        return SegmentationResult(tracked) if tracked else None


def _gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _combined_mask(segments: list[Segment], shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for segment in segments:
        segment_mask = segment.mask
        if segment_mask.shape[:2] != shape:
            segment_mask = cv2.resize(segment_mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = cv2.bitwise_or(mask, segment_mask)
    return mask


def _track_one_segment(
    previous_gray: np.ndarray,
    current_gray: np.ndarray,
    segment: Segment,
    min_points: int,
    max_points: int,
    max_motion: float,
    confidence_decay: float,
) -> Segment | None:
    feature_mask = segment.mask
    if feature_mask.shape[:2] != previous_gray.shape:
        feature_mask = cv2.resize(
            feature_mask,
            (previous_gray.shape[1], previous_gray.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    points = cv2.goodFeaturesToTrack(
        previous_gray,
        maxCorners=max_points,
        qualityLevel=0.01,
        minDistance=5,
        mask=feature_mask,
    )
    if points is None or len(points) < min_points:
        return None

    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if next_points is None or status is None:
        return None

    valid = status.reshape(-1).astype(bool)
    if int(valid.sum()) < min_points:
        return None

    previous_valid = points.reshape(-1, 2)[valid]
    next_valid = next_points.reshape(-1, 2)[valid]
    deltas = next_valid - previous_valid
    dx, dy = np.median(deltas, axis=0)
    if float(np.hypot(dx, dy)) > max_motion:
        return None

    matrix, _inliers = cv2.estimateAffinePartial2D(
        previous_valid,
        next_valid,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.0,
    )
    if matrix is None:
        matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return _warp_segment(segment, matrix.astype(np.float32), current_gray.shape, confidence_decay)


def _warp_segment(
    segment: Segment,
    matrix: np.ndarray,
    shape: tuple[int, int],
    confidence_decay: float,
) -> Segment:
    shifted_mask = cv2.warpAffine(
        segment.mask,
        matrix,
        (shape[1], shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    ys, xs = np.where(shifted_mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return Segment(mask=shifted_mask, bbox=(0, 0, 1, 1), area=0, confidence=0.0, label=segment.label)
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return Segment(
        mask=shifted_mask,
        bbox=(x1, y1, max(1, x2 - x1 + 1), max(1, y2 - y1 + 1)),
        area=int(shifted_mask.sum() // 255),
        confidence=float(segment.confidence) * confidence_decay,
        label=segment.label,
    )
