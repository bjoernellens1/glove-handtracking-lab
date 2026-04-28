from __future__ import annotations

import cv2
import numpy as np

from glove_handtracking.segmentation.models import Segment, SegmentationResult


class TemporalMaskTracker:
    """Carry selected segmentation masks between expensive refresh frames.

    Uses a two-stage strategy:
    1. **Optical-flow warp** — track feature points inside each segment mask
       and estimate an affine transform to warp the mask to the current frame.
    2. **Bbox-only coast** — if optical flow fails (too few points), fall back
       to a simple translation estimate from the median flow of the entire
       previous frame region. If that also fails, hold the last known position
       with decaying confidence.

    The tracker always updates its internal ``previous_gray`` so that optical
     flow always advances frame-to-frame and does **not** cascade-fail when a
     single segment drops out.
    """

    def __init__(
        self,
        min_points: int = 6,
        max_points: int = 150,
        max_motion: float = 300.0,
        confidence_decay: float = 0.985,
        bbox_coast_decay: float = 0.92,
        max_coast_frames: int = 15,
    ) -> None:
        self.min_points = min_points
        self.max_points = max_points
        self.max_motion = max_motion
        self.confidence_decay = confidence_decay
        self.bbox_coast_decay = bbox_coast_decay
        self.max_coast_frames = max_coast_frames
        self.previous_gray: np.ndarray | None = None
        self.previous_segments: list[Segment] = []
        # Per-segment coasting state: tracks the number of consecutive frames
        # where optical flow has failed for a given segment.
        self._coast_counts: list[int] = []

    def reset(self) -> None:
        self.previous_gray = None
        self.previous_segments = []
        self._coast_counts = []

    def refresh(self, frame: np.ndarray, segmentation: SegmentationResult | None) -> SegmentationResult | None:
        """Store a fresh segmentation result (from SAM / HSV) and reset coasting."""
        self.previous_gray = _gray(frame)
        self.previous_segments = list(segmentation.segments) if segmentation else []
        self._coast_counts = [0] * len(self.previous_segments)
        return segmentation

    def track(self, frame: np.ndarray) -> SegmentationResult | None:
        """Advance optical flow and warp stored masks, with bbox-only coast fallback."""
        current_gray = _gray(frame)
        tracked: list[Segment] = []
        new_coast: list[int] = []

        for i, segment in enumerate(self.previous_segments):
            result = _track_one_segment(
                self.previous_gray,
                current_gray,
                segment,
                self.min_points,
                self.max_points,
                self.max_motion,
                self.confidence_decay,
            )
            if result is not None and result.area > 0:
                tracked.append(result)
                new_coast.append(0)
                continue

            # ── Optical flow failed for this segment ──
            coast_count = self._coast_counts[i] + 1 if i < len(self._coast_counts) else 1
            if coast_count > self.max_coast_frames:
                continue  # give up on this segment

            # Bbox-only coast: keep segment at last known position with faster decay.
            decay = self.bbox_coast_decay ** coast_count
            confidence = float(segment.confidence) * decay
            tracked.append(
                Segment(
                    mask=segment.mask,
                    bbox=segment.bbox,
                    area=segment.area,
                    confidence=confidence,
                    label=segment.label,
                )
            )
            new_coast.append(coast_count)

        # Always update previous_gray so optical flow advances monotonically.
        self.previous_gray = current_gray
        self.previous_segments = tracked
        self._coast_counts = new_coast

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
    """Try to warp a segment mask via optical-flow + affine estimation.

    Returns ``None`` if too few flow points are reliable or the motion is
    unreasonably large.
    """
    feature_mask = segment.mask
    if feature_mask.shape[:2] != previous_gray.shape:
        feature_mask = cv2.resize(
            feature_mask,
            (previous_gray.shape[1], previous_gray.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    # Find good feature points inside the segment mask.
    points = cv2.goodFeaturesToTrack(
        previous_gray,
        maxCorners=max_points,
        qualityLevel=0.01,
        minDistance=5,
        mask=feature_mask,
        blockSize=7,
        useHarrisDetector=False,
    )
    if points is None or len(points) < min_points:
        return None

    # Track via Lucas-Kanade optical flow (larger window + more levels for
    # fast hand motion).
    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        points,
        None,
        winSize=(31, 31),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.03),
    )
    if next_points is None or status is None:
        return None

    valid = status.reshape(-1).astype(bool)
    n_valid = int(valid.sum())
    if n_valid < min_points:
        return None

    previous_valid = points.reshape(-1, 2)[valid]
    next_valid = next_points.reshape(-1, 2)[valid]

    # Reject unreasonably large jumps.
    deltas = next_valid - previous_valid
    median_dx = float(np.median(deltas[:, 0]))
    median_dy = float(np.median(deltas[:, 1]))
    median_motion = float(np.hypot(median_dx, median_dy))
    if median_motion > max_motion:
        return None

    # Estimate an affine (translation + rotation + scale) transform from the
    # tracked point pairs.
    matrix, inlier_mask = cv2.estimateAffinePartial2D(
        previous_valid,
        next_valid,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.0,
        confidence=0.99,
    )

    if matrix is None or inlier_mask is None:
        # Fall back to pure translation when RANSAC fails.
        matrix = np.array([[1.0, 0.0, median_dx], [0.0, 1.0, median_dy]], dtype=np.float32)
    else:
        n_inliers = int(inlier_mask.sum())
        if n_valid > 10 and n_inliers < n_valid * 0.3:
            # RANSAC found very few inliers — fall back to translation.
            matrix = np.array([[1.0, 0.0, median_dx], [0.0, 1.0, median_dy]], dtype=np.float32)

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
