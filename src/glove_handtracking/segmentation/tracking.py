from __future__ import annotations

import logging
from enum import Enum

import cv2
import numpy as np

from glove_handtracking.segmentation.models import Segment, SegmentationResult

log = logging.getLogger(__name__)


class TrackStatus(str, Enum):
    """Lifecycle states for a temporally tracked segment."""

    OBSERVED = "observed"   # Confirmed by detector/segmenter this frame
    TRACKED = "tracked"     # Propagated by optical flow from previous frame
    COASTING = "coasting"   # Optical flow failed, bbox held with decaying confidence
    LOST = "lost"           # Given up after max_coast_frames


class TemporalMaskTracker:
    """Carry selected segmentation masks between expensive refresh frames.

    Uses a three-stage strategy:
    1. **Optical-flow warp** — track feature points inside each segment mask
       and estimate an affine transform to warp the mask to the current frame.
       Includes forward-backward consistency check to detect drift.
    2. **Bbox-only coast** — if optical flow fails (too few points, inconsistent
       forward-backward flow, or large motion), hold the last known position
       with faster decaying confidence.
    3. **Lost** — after max_coast_frames of coasting, drop the segment.

    Optional **belt-flow compensation**: if ``belt_roi`` is provided, the median
    optical flow in the belt region is subtracted from the hand flow, giving
    ``hand_flow_relative = hand_flow - belt_flow``. This prevents drift when
    the conveyor belt itself is moving.

    The tracker always updates ``previous_gray`` monotonically so optical flow
    does not cascade-fail.
    """

    def __init__(
        self,
        min_points: int = 6,
        max_points: int = 150,
        max_motion: float = 300.0,
        confidence_decay: float = 0.985,
        bbox_coast_decay: float = 0.88,
        max_coast_frames: int = 10,
        belt_roi: tuple[int, int, int, int] | None = None,
        fb_error_threshold: float = 2.5,
    ) -> None:
        self.min_points = min_points
        self.max_points = max_points
        self.max_motion = max_motion
        self.confidence_decay = confidence_decay
        self.bbox_coast_decay = bbox_coast_decay
        self.max_coast_frames = max_coast_frames
        self.belt_roi = belt_roi
        self.fb_error_threshold = fb_error_threshold
        self.previous_gray: np.ndarray | None = None
        self.previous_segments: list[Segment] = []
        self._coast_counts: list[int] = []

    def reset(self) -> None:
        self.previous_gray = None
        self.previous_segments = []
        self._coast_counts = []

    def refresh(self, frame: np.ndarray, segmentation: SegmentationResult | None) -> SegmentationResult | None:
        """Store a fresh segmentation result (from SAM / HSV) and reset coasting."""
        self.previous_gray = _gray(frame)
        if segmentation:
            # Mark all refreshed segments as OBSERVED.
            observed = [
                Segment(
                    mask=s.mask,
                    bbox=s.bbox,
                    area=s.area,
                    confidence=abs(s.confidence),  # strip any stale negative flag
                    label=s.label,
                    track_status=TrackStatus.OBSERVED.value,
                )
                for s in segmentation.segments
            ]
            self.previous_segments = observed
        else:
            self.previous_segments = []
        self._coast_counts = [0] * len(self.previous_segments)
        return segmentation

    def track(self, frame: np.ndarray) -> SegmentationResult | None:
        """Advance optical flow and warp stored masks, with coast fallback."""
        current_gray = _gray(frame)
        tracked: list[Segment] = []
        new_coast: list[int] = []

        # Optional: estimate conveyor-belt motion for flow compensation.
        belt_flow = self._estimate_belt_flow(self.previous_gray, current_gray)

        for i, segment in enumerate(self.previous_segments):
            result = _track_one_segment(
                self.previous_gray,
                current_gray,
                segment,
                self.min_points,
                self.max_points,
                self.max_motion,
                self.confidence_decay,
                belt_flow=belt_flow,
                fb_error_threshold=self.fb_error_threshold,
            )
            if result is not None and result.area > 0:
                tracked.append(result)
                new_coast.append(0)
                continue

            # ── Optical flow failed for this segment ──
            coast_count = self._coast_counts[i] + 1 if i < len(self._coast_counts) else 1
            if coast_count > self.max_coast_frames:
                continue  # give up → LOST

            decay = self.bbox_coast_decay ** coast_count
            confidence = float(segment.confidence) * decay
            tracked.append(
                Segment(
                    mask=segment.mask,
                    bbox=segment.bbox,
                    area=segment.area,
                    confidence=confidence,
                    label=segment.label,
                    track_status=TrackStatus.COASTING.value,
                )
            )
            new_coast.append(coast_count)

        self.previous_gray = current_gray
        self.previous_segments = tracked
        self._coast_counts = new_coast
        return SegmentationResult(tracked) if tracked else None

    def _estimate_belt_flow(
        self,
        previous_gray: np.ndarray | None,
        current_gray: np.ndarray,
    ) -> tuple[float, float] | None:
        """Return median (dx, dy) of optical flow inside ``belt_roi``.

        Returns ``None`` if no belt ROI is set or flow estimation fails.
        """
        if self.belt_roi is None or previous_gray is None:
            return None
        bx, by, bw, bh = self.belt_roi
        h, w = previous_gray.shape[:2]
        bx = max(0, min(bx, w - 1))
        by = max(0, min(by, h - 1))
        bw = max(1, min(bw, w - bx))
        bh = max(1, min(bh, h - by))
        prev_crop = previous_gray[by : by + bh, bx : bx + bw]
        curr_crop = current_gray[by : by + bh, bx : bx + bw]

        points = cv2.goodFeaturesToTrack(
            prev_crop,
            maxCorners=50,
            qualityLevel=0.01,
            minDistance=5,
            blockSize=7,
        )
        if points is None or len(points) < 3:
            return None

        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_crop,
            curr_crop,
            points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if next_points is None or status is None:
            return None

        valid = status.reshape(-1).astype(bool)
        if valid.sum() < 3:
            return None

        deltas = next_points.reshape(-1, 2)[valid] - points.reshape(-1, 2)[valid]
        return (float(np.median(deltas[:, 0])), float(np.median(deltas[:, 1])))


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
    belt_flow: tuple[float, float] | None = None,
    fb_error_threshold: float = 2.5,
) -> Segment | None:
    """Try to warp a segment mask via optical-flow + affine estimation.

    Returns ``None`` if too few flow points are reliable, forward-backward
    consistency fails, or the motion is unreasonably large.
    """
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
        blockSize=7,
        useHarrisDetector=False,
    )
    if points is None or len(points) < min_points:
        return None

    # Forward flow: previous -> current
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

    # ── Forward-backward consistency check ──
    # Track the forward-matched points backward to see if they land near
    # the original positions. Large deviation = unreliable flow (occlusion,
    # drift, or motion blur).
    back_points, back_status, _ = cv2.calcOpticalFlowPyrLK(
        current_gray,
        previous_gray,
        next_valid,
        None,
        winSize=(31, 31),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.03),
    )
    if back_points is not None and back_status is not None:
        back_valid = back_status.reshape(-1).astype(bool)
        if back_valid.sum() >= min_points:
            fb_errors = np.linalg.norm(
                previous_valid[back_valid] - back_points.reshape(-1, 2)[back_valid],
                axis=1,
            )
            median_fb_error = float(np.median(fb_errors))
            if median_fb_error > fb_error_threshold:
                return None

    # ── Belt-flow compensation ──
    deltas = next_valid - previous_valid
    if belt_flow is not None:
        bdx, bdy = belt_flow
        deltas[:, 0] -= bdx
        deltas[:, 1] -= bdy

    median_dx = float(np.median(deltas[:, 0]))
    median_dy = float(np.median(deltas[:, 1]))
    median_motion = float(np.hypot(median_dx, median_dy))
    if median_motion > max_motion:
        return None

    matrix, inlier_mask = cv2.estimateAffinePartial2D(
        previous_valid,
        next_valid,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.0,
        confidence=0.99,
    )

    if matrix is None or inlier_mask is None:
        matrix = np.array([[1.0, 0.0, median_dx], [0.0, 1.0, median_dy]], dtype=np.float32)
    else:
        n_inliers = int(inlier_mask.sum())
        if n_valid > 10 and n_inliers < n_valid * 0.3:
            matrix = np.array([[1.0, 0.0, median_dx], [0.0, 1.0, median_dy]], dtype=np.float32)

    warped = _warp_segment(
        segment, matrix.astype(np.float32), current_gray.shape, confidence_decay
    )
    # Re-label as TRACKED (propagated by flow, not observed by detector).
    return Segment(
        mask=warped.mask,
        bbox=warped.bbox,
        area=warped.area,
        confidence=warped.confidence,
        label=warped.label,
        track_status=TrackStatus.TRACKED.value,
    )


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
        return Segment(
            mask=shifted_mask,
            bbox=(0, 0, 1, 1),
            area=0,
            confidence=0.0,
            label=segment.label,
            track_status=TrackStatus.LOST.value,
        )
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return Segment(
        mask=shifted_mask,
        bbox=(x1, y1, max(1, x2 - x1 + 1), max(1, y2 - y1 + 1)),
        area=int(shifted_mask.sum() // 255),
        confidence=float(segment.confidence) * confidence_decay,
        label=segment.label,
        track_status=segment.track_status,
    )
