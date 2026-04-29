from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BeltMotion:
    dx_px: float          # raw dx in pixels/frame
    dy_px: float          # raw dy in pixels/frame
    speed_px: float       # magnitude in px/frame
    speed_m_s: float      # magnitude in m/s
    confidence: float     # 0.0-1.0 based on n_points and std
    n_points: int
    std: float
    ema_dx: float
    ema_dy: float


class BeltRoiAutoEstimator:
    """Auto-estimate conveyor-belt ROI from dominant motion in warmup frames.

    During the first ``warmup_frames`` the estimator collects sparse optical
    flow on the full frame (excluding a hand mask if provided).  It then:

    1. Finds the dominant flow direction via histogram of flow angles.
    2. Keeps only points whose flow angle is within ``angle_tolerance_deg``
       of the dominant direction.
    3. Computes the bounding box of those inlier points — this becomes the
       auto-estimated belt ROI.

    If no dominant motion is found, ``roi`` remains ``None``.
    """

    def __init__(
        self,
        warmup_frames: int = 15,
        angle_tolerance_deg: float = 25.0,
        min_inlier_points: int = 20,
        max_corners: int = 200,
        quality_level: float = 0.005,
        min_distance: int = 10,
    ) -> None:
        self.warmup_frames = warmup_frames
        self.angle_tolerance_deg = angle_tolerance_deg
        self.min_inlier_points = min_inlier_points
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self._frame_count = 0
        self._prev_gray: np.ndarray | None = None
        self._flow_points: list[np.ndarray] = []   # (N, 2) arrays of point positions
        self._flow_vectors: list[np.ndarray] = []  # (N, 2) arrays of (dx, dy)
        self._roi: tuple[int, int, int, int] | None = None

    @property
    def roi(self) -> tuple[int, int, int, int] | None:
        """The auto-estimated belt ROI, or ``None`` if not ready."""
        return self._roi

    @property
    def ready(self) -> bool:
        """``True`` once the ROI has been estimated."""
        return self._roi is not None

    def update(self, gray: np.ndarray, ignore_mask: np.ndarray | None = None) -> None:
        """Feed a new frame into the warmup collector.

        ``ignore_mask`` should be a uint8 mask where non-zero pixels are
        excluded from flow sampling (e.g. hand masks).
        """
        if self.ready:
            return

        if self._prev_gray is None:
            self._prev_gray = gray.copy()
            return

        # Build sampling mask: exclude ignore_mask regions.
        sample_mask = None
        if ignore_mask is not None:
            sample_mask = cv2.bitwise_not(ignore_mask)
            # Also erode slightly to avoid edge effects near hands.
            kernel = np.ones((5, 5), np.uint8)
            sample_mask = cv2.erode(sample_mask, kernel, iterations=1)

        points = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=sample_mask,
            blockSize=7,
        )
        if points is None or len(points) < 5:
            self._prev_gray = gray.copy()
            return

        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            gray,
            points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        self._prev_gray = gray.copy()

        if next_points is None or status is None:
            return

        valid = status.reshape(-1).astype(bool)
        if valid.sum() < 5:
            return

        prev_valid = points.reshape(-1, 2)[valid]
        deltas = next_points.reshape(-1, 2)[valid] - prev_valid

        self._flow_points.append(prev_valid)
        self._flow_vectors.append(deltas)
        self._frame_count += 1

        if self._frame_count >= self.warmup_frames:
            self._compute_roi()

    def _compute_roi(self) -> None:
        """Cluster collected flow vectors and derive the belt ROI."""
        if not self._flow_points:
            return

        all_points = np.vstack(self._flow_points)
        all_vectors = np.vstack(self._flow_vectors)

        # Filter out near-zero motion (stationary background).
        magnitudes = np.hypot(all_vectors[:, 0], all_vectors[:, 1])
        motion_mask = magnitudes > 0.5
        if motion_mask.sum() < self.min_inlier_points:
            return

        points = all_points[motion_mask]
        vectors = all_vectors[motion_mask]
        angles = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0]))

        # Find dominant angle via histogram.
        hist, bin_edges = np.histogram(angles, bins=36, range=(-180, 180))
        dominant_bin = int(np.argmax(hist))
        dominant_angle = (bin_edges[dominant_bin] + bin_edges[dominant_bin + 1]) / 2.0

        # Keep inliers within angle tolerance.
        angle_diff = np.abs((angles - dominant_angle + 180) % 360 - 180)
        inlier_mask = angle_diff <= self.angle_tolerance_deg
        n_inliers = int(inlier_mask.sum())

        if n_inliers < self.min_inlier_points:
            return

        inlier_points = points[inlier_mask]
        x1, y1 = int(inlier_points[:, 0].min()), int(inlier_points[:, 1].min())
        x2, y2 = int(inlier_points[:, 0].max()), int(inlier_points[:, 1].max())

        # Expand by 15 % and ensure minimum size.
        pad_x = max(20, int((x2 - x1) * 0.15))
        pad_y = max(20, int((y2 - y1) * 0.15))
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = x2 + pad_x
        y2 = y2 + pad_y

        self._roi = (x1, y1, x2 - x1, y2 - y1)


class BeltMotionEstimator:
    """Estimates median optical flow inside a conveyor-belt ROI.

    Uses ``cv2.goodFeaturesToTrack`` + ``cv2.calcOpticalFlowPyrLK`` to
    track sparse feature points.  Measurements are validated via
    forward-backward consistency and smoothed with an exponential moving
    average (EMA).  Pixel/frame speeds are converted to m/s using
    ``pixels_per_meter`` and ``fps``.
    """

    def __init__(
        self,
        belt_roi: tuple[int, int, int, int] | None,
        pixels_per_meter: float = 100.0,
        fps: float = 30.0,
        ema_alpha: float = 0.85,
        min_points: int = 10,
        max_flow_std: float = 5.0,
        fb_error_threshold: float = 2.5,
        playback_rate: float = 1.0,
    ) -> None:
        self.belt_roi = belt_roi
        self.pixels_per_meter = pixels_per_meter
        self.fps = fps
        self.ema_alpha = ema_alpha
        self.min_points = min_points
        self.max_flow_std = max_flow_std
        self.fb_error_threshold = fb_error_threshold
        self.playback_rate = playback_rate
        self._ema_dx: float | None = None
        self._ema_dy: float | None = None

    def update(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> BeltMotion | None:
        """Estimate belt motion between two grayscale frames.

        Returns ``None`` if no belt ROI is set or estimation fails.
        """
        if self.belt_roi is None:
            return None

        bx, by, bw, bh = self.belt_roi
        h, w = prev_gray.shape[:2]

        # Clip ROI to image bounds.
        bx = max(0, min(bx, w - 1))
        by = max(0, min(by, h - 1))
        bw = max(1, min(bw, w - bx))
        bh = max(1, min(bh, h - by))

        prev_crop = prev_gray[by : by + bh, bx : bx + bw]
        curr_crop = curr_gray[by : by + bh, bx : bx + bw]

        points = cv2.goodFeaturesToTrack(
            prev_crop,
            maxCorners=50,
            qualityLevel=0.01,
            minDistance=5,
            blockSize=7,
        )
        if points is None or len(points) < 2:
            return None

        # Forward tracking.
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
        n_points = int(valid.sum())
        if n_points < 2:
            return None

        prev_valid = points.reshape(-1, 2)[valid]
        next_valid = next_points.reshape(-1, 2)[valid]

        # Forward-backward consistency check.
        fb_error = 0.0
        back_points, back_status, _ = cv2.calcOpticalFlowPyrLK(
            curr_crop,
            prev_crop,
            next_valid,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if back_points is not None and back_status is not None:
            back_valid = back_status.reshape(-1).astype(bool)
            if back_valid.sum() >= 2:
                fb_errors = np.linalg.norm(
                    prev_valid[back_valid] - back_points.reshape(-1, 2)[back_valid],
                    axis=1,
                )
                fb_error = float(np.median(fb_errors))

        deltas = next_valid - prev_valid
        dx_px = float(np.median(deltas[:, 0]))
        dy_px = float(np.median(deltas[:, 1]))
        speed_px = float(np.hypot(dx_px, dy_px))
        std = float(np.std(np.hypot(deltas[:, 0], deltas[:, 1])))

        # Confidence: start at 1.0, penalise by each quality indicator.
        confidence = 1.0
        if n_points < self.min_points:
            confidence *= 0.3
        if std > self.max_flow_std:
            confidence *= 0.5
        if fb_error > self.fb_error_threshold:
            confidence *= 0.5
        confidence = max(0.0, min(1.0, confidence))

        # EMA smoothing.
        if self._ema_dx is None:
            self._ema_dx = dx_px
            self._ema_dy = dy_px
        else:
            self._ema_dx = self.ema_alpha * self._ema_dx + (1.0 - self.ema_alpha) * dx_px
            self._ema_dy = self.ema_alpha * self._ema_dy + (1.0 - self.ema_alpha) * dy_px

        # Convert px/frame to m/s.
        effective_fps = self.fps * self.playback_rate
        speed_m_s = speed_px * effective_fps / self.pixels_per_meter

        return BeltMotion(
            dx_px=dx_px,
            dy_px=dy_px,
            speed_px=speed_px,
            speed_m_s=speed_m_s,
            confidence=confidence,
            n_points=n_points,
            std=std,
            ema_dx=self._ema_dx,
            ema_dy=self._ema_dy,
        )
