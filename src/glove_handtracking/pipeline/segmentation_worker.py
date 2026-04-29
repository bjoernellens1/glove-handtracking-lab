from __future__ import annotations

import logging
import queue
import threading
import time
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from glove_handtracking.segmentation import create_segmenter
from glove_handtracking.segmentation.models import Segment, SegmentationResult

from .packets import SegmentationJob, SegmentationJobResult

log = logging.getLogger(__name__)


class AsyncSegmentationWorker:
    """Single-model GPU-inference worker.

    One model instance per process — this worker is the SOLE owner of GPU
    inference.  No other thread (including the main thread) may create
    or use a SAM/DINO/SAM3-family model instance.

    The worker thread is non-daemon to prevent abrupt GPU-kernel kills
    at process exit, and stop() blocks until inference finishes.
    """

    def __init__(
        self,
        *,
        segmenter_name: str,
        config: dict[str, Any],
        min_area: int,
        prompts: list[str],
        sam_model: str | None,
        provider_names: list[str],
        torch_device: str,
        torch_dtype: str = "auto",
        cache_text_embeds: bool,
        fallback_to_cpu: bool,
        top_k: int,
    ) -> None:
        self.segmenter_name = segmenter_name
        self.config = config
        self.min_area = min_area
        self.prompts = prompts
        self.sam_model = sam_model
        self.provider_names = provider_names
        self.torch_device = torch_device
        self.torch_dtype = torch_dtype
        self.cache_text_embeds = cache_text_embeds
        self.fallback_to_cpu = fallback_to_cpu
        self.top_k = top_k
        self._jobs: queue.Queue[SegmentationJob | None] = queue.Queue(maxsize=1)
        self._results: queue.Queue[SegmentationJobResult] = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._busy = threading.Event()
        self._disabled = threading.Event()
        self._thread: threading.Thread | None = None
        self._segmenter: Any = None
        self.dropped_jobs = 0
        self.completed_jobs = 0

    def start(self) -> None:
        if self.segmenter_name == "none":
            return
        if self._thread is not None:
            return
        self._busy.set()
        # Non-daemon: prevent abrupt GPU-kernel kill at process exit.
        self._thread = threading.Thread(target=self._run, name="segmentation-worker", daemon=False)
        self._thread.start()

    def stop(self) -> None:
        """Signal stop and wait for GPU inference to finish cleanly."""
        self._stop.set()
        try:
            self._jobs.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join()

    def submit(self, job: SegmentationJob) -> bool:
        if self.segmenter_name == "none" or self._disabled.is_set():
            return False
        if self._busy.is_set():
            self.dropped_jobs += 1
            return False
        try:
            self._jobs.put_nowait(job)
            return True
        except queue.Full:
            self.dropped_jobs += 1
            return False

    def run_blocking(self, job: SegmentationJob) -> SegmentationJobResult | None:
        """Submit a job and block until the result is ready.

        Used for synchronous stepping — the main thread pauses until
        the GPU worker finishes processing this single frame.  No
        second model instance is created; the worker's existing
        model handles the request.

        Returns ``None`` if the segmenter is disabled or not started.
        """
        if self._disabled.is_set() or self.segmenter_name == "none":
            return None
        # Drain any stale queued results
        while True:
            try:
                self._results.get_nowait()
            except queue.Empty:
                break
        # Wait for worker to finish current job
        while self._busy.is_set():
            time.sleep(0.01)
        self._jobs.put_nowait(job)
        # Wait for result
        try:
            return self._results.get(timeout=120.0)
        except queue.Empty:
            log.error("blocking segmentation timed out after 120 s")
            return None

    def result_nowait(self) -> SegmentationJobResult | None:
        latest: SegmentationJobResult | None = None
        while True:
            try:
                latest = self._results.get_nowait()
            except queue.Empty:
                return latest

    @property
    def busy(self) -> bool:
        return self._busy.is_set()

    def _run(self) -> None:
        try:
            segmenter = create_segmenter(
                self.segmenter_name,
                self.config,
                self.min_area,
                self.prompts,
                self.sam_model,
                self.provider_names,
                torch_device=self.torch_device,
                torch_dtype=self.torch_dtype,
                cache_text_embeds=self.cache_text_embeds,
                fallback_to_cpu=self.fallback_to_cpu,
                top_k=self.top_k,
            )
            log.info("segmenter ready: %s", self.segmenter_name)
        except Exception as exc:
            log.exception("failed to create segmenter")
            self._publish(SegmentationJobResult(-1, 0.0, None, 0.0, error=str(exc)))
            self._disabled.set()
            self._busy.clear()
            return
        self._busy.clear()

        is_video_tracker = getattr(segmenter, "is_stateful_video", False)
        video_initialized = False

        while not self._stop.is_set():
            job = self._jobs.get()
            if job is None:
                break
            self._busy.set()
            start = perf_counter()
            try:
                if is_video_tracker:
                    # Stateful video tracker: owns session memory across frames.
                    # First call = initialize; subsequent calls = step.
                    if not video_initialized:
                        segmentation = segmenter.initialize(job.image_bgr)
                        # Only consider initialized if we actually got objects.
                        # An empty result means the frame had no visible glove;
                        # the next keyframe should retry initialize().
                        video_initialized = bool(segmentation and segmentation.segments)
                    else:
                        segmentation = segmenter.step(job.image_bgr)
                        # If step() loses tracking, reset so next keyframe
                        # re-initializes from scratch.
                        if segmentation is None or not segmentation.segments:
                            video_initialized = False
                else:
                    segmentation = segmenter.segment(job.image_bgr) if segmenter else None
                segmentation = _limit_segments(_remap_segmentation(segmentation, job), self.top_k)
                elapsed_ms = (perf_counter() - start) * 1000.0
                self.completed_jobs += 1
                count = len(segmentation.segments) if segmentation else 0
                log.info(
                    "segmentation frame=%s count=%s infer_ms=%.1f",
                    job.frame_id,
                    count,
                    elapsed_ms,
                )
                self._publish(
                    SegmentationJobResult(
                        frame_id=job.frame_id,
                        timestamp_ms=job.timestamp_ms,
                        segmentation=segmentation,
                        infer_ms=elapsed_ms,
                    )
                )
            except Exception as exc:
                elapsed_ms = (perf_counter() - start) * 1000.0
                log.exception("segmentation failed")
                # On failure in video tracker, reset so next keyframe re-initializes.
                if is_video_tracker:
                    video_initialized = False
                self._publish(
                    SegmentationJobResult(
                        frame_id=job.frame_id,
                        timestamp_ms=job.timestamp_ms,
                        segmentation=None,
                        infer_ms=elapsed_ms,
                        error=str(exc),
                    )
                )
            finally:
                self._busy.clear()

    def _publish(self, result: SegmentationJobResult) -> None:
        try:
            self._results.put_nowait(result)
        except queue.Full:
            try:
                self._results.get_nowait()
            except queue.Empty:
                pass
            self._results.put_nowait(result)


def _limit_segments(segmentation: SegmentationResult | None, top_k: int) -> SegmentationResult | None:
    if segmentation is None:
        return None
    segments = sorted(
        segmentation.segments,
        key=lambda item: item.confidence * max(1, item.area),
        reverse=True,
    )
    if top_k > 0:
        segments = segments[:top_k]
    return SegmentationResult(segments)


def _remap_segmentation(segmentation: SegmentationResult | None, job: SegmentationJob) -> SegmentationResult | None:
    """Remap segmentation results from segmenter input coordinates to full-frame coordinates.

    Handles:
    - Scale remapping (when image was resized before segmentation)
    - Offset remapping (when a cropped ROI was segmented)
    - ROI canvas placement (when ROI feeding is active, masks are resized to
      crop size then placed in a full-frame canvas at the offset)
    """
    if segmentation is None:
        return None

    needs_scale = abs(job.scale_x - 1.0) > 1e-9 or abs(job.scale_y - 1.0) > 1e-9
    needs_offset = job.roi_offset_x != 0 or job.roi_offset_y != 0
    needs_roi_placement = job.roi_output_shape is not None

    if not needs_scale and not needs_offset and not needs_roi_placement:
        return segmentation

    output_h, output_w = job.output_shape
    scaled: list[Segment] = []
    for segment in segmentation.segments:
        mask = segment.mask

        if needs_roi_placement:
            # ROI feeding: resize mask to crop size, then place in full-frame canvas.
            roi_h, roi_w = job.roi_output_shape
            if needs_scale:
                mask = cv2.resize(mask, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
            full_mask = np.zeros((output_h, output_w), dtype=np.uint8)
            y1 = job.roi_offset_y
            x1 = job.roi_offset_x
            h, w = mask.shape[:2]
            # Clip to canvas bounds to avoid overflow.
            y2 = min(y1 + h, output_h)
            x2 = min(x1 + w, output_w)
            h_clip = y2 - y1
            w_clip = x2 - x1
            if h_clip > 0 and w_clip > 0:
                full_mask[y1:y2, x1:x2] = mask[:h_clip, :w_clip]
            mask = full_mask
        else:
            # No ROI feeding: resize mask directly to full-frame size.
            if needs_scale:
                mask = cv2.resize(mask, (output_w, output_h), interpolation=cv2.INTER_NEAREST)

        # Remap bbox: first apply scale (segmenter -> crop or full-frame), then offset.
        x, y, w, h = segment.bbox
        if needs_scale:
            x = int(round(x * job.scale_x))
            y = int(round(y * job.scale_y))
            w = max(1, int(round(w * job.scale_x)))
            h = max(1, int(round(h * job.scale_y)))

        x = x + job.roi_offset_x
        y = y + job.roi_offset_y

        scaled.append(
            Segment(
                mask=mask,
                bbox=(x, y, w, h),
                area=int(mask.sum() // 255),
                confidence=segment.confidence,
                label=segment.label,
            )
        )
    return SegmentationResult(scaled)
