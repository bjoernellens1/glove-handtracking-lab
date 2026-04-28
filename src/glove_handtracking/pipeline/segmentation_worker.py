from __future__ import annotations

import logging
import queue
import threading
from time import perf_counter
from typing import Any

import cv2

from glove_handtracking.segmentation import create_segmenter
from glove_handtracking.segmentation.models import Segment, SegmentationResult

from .packets import SegmentationJob, SegmentationJobResult

log = logging.getLogger(__name__)


class AsyncSegmentationWorker:
    """Single-model SAM worker. Jobs are dropped while a refresh is still running."""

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
        self.dropped_jobs = 0
        self.completed_jobs = 0

    def start(self) -> None:
        if self.segmenter_name == "none":
            return
        if self._thread is not None:
            return
        self._busy.set()
        self._thread = threading.Thread(target=self._run, name="segmentation-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._jobs.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)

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
                segmentation = _limit_segments(_scale_segmentation(segmentation, job), self.top_k)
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
    segments = sorted(segmentation.segments, key=lambda item: item.confidence * max(1, item.area), reverse=True)
    if top_k > 0:
        segments = segments[:top_k]
    return SegmentationResult(segments)


def _scale_segmentation(segmentation: SegmentationResult | None, job: SegmentationJob) -> SegmentationResult | None:
    if segmentation is None or (abs(job.scale_x - 1.0) < 1e-9 and abs(job.scale_y - 1.0) < 1e-9):
        return segmentation
    output_h, output_w = job.output_shape
    scaled: list[Segment] = []
    for segment in segmentation.segments:
        mask = cv2.resize(segment.mask, (output_w, output_h), interpolation=cv2.INTER_NEAREST)
        x, y, w, h = segment.bbox
        bbox = (
            int(round(x * job.scale_x)),
            int(round(y * job.scale_y)),
            max(1, int(round(w * job.scale_x))),
            max(1, int(round(h * job.scale_y))),
        )
        scaled.append(
            Segment(
                mask=mask,
                bbox=bbox,
                area=int(mask.sum() // 255),
                confidence=segment.confidence,
                label=segment.label,
            )
        )
    return SegmentationResult(scaled)
