from __future__ import annotations

# ruff: noqa: E402

import argparse
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from glove_handtracking.runtime_env import configure_runtime_environment

configure_runtime_environment()

import cv2
import numpy as np

from glove_handtracking.capture import ensure_session_dirs
from glove_handtracking.config import deep_merge, load_config, save_yaml
from glove_handtracking.mediapipe_tracker import HandTracker
from glove_handtracking.metrics import FpsMeter, summarize_result
from glove_handtracking.pipeline.packets import PipelineFrame, SegmentationJob
from glove_handtracking.pipeline.segmentation_worker import AsyncSegmentationWorker
from glove_handtracking.preprocessing import PreprocessingPipeline
from glove_handtracking.recording import SessionRecorder
from glove_handtracking.runtime.device import (
    configure_repo_rocm_cache,
    dtype_label,
    normalize_torch_device,
    torch_runtime_info,
)
from glove_handtracking.segmentation import SegmentationResult
from glove_handtracking.segmentation.belt_motion import BeltMotion, BeltMotionEstimator, BeltRoiAutoEstimator
from glove_handtracking.runtime.logging import configure_logging, startup_panel, timing_table
from glove_handtracking.runtime.profiling import StageProfiler
from glove_handtracking.runtime.queues import LatestQueue
from glove_handtracking.segmentation.models import Segment
from glove_handtracking.segmentation.roi import extract_roi, map_normalized_landmarks_to_frame
from glove_handtracking.segmentation.tracking import TemporalMaskTracker
from glove_handtracking.stream_capture import AsyncOpenCvCapture, FramePacket, repo_root
from glove_handtracking.ui_trackbars import TrackbarUI
from glove_handtracking.visualization import (
    draw_landmarks,
    fit_width,
    overlay_mask,
    put_status,
)
from glove_handtracking.web_stream import start_web_stream

log = logging.getLogger(__name__)


@dataclass
class WebPublishJob:
    frame: np.ndarray
    status: dict[str, Any]
    config: dict[str, Any]


class AsyncWebPublisher:
    def __init__(self, web_control) -> None:
        self.web_control = web_control
        self.queue: LatestQueue[WebPublishJob] = LatestQueue(maxsize=2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="web-publisher", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit(self, frame: np.ndarray, status: dict[str, Any], config: dict[str, Any]) -> None:
        self.queue.put_latest(WebPublishJob(frame=frame, status=status, config=config))

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            job = self.queue.drain_latest()
            if job is None:
                time.sleep(0.005)
                continue
            self.web_control.publish(job.frame, job.status, job.config)


_HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]


class FrameBuffer:
    """Ring buffer of processed frames for backward stepping."""

    def __init__(self, maxlen: int = 200) -> None:
        self._frames: deque[PipelineFrame] = deque(maxlen=maxlen)

    def push(self, frame: PipelineFrame) -> None:
        self._frames.append(frame)

    def get(self, frame_id: int) -> PipelineFrame | None:
        for f in self._frames:
            if f.frame_id == frame_id:
                return f
        return None

    def last(self) -> PipelineFrame | None:
        return self._frames[-1] if self._frames else None

    def has(self, frame_id: int) -> bool:
        return any(f.frame_id == frame_id for f in self._frames)

    def nearest_before(self, frame_id: int) -> PipelineFrame | None:
        best: PipelineFrame | None = None
        for f in self._frames:
            if f.frame_id <= frame_id:
                if best is None or f.frame_id > best.frame_id:
                    best = f
        return best


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Streaming glove hand-tracking pipeline.")
    parser.add_argument("--source", required=True, help="Camera index or video path.")
    parser.add_argument("--model", default="models/hand_landmarker.task", help="MediaPipe task model.")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML tuning profile.")
    parser.add_argument("--save-session", default=None, help="Directory for failure frames and profiles.")
    parser.add_argument("--log-level", default="INFO", help="Console log level.")
    parser.add_argument("--queue-size", type=int, default=4, help="Bounded decode queue size.")
    parser.add_argument("--benchmark-mode", action="store_true", help="Process every frame without dropping.")
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Throttle file playback to source timestamps instead of running as fast as possible.",
    )
    parser.add_argument(
        "--playback-rate",
        type=float,
        default=1.0,
        help="Playback speed multiplier used with --realtime. 1.0 means recorded realtime.",
    )
    parser.add_argument("--processed-only", action="store_true", help="Compatibility flag; streaming mode uses one keypoint path.")
    parser.add_argument("--no-tracker", action="store_true", help="Disable MediaPipe keypoints.")
    parser.add_argument("--process-width", type=int, default=960, help="Resize frame before pipeline stages.")
    parser.add_argument("--process-height", type=int, default=None, help="Optional fixed process height.")
    parser.add_argument("--display-width", type=int, default=1600, help="Maximum displayed/web frame width.")
    parser.add_argument("--display-mode", choices=["opencv", "web", "both", "none"], default="web")
    parser.add_argument("--preprocess-backend", choices=["opencv-cpu", "opencv-opencl"], default="opencv-cpu")
    parser.add_argument("--onnx-provider", action="append", default=[], help="Future ONNX provider hook.")
    parser.add_argument("--torch-device", choices=["auto", "cpu", "cuda", "rocm"], default="auto")
    parser.add_argument("--torch-dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    parser.add_argument(
        "--torch-compile",
        choices=["none", "default", "reduce-overhead"],
        default="none",
        help="Reserved for torch segmenters; fixed-shape only.",
    )
    parser.add_argument("--gpu-sync-timing", action="store_true", help="Enable torch.cuda.synchronize() around segmentation timing (off by default).")
    parser.add_argument(
        "--segmenter",
        choices=[
            "none",
            "hsv-glove",
            "sam3",
            "sam3-video",
            "sam3-lite-text-l",
            "sam3-image",
            "efficientsam3",
        ],
        default="none",
    )
    parser.add_argument(
        "--segment-source",
        choices=["process", "processed"],
        default="processed",
        help="Image source fed to the segmenter: 'process' (raw resized) or 'processed' (after hue/contrast/gamma)."
        " Use 'process' for SAM text-prompt models, 'processed' for HSV mask-based segmentation.",
    )
    parser.add_argument("--segment-prompts", default="blue glove", help="Comma-separated prompt text.")
    parser.add_argument("--sam3-model", default=None, help="Local SAM/SAM-lite/EfficientSAM3 model path.")
    parser.add_argument("--cache-text-embeds", action="store_true", help="Try prompt embedding cache.")
    parser.add_argument("--sam-fallback-to-cpu", action="store_true", help="Allow CPU fallback for SAM backends.")
    parser.add_argument("--force-segmentation", action="store_true", help="Run segmentation on every stepped frame regardless of keyframe logic.")
    parser.add_argument("--frame-buffer-size", type=int, default=None, help="Max stepped frames in ring buffer. Auto: 30 for SAM, 200 else.")
    parser.add_argument("--segment-min-area", type=int, default=700)
    parser.add_argument("--segment-top-k", type=int, default=3)
    parser.add_argument("--segment-refresh", type=int, default=None, help="Keyframe interval.")
    parser.add_argument(
        "--segment-mode",
        choices=["keyframe-track", "every-frame"],
        default="keyframe-track",
        help="Sparse keyframe segmentation plus tracking, or forced per-frame segmentation.",
    )
    parser.add_argument(
        "--segment-select",
        choices=["largest", "largest-in-roi", "nearest-point", "lower-half", "right-half", "left-half"],
        default="largest",
        help="How to select one segment from all detected segments.",
    )
    parser.add_argument(
        "--segment-roi",
        default=None,
        help="Prefer segments intersecting this ROI: x,y,w,h in process-frame coords.",
    )
    parser.add_argument(
        "--segment-point",
        default=None,
        help="Prefer segment nearest this point: x,y in process-frame coords.",
    )
    parser.add_argument("--segment-width", type=int, default=384, help="Fixed segmenter input width.")
    parser.add_argument("--segment-height", type=int, default=None, help="Fixed segmenter input height.")
    parser.add_argument("--roi-expand", type=float, default=0.45)
    parser.add_argument("--roi-size", type=int, default=256)
    parser.add_argument(
        "--roi-sam-feeding",
        action="store_true",
        help="Feed only a cropped ROI to SAM3 instead of the full frame. Uses the current "
        "tracked segment bbox as the ROI, expanded by --roi-sam-expand. This reduces SAM3 "
        "input size and improves inference speed, especially on ROCm.",
    )
    parser.add_argument(
        "--roi-sam-expand",
        type=float,
        default=1.5,
        help="Expansion factor for the ROI crop fed to SAM3 when --roi-sam-feeding is active. "
        "1.0 = tight bbox, 2.0 = double the bbox size.",
    )
    parser.add_argument(
        "--belt-roi",
        default=None,
        help="Conveyor-belt ROI for optical-flow compensation: x,y,w,h in process-frame coords. "
        "When set, median flow inside this ROI is subtracted from hand flow, preventing drift "
        "when the belt itself is moving.",
    )
    parser.add_argument("--belt-pixels-per-meter", type=float, default=100.0, help="Calibration: how many pixels equal 1 meter in the scene.")
    parser.add_argument("--belt-ema-alpha", type=float, default=0.85, help="EMA smoothing factor for belt speed (0=very smooth, 1=no smoothing).")
    parser.add_argument("--belt-min-points", type=int, default=10, help="Minimum tracked points in belt ROI for valid measurement.")
    parser.add_argument("--belt-max-std", type=float, default=5.0, help="Max flow standard deviation in belt ROI (px).")
    parser.add_argument(
        "--belt-auto-roi",
        action="store_true",
        help="Auto-estimate the belt ROI from dominant motion during the first N frames. "
        "Ignores hand masks if available. Mutually exclusive with --belt-roi.",
    )
    parser.add_argument(
        "--keypoints-input",
        choices=["full-frame", "processed-frame", "raw-crop", "masked-crop"],
        default="masked-crop",
    )
    parser.add_argument("--roi-background", choices=["black", "white", "dim", "keep"], default="black")
    parser.add_argument("--web-host", default="0.0.0.0")
    parser.add_argument("--web-port", type=int, default=8765)
    parser.add_argument("--timing-every", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    root = repo_root()
    cache_env = configure_repo_rocm_cache(root)
    torch_info = torch_runtime_info()
    torch_device = normalize_torch_device(args.torch_device)
    torch_dtype = dtype_label(args.torch_dtype, torch_device)
    args.segment_refresh = _default_refresh(args.segmenter, args.segment_refresh)
    prompts = [item.strip() for item in args.segment_prompts.split(",") if item.strip()]
    if len(prompts) > 1 and args.segmenter in {
        "sam3",
        "sam3-video",
        "sam3-lite-text-l",
        "sam3-image",
        "efficientsam3",
    }:
        log.warning("multiple prompts currently cost multiple prompt paths; prefer one prompt for live mode")

    session_dir = ensure_session_dirs(args.save_session)
    recorder = SessionRecorder(session_dir)
    config = load_config(args.config)
    pipeline_config = _with_process_size(config, args.process_width, args.process_height)
    preprocessor = PreprocessingPipeline(pipeline_config, backend=args.preprocess_backend)

    # Warn about mixing OpenCL and SAM ROCm inference
    if args.preprocess_backend == "opencv-opencl" and args.segmenter.startswith(("sam3", "sam3-")):
        log.warning(
            "Mixing OpenCL preprocessing with SAM GPU inference may cause ROCm conflicts. "
            "Use --preprocess-backend opencv-cpu when debugging GPU crashes."
        )

    web_server = None
    web_control = None
    web_publisher = None
    if args.display_mode in {"web", "both"}:
        web_server, web_control = start_web_stream(args.web_host, args.web_port, session_dir)
        web_publisher = AsyncWebPublisher(web_control)
        web_publisher.start()

    startup_panel(
        "streaming pipeline",
        {
            "source": args.source,
            "segmenter": args.segmenter,
            "prompts": ", ".join(prompts) or "-",
            "segment_refresh": args.segment_refresh,
            "segment_width": args.segment_width,
            "torch_device": torch_device,
            "torch_dtype": torch_dtype,
            "torch_compile": args.torch_compile,
            "torch": torch_info.torch_version or torch_info.error,
            "hip": torch_info.hip_version,
            "gpu": torch_info.device_name,
            "gcn_arch": torch_info.gcn_arch,
            "realtime": args.realtime,
            "playback_rate": args.playback_rate,
            "web": f"http://{args.web_host}:{args.web_port}/" if web_control else "-",
            "miopen_cache": cache_env["MIOPEN_CUSTOM_CACHE_DIR"],
        },
    )

    capture = AsyncOpenCvCapture(
        args.source,
        queue_size=args.queue_size,
        drop_old=True,
        benchmark_mode=args.benchmark_mode,
        realtime=args.realtime,
        playback_rate=args.playback_rate,
    )
    segment_worker = AsyncSegmentationWorker(
        segmenter_name=args.segmenter,
        config=pipeline_config,
        min_area=args.segment_min_area,
        prompts=prompts,
        sam_model=args.sam3_model,
        provider_names=args.onnx_provider,
        torch_device=torch_device,
        torch_dtype=torch_dtype,
        cache_text_embeds=args.cache_text_embeds,
        fallback_to_cpu=args.sam_fallback_to_cpu,
        top_k=args.segment_top_k,
    )
    tracker = TemporalMaskTracker(
        belt_roi=_parse_rect(args.belt_roi),
    )
    hand_tracker = None if args.no_tracker else HandTracker(args.model, pipeline_config, mode="video")
    # Trackbar tuning UI for OpenCV display mode (mirrors app.py controls).
    opencv_display = args.display_mode in {"opencv", "both"}
    trackbar_ui = TrackbarUI(
        config.get("ui", {}).get("trackbars_name", "tuning"),
        config,
        visible=opencv_display,
    ) if opencv_display else None
    fps = FpsMeter()
    profiler = StageProfiler()
    paused = False
    prev_paused = False
    stop_requested = False
    last_pipeline_frame: PipelineFrame | None = None
    last_visual: np.ndarray | None = None
    active_segmentation: SegmentationResult | None = None
    last_segment_result_frame = -1
    last_sam_error: str | None = None
    tracking_lost_frames = 0  # consecutive frames where temporal tracking failed

    capture.start()
    segment_worker.start()

    # Belt speed estimation (conveyor belt optical flow).
    capture_fps = float(capture._capture.get(cv2.CAP_PROP_FPS) or 30.0) if capture._capture else 30.0
    belt_roi_manual = _parse_rect(args.belt_roi)
    belt_auto_estimator: BeltRoiAutoEstimator | None = None
    if args.belt_auto_roi and belt_roi_manual is None:
        belt_auto_estimator = BeltRoiAutoEstimator(warmup_frames=15)
        log.info("belt auto-ROI: collecting warmup frames ...")

    belt_estimator = BeltMotionEstimator(
        belt_roi=belt_roi_manual,
        pixels_per_meter=args.belt_pixels_per_meter,
        fps=capture_fps,
        ema_alpha=args.belt_ema_alpha,
        min_points=args.belt_min_points,
        max_flow_std=args.belt_max_std,
        playback_rate=args.playback_rate,
    )
    prev_belt_gray: np.ndarray | None = None

    # Frame stepping state
    step_request = 0  # -1 = back, 0 = none, +1 = forward
    frame_buffer = FrameBuffer(maxlen=args.frame_buffer_size or (
        30 if args.segmenter.startswith(("sam3", "sam3-")) else 200
    ))

    try:
        while not stop_requested:
            if web_control is not None:
                config, pipeline_config, preprocessor, paused, stop_requested, web_step = _handle_web_commands(
                    web_control,
                    config,
                    pipeline_config,
                    preprocessor,
                    args,
                    recorder,
                    last_pipeline_frame,
                    last_visual,
                    paused,
                    stop_requested,
                )
                if web_step != 0:
                    step_request = web_step

            # ── Centralised pause/resume ───────────────────────────────────
            # Detect pause-state transition and sync the capture decoder.
            # This covers ALL pause paths: web commands, keyboard, step mode.
            if paused != prev_paused:
                if paused:
                    capture.pause()
                else:
                    capture.resume()
                prev_paused = paused

            # ── Frame acquisition ──────────────────────────────────────────
            # Three modes: play, paused-idle, paused+step
            frame_packet = None
            _stepped = False
            if paused and step_request != 0:
                target_id = last_pipeline_frame.frame_id + step_request if last_pipeline_frame else 0
                # Try buffer first
                buffered = frame_buffer.get(target_id)
                if buffered is not None:
                    pipeline_frame = buffered
                    last_pipeline_frame = pipeline_frame
                    step_request = 0
                    _stepped = True
                    # Run segmentation for the stepped frame.
                    # For GPU backends: route through the worker (one model instance).
                    # For hsv-glove: run sync (no GPU model, instant).
                    if args.segmenter == "hsv-glove":
                        segmentation = _step_segmentation_hsv(pipeline_frame, args, pipeline_config)
                    elif segment_worker.segmenter_name != "none":
                        blocking_result = segment_worker.run_blocking(
                            _build_segmentation_job(pipeline_frame, args, active_segmentation)
                        )
                        segmentation = blocking_result.segmentation if blocking_result else None
                    else:
                        segmentation = None
                    if segmentation is not None:
                        active_segmentation = tracker.refresh(pipeline_frame.processed_bgr, segmentation)
                        tracking_lost_frames = 0
                else:
                    log.warning("frame %s not in buffer (buffer size %s)", target_id, len(frame_buffer._frames))
                    step_request = 0
                    continue
            elif paused:
                frame_packet = None
            else:
                frame_packet = capture.read(timeout=0.05)

            if frame_packet is None and not _stepped:
                if capture.eof:
                    break
                _publish_idle(web_publisher, last_visual, paused)
                paused, key_step = _handle_opencv_keys(args, paused)
                if key_step != 0:
                    step_request = key_step
                continue

            with profiler.stage("preprocess"):
                if not _stepped:
                    current_config = trackbar_ui.read_config() if trackbar_ui else pipeline_config
                    if trackbar_ui and current_config is not pipeline_config:
                        pipeline_config = current_config
                        preprocessor = PreprocessingPipeline(pipeline_config, backend=args.preprocess_backend)
                        web_control.push_config(current_config) if web_control else None
                    if trackbar_ui:
                        trackbar_ui.render_labels(current_config)
                    pipeline_frame = _preprocess_frame(frame_packet, preprocessor, pipeline_config, args)
                    frame_buffer.push(pipeline_frame)
                last_pipeline_frame = pipeline_frame

            # ── Belt speed estimation ────────────────────────────────────
            curr_belt_gray = cv2.cvtColor(pipeline_frame.processed_bgr, cv2.COLOR_BGR2GRAY)
            belt_motion: BeltMotion | None = None

            # Auto-ROI warmup: feed frames to estimator, excluding hand masks.
            if belt_auto_estimator is not None and not belt_auto_estimator.ready:
                hand_mask = _combined_mask(active_segmentation, curr_belt_gray.shape[:2]) if active_segmentation else None
                belt_auto_estimator.update(curr_belt_gray, ignore_mask=hand_mask)
                if belt_auto_estimator.ready:
                    auto_roi = belt_auto_estimator.roi
                    if auto_roi is not None:
                        belt_estimator.belt_roi = auto_roi
                        log.info("belt auto-ROI ready: %s", auto_roi)
                    else:
                        log.warning("belt auto-ROI failed; belt compensation disabled")

            if prev_belt_gray is not None and belt_estimator.belt_roi is not None:
                belt_motion = belt_estimator.update(prev_belt_gray, curr_belt_gray)
            prev_belt_gray = curr_belt_gray

            if not _stepped:
                seg_result = segment_worker.result_nowait()
                if seg_result is not None:
                    profiler.add("segment_infer", seg_result.infer_ms)
                    if seg_result.segmentation is not None and seg_result.segmentation.segments:
                        active_segmentation = tracker.refresh(
                            pipeline_frame.processed_bgr,
                            _limit_segments(seg_result.segmentation, args.segment_top_k),
                        )
                        last_segment_result_frame = seg_result.frame_id
                        tracking_lost_frames = 0
                    elif seg_result.error:
                        last_sam_error = seg_result.error

                with profiler.stage("segment_submit_track"):
                    if _should_submit_segmentation(args, pipeline_frame.frame_id, segment_worker, active_segmentation):
                        seg_job = _build_segmentation_job(pipeline_frame, args, active_segmentation)
                        segment_worker.submit(seg_job)
                    if args.segmenter == "none":
                        active_segmentation = None
                    elif args.segment_mode == "every-frame":
                        pass
                    elif active_segmentation is not None and not segment_worker.busy:
                        tracked = tracker.track(pipeline_frame.processed_bgr)
                        if tracked is not None:
                            active_segmentation = _limit_segments(tracked, args.segment_top_k)
                            tracking_lost_frames = 0
                        else:
                            # Tracker dropped all segments (all coasted past max).
                            tracking_lost_frames += 1

            with profiler.stage("roi_keypoints"):
                selected = _select_segment(active_segmentation, args)
                # ROI is extracted from the fully preprocessed frame (hue shift,
                # contrast, gamma) because MediaPipe detects best on skin-like
                # recolored glove pixels.
                roi_crop = (
                    extract_roi(
                        pipeline_frame.processed_bgr,
                        selected,
                        args.roi_expand,
                        args.roi_size,
                        args.roi_background,
                    )
                    if selected is not None
                    else None
                )
                keypoint_result = _run_keypoints(hand_tracker, pipeline_frame, roi_crop, args)

            with profiler.stage("visualize"):
                visual = _visualize(
                    pipeline_frame,
                    active_segmentation,
                    roi_crop,
                    keypoint_result,
                    args,
                    fps.tick(),
                    paused,
                    last_segment_result_frame,
                    last_sam_error,
                    tracking_lost_frames=tracking_lost_frames,
                    belt_motion=belt_motion,
                    belt_estimator=belt_estimator,
                )
                last_visual = visual

            status = {
                "frame_id": pipeline_frame.frame_id,
                "timestamp_ms": pipeline_frame.timestamp_ms,
                "pipeline_fps": fps.fps,
                "fps": fps.fps,
                "paused": paused,
                "segmenter": args.segmenter,
                "segment_worker_busy": segment_worker.busy,
                "segments": len(active_segmentation.segments) if active_segmentation else 0,
                "last_segment_result_frame": last_segment_result_frame,
                "last_sam_error": last_sam_error,
                "tracking_lost": tracking_lost_frames > 0,
                "tracking_lost_frames": tracking_lost_frames,
                "roi_sam_feeding": args.roi_sam_feeding,
                "keypoints": summarize_result(keypoint_result) if keypoint_result is not None else {},
                "belt_speed_m_s": belt_motion.speed_m_s if belt_motion else 0.0,
                "belt_confidence": belt_motion.confidence if belt_motion else 0.0,
                "belt_auto_roi": args.belt_auto_roi,
                "belt_roi": list(belt_estimator.belt_roi) if belt_estimator.belt_roi else None,
            }
            if web_publisher is not None:
                with profiler.stage("web_enqueue"):
                    web_publisher.submit(visual, status, pipeline_config)
            if args.display_mode in {"opencv", "both"}:
                with profiler.stage("opencv_display"):
                    cv2.imshow("glove-handtracking-stream", visual)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        stop_requested = True
                    elif key == ord(" "):
                        paused = not paused
                    elif key == 81:  # left arrow
                        paused = True
                        step_request = -1
                    elif key == 83:  # right arrow
                        paused = True
                        step_request = 1

            if args.timing_every > 0 and pipeline_frame.frame_id % args.timing_every == 0:
                decode_stats = capture.stats()
                timing_table(
                    f"timings frame={pipeline_frame.frame_id}",
                    {
                        **profiler.averages(),
                        "decode_dropped": decode_stats.dropped,
                        "segment_jobs_done": segment_worker.completed_jobs,
                        "segment_jobs_dropped": segment_worker.dropped_jobs,
                    },
                )
    finally:
        capture.stop()
        segment_worker.stop()
        if hand_tracker is not None:
            hand_tracker.close()
        if web_publisher is not None:
            web_publisher.stop()
        if web_server is not None:
            web_server.shutdown()
        cv2.destroyAllWindows()


def _default_refresh(segmenter: str, value: int | None) -> int:
    if value is not None:
        return max(1, value)
    return {
        "none": 1,
        "hsv-glove": 1,
        "sam3": 90,
        "sam3-video": 90,
        "sam3-lite-text-l": 60,
        "sam3-image": 60,
        "efficientsam3": 120,
    }.get(segmenter, 60)


def _with_process_size(config: dict[str, Any], width: int | None, height: int | None) -> dict[str, Any]:
    patch: dict[str, Any] = {"preprocessing": {"resize": {}}}
    if width is not None:
        patch["preprocessing"]["resize"]["width"] = width
    if height is not None:
        patch["preprocessing"]["resize"]["height"] = height
    return deep_merge(config, patch)


def _preprocess_frame(
    frame: FramePacket,
    preprocessor: PreprocessingPipeline,
    config: dict[str, Any],
    args: argparse.Namespace,
) -> PipelineFrame:
    process_bgr = _resize_to(frame.bgr, args.process_width, args.process_height)
    processed = preprocessor.apply(process_bgr)
    return PipelineFrame(
        frame_id=frame.frame_id,
        timestamp_ms=frame.timestamp_ms,
        raw_bgr=frame.bgr,
        process_bgr=process_bgr,
        processed_bgr=processed.image,
        preprocess_mask=processed.mask,
        profile=config.get("preprocessing", config),
    )


def _resize_to(image: np.ndarray, width: int | None, height: int | None) -> np.ndarray:
    if width is None and height is None:
        return image
    source_h, source_w = image.shape[:2]
    if width is None:
        width = int(source_w * (height / source_h))
    if height is None:
        height = int(source_h * (width / source_w))
    if width == source_w and height == source_h:
        return image
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def _build_segmentation_job(
    frame: PipelineFrame,
    args: argparse.Namespace,
    active_segmentation: SegmentationResult | None = None,
) -> SegmentationJob:
    """Build a segmentation job, optionally cropping to an ROI for efficiency.

    When ``--roi-sam-feeding`` is active and an active segmentation (tracked
    mask) exists, the frame is cropped to the segment's expanded bounding box
    before being sent to the segmenter.  The resulting masks are remapped back
    to full-frame coordinates in the worker via ``roi_offset_*``.

    Scale factors:
    - ROI feeding active: scale = crop / segmenter_input (masks/bboxes are
      first mapped from segmenter coords to crop coords, then offset)
    - No ROI feeding: scale = full_frame / segmenter_input (existing behavior)
    """
    image = frame.process_bgr if args.segment_source == "process" else frame.processed_bgr
    source_h, source_w = image.shape[:2]

    roi_offset_x = 0
    roi_offset_y = 0
    roi_output_shape = None
    crop_image = image

    # ROI-based SAM feeding: crop frame to expanded segment bbox.
    # Skip if all segments are stale (negative confidence = tracking lost).
    fresh_segments = [
        s for s in (active_segmentation.segments if active_segmentation else [])
        if s.confidence >= 0
    ]
    if args.roi_sam_feeding and fresh_segments:
        # Use the highest-confidence fresh segment for cropping.
        best_seg = max(fresh_segments, key=lambda s: s.confidence * max(1, s.area))
        bx, by, bw, bh = best_seg.bbox
        # Expand the crop region.
        expand = max(1.0, args.roi_sam_expand)
        pad_x = int(bw * (expand - 1.0) / 2)
        pad_y = int(bh * (expand - 1.0) / 2)
        cx1 = max(0, bx - pad_x)
        cy1 = max(0, by - pad_y)
        cx2 = min(source_w, bx + bw + pad_x)
        cy2 = min(source_h, by + bh + pad_y)
        # Ensure minimum crop size.
        crop_w = max(64, cx2 - cx1)
        crop_h = max(64, cy2 - cy1)
        crop_image = image[cy1 : cy1 + crop_h, cx1 : cx1 + crop_w]
        roi_offset_x = cx1
        roi_offset_y = cy1
        roi_output_shape = (crop_h, crop_w)

    seg_w = args.segment_width or crop_image.shape[1]
    seg_h = args.segment_height or int(crop_image.shape[0] * (seg_w / max(1, crop_image.shape[1])))
    if seg_w != crop_image.shape[1] or seg_h != crop_image.shape[0]:
        segment_image = cv2.resize(crop_image, (seg_w, seg_h), interpolation=cv2.INTER_AREA)
    else:
        segment_image = crop_image

    if roi_output_shape is not None:
        # ROI feeding: scale from segmenter coords -> crop coords.
        scale_x = crop_image.shape[1] / max(1, segment_image.shape[1])
        scale_y = crop_image.shape[0] / max(1, segment_image.shape[0])
    else:
        # Full frame: scale from segmenter coords -> full-frame coords.
        scale_x = source_w / max(1, segment_image.shape[1])
        scale_y = source_h / max(1, segment_image.shape[0])

    return SegmentationJob(
        frame_id=frame.frame_id,
        timestamp_ms=frame.timestamp_ms,
        image_bgr=segment_image,
        output_shape=(source_h, source_w),
        scale_x=scale_x,
        scale_y=scale_y,
        roi_offset_x=roi_offset_x,
        roi_offset_y=roi_offset_y,
        roi_output_shape=roi_output_shape,
    )


def _should_submit_segmentation(
    args: argparse.Namespace,
    frame_id: int,
    worker: AsyncSegmentationWorker,
    current: SegmentationResult | None,
) -> bool:
    if args.segmenter == "none" or worker.busy:
        return False
    if args.force_segmentation or args.segment_mode == "every-frame":
        return True
    if current is None:
        return True
    # Force re-segmentation if all segments are coasting (optical flow lost).
    if current.segments and all(s.track_status == "coasting" for s in current.segments):
        return True
    return frame_id % args.segment_refresh == 0


def _limit_segments(segmentation: SegmentationResult | None, top_k: int) -> SegmentationResult | None:
    if segmentation is None:
        return None
    segments = sorted(segmentation.segments, key=lambda item: item.confidence * max(1, item.area), reverse=True)
    if top_k > 0:
        segments = segments[:top_k]
    return SegmentationResult(segments)


# ---------------------------------------------------------------------------
# Bounding-box helpers for segment selection (ported from app.py)
# ---------------------------------------------------------------------------


def _parse_rect(value: str | None) -> tuple[int, int, int, int] | None:
    if not value:
        return None
    parts = [int(p.strip()) for p in value.split(",")]
    if len(parts) != 4:
        raise ValueError("--segment-roi must be x,y,w,h (4 comma-separated integers)")
    return tuple(parts[:4])  # type: ignore[return-value]


def _parse_point(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    parts = [int(p.strip()) for p in value.split(",")]
    if len(parts) != 2:
        raise ValueError("--segment-point must be x,y (2 comma-separated integers)")
    return (parts[0], parts[1])


def _bbox_intersects(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def _intersection_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    return max(0, x2 - x1) * max(0, y2 - y1)


def _center_distance(bbox: tuple[int, int, int, int], point: tuple[int, int]) -> float:
    cx = bbox[0] + bbox[2] / 2
    cy = bbox[1] + bbox[3] / 2
    return (cx - point[0]) ** 2 + (cy - point[1]) ** 2


def _bbox_center(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    return (bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2)


# ---------------------------------------------------------------------------
# Segment selection, keypoints, visualization, web commands
# ---------------------------------------------------------------------------


def _select_segment(segmentation: SegmentationResult | None, args: argparse.Namespace) -> Segment | None:
    if not segmentation or not segmentation.segments:
        return None
    if args.segmenter == "none":
        return None
    # Filter out stale (negative confidence) and coasting segments.
    # Coasting segments are held bboxes where optical flow failed; they
    # should not be used for MediaPipe ROI because the hand may have moved.
    usable = [
        s for s in segmentation.segments
        if s.confidence >= 0 and s.track_status != "coasting"
    ]
    if not usable:
        return None
    roi = _parse_rect(args.segment_roi)
    point = _parse_point(args.segment_point)
    mode = args.segment_select
    candidates = list(usable)
    if roi is not None:
        candidates = [s for s in candidates if _bbox_intersects(s.bbox, roi)]
        if not candidates:
            candidates = list(usable)
    if mode == "largest-in-roi" and roi is not None:
        return max(candidates, key=lambda s: _intersection_area(s.bbox, roi)) if candidates else None
    if mode == "nearest-point" or point is not None:
        target = point or (usable[0].bbox[0] + 100, usable[0].bbox[1] + 100)
        return min(candidates, key=lambda s: _center_distance(s.bbox, target)) if candidates else None
    if mode == "lower-half":
        return max(candidates, key=lambda s: (_bbox_center(s.bbox)[1], s.area)) if candidates else None
    if mode == "right-half":
        return max(candidates, key=lambda s: (_bbox_center(s.bbox)[0], s.area)) if candidates else None
    if mode == "left-half":
        return max(candidates, key=lambda s: (-_bbox_center(s.bbox)[0], s.area)) if candidates else None
    return max(candidates, key=lambda s: s.confidence * max(1, s.area)) if candidates else None


def _run_keypoints(
    hand_tracker: HandTracker | None,
    frame: PipelineFrame,
    roi_crop,
    args: argparse.Namespace,
):
    if hand_tracker is None:
        return None
    if args.keypoints_input == "masked-crop":
        return hand_tracker.detect(roi_crop.masked_image, int(frame.timestamp_ms)) if roi_crop is not None else None
    if args.keypoints_input == "raw-crop":
        return hand_tracker.detect(roi_crop.image, int(frame.timestamp_ms)) if roi_crop is not None else None
    if args.keypoints_input in ("full-frame", "processed-frame"):
        return hand_tracker.detect(frame.processed_bgr, int(frame.timestamp_ms))
    return hand_tracker.detect(frame.processed_bgr, int(frame.timestamp_ms))


def _visualize(
    frame: PipelineFrame,
    segmentation: SegmentationResult | None,
    roi_crop,
    keypoint_result,
    args: argparse.Namespace,
    fps: float,
    paused: bool,
    last_segment_result_frame: int,
    last_sam_error: str | None,
    tracking_lost_frames: int = 0,
    belt_motion: BeltMotion | None = None,
    belt_estimator: BeltMotionEstimator | None = None,
) -> np.ndarray:
    view = frame.processed_bgr.copy()

    # Draw belt ROI rectangle in yellow if defined.
    # Prefer the estimator's current ROI (may be auto-estimated).
    belt_roi = belt_estimator.belt_roi if belt_estimator.belt_roi is not None else _parse_rect(args.belt_roi)
    if belt_roi is not None:
        bx, by, bw, bh = belt_roi
        roi_label = "BELT AUTO" if args.belt_auto_roi and belt_estimator.belt_roi is not None else "BELT"
        cv2.rectangle(view, (bx, by), (bx + bw, by + bh), (0, 255, 255), 1)
        cv2.putText(
            view,
            roi_label,
            (bx, max(24, by - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Determine whether *all* remaining segments are coasting (no observed/tracked).
    all_coasting = (
        segmentation is not None
        and segmentation.segments != []
        and all(s.track_status == "coasting" for s in segmentation.segments)
    )

    if segmentation is not None:
        combined = _combined_mask(segmentation, view.shape[:2])
        view = overlay_mask(view, combined, 35, enabled=True)
        for segment in segmentation.segments:
            x, y, w, h = segment.bbox
            status = segment.track_status
            # Colour-code by track lifecycle state.
            if status == "observed":
                box_color = (40, 220, 255)    # cyan
                label_color = (40, 220, 255)
                thickness = 2
            elif status == "tracked":
                box_color = (0, 255, 128)     # green
                label_color = (0, 255, 128)
                thickness = 2
            elif status == "coasting":
                box_color = (80, 80, 180)     # dim purple
                label_color = (120, 120, 200)
                thickness = 1
            else:
                box_color = (80, 80, 180)
                label_color = (120, 120, 200)
                thickness = 1

            confidence = abs(segment.confidence)
            label = f"[{status[:3].upper()}] {segment.label} {confidence:.2f}"
            cv2.rectangle(view, (x, y), (x + w, y + h), box_color, thickness)
            cv2.putText(
                view,
                label,
                (x, max(24, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                label_color,
                2,
                cv2.LINE_AA,
            )
    if segmentation is not None and not segmentation.segments:
        cv2.putText(
            view,
            "SEGMENTATION EMPTY",
            (30, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    if all_coasting:
        cv2.putText(
            view,
            "TRACKING LOST (all coasting)",
            (30, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            3,
            cv2.LINE_AA,
        )
    if keypoint_result is not None:
        if roi_crop is not None and args.keypoints_input in {"raw-crop", "masked-crop"}:
            view = _draw_roi_landmarks(view, keypoint_result, roi_crop)
        else:
            view = draw_landmarks(view, keypoint_result)
    seg_count = len(segmentation.segments) if segmentation else 0
    status_parts = [f"frame: {frame.frame_id}", f"pipeline fps: {fps:.1f}"]
    if paused:
        status_parts.append("PAUSED")
    lines = [
        "  ".join(status_parts),
        f"segments: {seg_count}  keyframe: {last_segment_result_frame}  lost: {tracking_lost_frames}",
        "space pause/resume  q/esc quit",
    ]
    if belt_motion is not None:
        lines.append(
            f"belt: {belt_motion.speed_m_s:.2f} m/s (conf={belt_motion.confidence:.2f})"
        )
    if last_sam_error:
        lines.append(f"segment error: {last_sam_error[:100]}")
    view = put_status(view, lines)
    view = _append_roi_inset(view, roi_crop, keypoint_result, args)
    return fit_width(view, args.display_width)


def _draw_roi_landmarks(image: np.ndarray, result, roi_crop) -> np.ndarray:
    output = image.copy()
    for landmarks in getattr(result, "hand_landmarks", None) or []:
        points = [(int(x), int(y)) for x, y in map_normalized_landmarks_to_frame(landmarks, roi_crop)]
        for start, end in _HAND_CONNECTIONS:
            if start < len(points) and end < len(points):
                cv2.line(output, points[start], points[end], (255, 180, 0), 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(output, point, 4, (0, 255, 80), -1, cv2.LINE_AA)
    return output


def _append_roi_inset(image: np.ndarray, roi_crop, keypoint_result, args: argparse.Namespace) -> np.ndarray:
    pane_width = max(240, min(max(1, args.roi_size), image.shape[1] // 3))
    pad = np.zeros((image.shape[0], pane_width, 3), dtype=np.uint8)
    if roi_crop is None:
        cv2.putText(
            pad,
            "no segment",
            (18, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (180, 180, 180),
            2,
            cv2.LINE_AA,
        )
        return np.hstack([image, pad])

    roi_view = roi_crop.masked_image if args.keypoints_input == "masked-crop" else roi_crop.image
    roi_view = draw_landmarks(roi_view, keypoint_result) if keypoint_result is not None else roi_view.copy()
    roi_view = _fit_box(roi_view, pane_width, image.shape[0])
    y = max(0, (pad.shape[0] - roi_view.shape[0]) // 2)
    x = max(0, (pad.shape[1] - roi_view.shape[1]) // 2)
    pad[y : y + roi_view.shape[0], x : x + roi_view.shape[1]] = roi_view
    return np.hstack([image, pad])


def _fit_box(image: np.ndarray, max_width: int, max_height: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height)
    if abs(scale - 1.0) < 1e-9:
        return image
    return cv2.resize(
        image,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def _combined_mask(segmentation: SegmentationResult, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for segment in segmentation.segments:
        segment_mask = segment.mask
        if segment_mask.shape[:2] != shape:
            segment_mask = cv2.resize(segment_mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = cv2.bitwise_or(mask, segment_mask)
    return mask


def _step_segmentation_hsv(
    frame: PipelineFrame,
    args: argparse.Namespace,
    config: dict[str, Any],
) -> SegmentationResult | None:
    """Run synchronous HSV segmentation for a stepped frame (no GPU model)."""
    from glove_handtracking.segmentation.hsv_segmenter import HsvGloveSegmenter

    seg = HsvGloveSegmenter(config=config, min_area=args.segment_min_area)
    return seg.segment(frame.processed_bgr)


def _handle_web_commands(
    web_control,
    config: dict[str, Any],
    pipeline_config: dict[str, Any],
    preprocessor: PreprocessingPipeline,
    args: argparse.Namespace,
    recorder: SessionRecorder,
    last_pipeline_frame: PipelineFrame | None,
    last_visual: np.ndarray | None,
    paused: bool,
    stop_requested: bool,
):
    patch = web_control.consume_config_patch()
    if patch:
        config = deep_merge(config, patch)
        pipeline_config = _with_process_size(config, args.process_width, args.process_height)
        preprocessor = PreprocessingPipeline(pipeline_config, backend=args.preprocess_backend)
    step_req = 0
    for command in web_control.consume_commands():
        action = command.get("action")
        if action == "pause":
            paused = True
        elif action == "resume":
            paused = False
        elif action == "toggle_pause":
            paused = not paused
        elif action == "stop":
            stop_requested = True
        elif action == "step_forward":
            paused = True
            step_req = 1
        elif action == "step_backward":
            paused = True
            step_req = -1
        elif action == "save_profile" and recorder.session_dir is not None:
            save_yaml(recorder.session_dir / "profile_stream.yaml", pipeline_config)
        elif action == "save_failure" and recorder.enabled and last_pipeline_frame is not None:
            recorder.record_failure(
                last_pipeline_frame.frame_id,
                last_pipeline_frame.timestamp_ms,
                last_pipeline_frame.raw_bgr,
                last_visual if last_visual is not None else last_pipeline_frame.processed_bgr,
                last_pipeline_frame.profile,
                {},
                {},
                note="web command",
            )
    return config, pipeline_config, preprocessor, paused, stop_requested, step_req


def _publish_idle(web_publisher: AsyncWebPublisher | None, last_visual: np.ndarray | None, paused: bool) -> None:
    if web_publisher is not None and last_visual is not None:
        web_publisher.submit(last_visual, {"paused": paused, "idle": True}, {})
    time.sleep(0.005)


def _handle_opencv_keys(args: argparse.Namespace, paused: bool) -> tuple[bool, int]:
    """Returns (paused, step_request)."""
    if args.display_mode not in {"opencv", "both"}:
        return paused, 0
    key = cv2.waitKey(1) & 0xFF
    if key == ord(" "):
        return not paused, 0
    if key == 81:  # left arrow
        return True, -1
    if key == 83:  # right arrow
        return True, 1
    return paused, 0


# ---------------------------------------------------------------------------
# Main guard — must be the very last line
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
