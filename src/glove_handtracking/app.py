from __future__ import annotations

# ruff: noqa: E402

import argparse
import time
from contextlib import contextmanager
from pathlib import Path

from glove_handtracking.runtime_env import configure_runtime_environment

configure_runtime_environment()

import cv2

from glove_handtracking.backends.mediapipe_backend import MediaPipeLandmarkTracker
from glove_handtracking.capture import VideoSource, ensure_session_dirs
from glove_handtracking.config import deep_merge, load_config, save_yaml
from glove_handtracking.metrics import FpsMeter, summarize_result
from glove_handtracking.preprocessing import PreprocessingPipeline
from glove_handtracking.recording import SessionRecorder
from glove_handtracking.segmentation import create_segmenter
from glove_handtracking.segmentation.hsv_segmenter import segments_from_mask
from glove_handtracking.segmentation.models import SegmentationResult
from glove_handtracking.segmentation.roi import extract_roi
from glove_handtracking.segmentation.tracking import TemporalMaskTracker
from glove_handtracking.ui_trackbars import TrackbarUI
from glove_handtracking.visualization import (
    draw_landmarks,
    fit_width,
    overlay_mask,
    put_status,
    side_by_side,
)
from glove_handtracking.web_stream import start_web_stream


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live glove hand-tracking diagnostics.")
    parser.add_argument("--source", default="0", help="Camera index or video path.")
    parser.add_argument("--model", default="models/hand_landmarker.task", help="MediaPipe task model.")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML tuning profile.")
    parser.add_argument("--save-session", default=None, help="Directory for failure frames and profiles.")
    parser.add_argument("--no-tracker", action="store_true", help="Run preprocessing UI without MediaPipe.")
    parser.add_argument(
        "--processed-only",
        action="store_true",
        help="Only run MediaPipe on the processed frame. Faster for tuning.",
    )
    parser.add_argument(
        "--process-width",
        type=int,
        default=None,
        help="Resize processed frame to this width before preprocessing/tracking.",
    )
    parser.add_argument(
        "--process-height",
        type=int,
        default=None,
        help="Resize processed frame to this height before preprocessing/tracking.",
    )
    parser.add_argument(
        "--display-width",
        type=int,
        default=1800,
        help="Maximum displayed composite width. Use 0 to disable resizing.",
    )
    parser.add_argument(
        "--preprocess-backend",
        choices=["opencv-cpu", "opencv-opencl"],
        default="opencv-cpu",
        help="Preprocessing backend. OpenCL uses OpenCV Transparent API where supported.",
    )
    parser.add_argument(
        "--backend",
        choices=["mediapipe"],
        default="mediapipe",
        help="Landmark backend. MediaPipe remains the CPU baseline.",
    )
    parser.add_argument(
        "--detector-backend",
        choices=["none", "onnx"],
        default="none",
        help="Future detector backend hook. ONNX is scaffolded but not enabled yet.",
    )
    parser.add_argument(
        "--onnx-provider",
        action="append",
        default=[],
        help="Future ONNX Runtime execution provider preference. For SAM backends use --torch-device.",
    )
    parser.add_argument(
        "--torch-device",
        choices=["auto", "cpu", "cuda", "rocm"],
        default="auto",
        help="PyTorch device for SAM-family segmenters.",
    )
    parser.add_argument(
        "--torch-dtype",
        choices=["auto", "fp32", "bf16", "fp16"],
        default="auto",
        help="PyTorch dtype for SAM-family segmenters.",
    )
    parser.add_argument(
        "--gpu-sync-timing",
        action="store_true",
        help="Synchronize GPU around segmentation for accurate timing. Slower/stuttery.",
    )
    parser.add_argument(
        "--torch-compile",
        choices=["none", "default", "reduce-overhead"],
        default="none",
        help="Torch compile mode for SAM-family segmenters; reserved for fixed-shape backends.",
    )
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
        help="Segmentation backend before keypoint tracking.",
    )
    parser.add_argument(
        "--segment-prompts",
        default="blue glove",
        help="Comma-separated prompt text for promptable segmenters.",
    )
    parser.add_argument(
        "--sam3-model",
        default=None,
        help="Path to a local HF model directory or repo cache for the selected SAM3-family segmenter.",
    )
    parser.add_argument(
        "--cache-text-embeds",
        action="store_true",
        help="Cache prompt text embeddings for Transformers segmenters. Experimental on ROCm.",
    )
    parser.add_argument(
        "--sam-fallback-to-cpu",
        action="store_true",
        help="Allow SAM-family segmenters to fall back to CPU after a ROCm runtime failure.",
    )
    parser.add_argument("--segment-min-area", type=int, default=700, help="Minimum segment area.")
    parser.add_argument("--segment-top-k", type=int, default=3, help="Keep at most K segments.")
    parser.add_argument(
        "--segment-refresh",
        type=int,
        default=None,
        help="Run the segmenter every N frames. Defaults depend on the segmenter backend.",
    )
    parser.add_argument(
        "--no-segment-tracking",
        action="store_true",
        help="Disable temporal mask tracking and run segmentation on each refresh frame only.",
    )
    parser.add_argument(
        "--segment-width",
        type=int,
        default=None,
        help="Resize segmentation input to this width before masking/SAM. Results are mapped back.",
    )
    parser.add_argument(
        "--segment-height",
        type=int,
        default=None,
        help="Resize segmentation input to this height before masking/SAM. Results are mapped back.",
    )
    parser.add_argument(
        "--segment-select",
        choices=["largest", "largest-in-roi", "nearest-point", "lower-half", "right-half", "left-half"],
        default="largest",
        help="How to choose the segment used for ROI/keypoints.",
    )
    parser.add_argument(
        "--segment-roi",
        default=None,
        help="Restrict segment selection to x,y,w,h in processed-frame coordinates.",
    )
    parser.add_argument(
        "--segment-point",
        default=None,
        help="Prefer segment nearest x,y in processed-frame coordinates.",
    )
    parser.add_argument("--roi-expand", type=float, default=0.35, help="ROI bbox expansion ratio.")
    parser.add_argument("--roi-size", type=int, default=384, help="Max ROI crop side before keypoints.")
    parser.add_argument(
        "--keypoints-input",
        choices=["full-frame", "processed-frame", "raw-crop", "masked-crop"],
        default="processed-frame",
        help="Input image passed to MediaPipe.",
    )
    parser.add_argument(
        "--roi-background",
        choices=["black", "white", "dim", "keep"],
        default="black",
        help="Background fill outside segment mask for masked-crop mode.",
    )
    parser.add_argument("--web-host", default="0.0.0.0", help="Web stream host.")
    parser.add_argument("--web-port", type=int, default=0, help="Serve MJPEG stream when > 0.")
    parser.add_argument(
        "--display-mode",
        choices=["gui", "web", "both"],
        default="both",
        help="Where to display the live output.",
    )
    parser.add_argument(
        "--timing-every",
        type=int,
        default=30,
        help="Print stage timings every N frames. Use 0 to disable.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        "WARNING: app.py is the legacy synchronous diagnostic app.\n"
        "  For SAM3 / SAM3-video / production pipelines use:\n"
        f"    uv run python -m glove_handtracking.stream_app --source {args.source} "
        f"--segmenter {args.segmenter} ...\n"
    )
    if args.detector_backend != "none":
        raise NotImplementedError(
            "--detector-backend onnx is scaffolded but not implemented yet. "
            "Use --backend mediapipe as the CPU baseline for now."
        )
    if args.display_mode == "web" and args.web_port <= 0:
        raise ValueError("--display-mode web requires --web-port > 0.")
    args.segment_refresh = _resolve_segment_refresh(args.segmenter, args.segment_refresh)
    if args.onnx_provider and args.segmenter in ("sam3", "sam3-lite-text-l", "efficientsam3"):
        print("NOTE: --onnx-provider does not run SAM backends through ONNX Runtime; use --torch-device.")
    if len([prompt for prompt in args.segment_prompts.split(",") if prompt.strip()]) > 1 and args.segmenter in (
        "sam3",
        "sam3-lite-text-l",
        "efficientsam3",
    ):
        print("WARNING: multiple prompts currently run as multiple prompt passes. Use one prompt for speed.")
    config = load_config(args.config)
    if args.process_width is not None:
        config["preprocessing"]["resize"]["width"] = args.process_width
    if args.process_height is not None:
        config["preprocessing"]["resize"]["height"] = args.process_height
    session_dir = ensure_session_dirs(args.save_session)
    segment_roi = _parse_rect(args.segment_roi)
    segment_point = _parse_point(args.segment_point)
    recorder = SessionRecorder(session_dir)
    source = VideoSource(str(args.source))
    gui_display_enabled = args.display_mode in ("gui", "both")
    display_window = config["ui"]["window_name"]
    if gui_display_enabled:
        cv2.namedWindow(display_window, cv2.WINDOW_NORMAL)
    ui = TrackbarUI(config["ui"]["trackbars_name"], config, visible=gui_display_enabled)
    segment_prompts = [prompt.strip() for prompt in args.segment_prompts.split(",") if prompt.strip()]
    segmenter = create_segmenter(
        name=args.segmenter,
        config=config,
        min_area=args.segment_min_area,
        prompts=segment_prompts,
        sam_model=args.sam3_model,
        provider_names=args.onnx_provider,
        torch_device=args.torch_device,
        torch_dtype=args.torch_dtype,
        cache_text_embeds=args.cache_text_embeds,
        fallback_to_cpu=args.sam_fallback_to_cpu,
        top_k=args.segment_top_k,
    )
    uses_stateful_video = getattr(segmenter, "is_stateful_video", False) if segmenter else False
    segment_tracker = None if args.no_segment_tracking or uses_stateful_video else TemporalMaskTracker()
    web_server = None
    web_control = None
    if args.web_port > 0:
        web_server, web_control = start_web_stream(args.web_host, args.web_port, session_dir)
        print(f"Web stream: http://{args.web_host}:{args.web_port}/")
    raw_tracker = (
        None
        if args.no_tracker or args.processed_only
        else MediaPipeLandmarkTracker(args.model, config, mode="video")
    )
    processed_tracker = (
        None if args.no_tracker else MediaPipeLandmarkTracker(args.model, config, mode="video")
    )
    fps = FpsMeter()
    paused = False
    frame = None
    raw_result = None
    segmented_result = None
    preprocessing_pipeline = PreprocessingPipeline(config, backend=args.preprocess_backend)

    try:
        while True:
            timings = FrameTimings()
            if not paused:
                with timings.measure("decode_ms"):
                    frame = source.read()
                if frame is None:
                    break
            elif frame is None:
                key = cv2.waitKey(30) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord(" "):
                    paused = False
                continue

            if web_control:
                patch = web_control.consume_config_patch()
                if patch:
                    ui.set_config(deep_merge(ui.read_config(), patch))

            current_config = ui.read_config()
            with timings.measure("ui_ms"):
                ui.render_labels(current_config)
            with timings.measure("preprocess_ms"):
                preprocessing_pipeline.profile = current_config
                processed = preprocessing_pipeline.apply(frame.image)
            timestamp_ms = int(frame.timestamp_ms)
            with timings.measure("segment_track_ms"):
                segmentation, tracker_refresh = _segment_or_track(
                    args.segmenter,
                    segmenter,
                    segment_tracker,
                    processed.mask,
                    processed.image,
                    frame.frame_id,
                    args,
                    timings,
                )
            roi_crop = None
            keypoint_frame = processed.image
            keypoint_source_image = processed.image
            if segmentation and segmentation.segments:
                with timings.measure("roi_ms"):
                    selection_mode = args.segment_select
                    if args.segmenter == "hsv-glove" and selection_mode == "largest":
                        selection_mode = "lower-half"
                    segmentation = SegmentationResult(
                        segments=_select_segments(
                            segmentation.segments,
                            processed.image.shape,
                            selection_mode,
                            segment_roi,
                            segment_point,
                        )
                    )
                    if segment_tracker and tracker_refresh is not None:
                        segment_tracker.refresh(tracker_refresh[0], tracker_refresh[1])
                    keypoint_segments = segmentation.segments[:1]
                    # Use the natural processed image for keypoints, not the
                    # colorized/cropped version.  The colorized visualisation is
                    # built separately so MediaPipe receives natural-looking input.
                    keypoint_source_image = processed.image
                    roi_crop = extract_roi(
                        keypoint_source_image,
                        keypoint_segments[0],
                        expand=args.roi_expand,
                        output_size=args.roi_size,
                        background=args.roi_background,
                    )
                    if args.keypoints_input == "raw-crop":
                        keypoint_frame = roi_crop.image
                    elif args.keypoints_input == "masked-crop":
                        keypoint_frame = roi_crop.masked_image
                    elif args.keypoints_input == "full-frame":
                        keypoint_frame = frame.image
                    else:
                        keypoint_frame = keypoint_source_image
            elif args.keypoints_input == "full-frame":
                keypoint_frame = frame.image

            if not paused:
                with timings.measure("mediapipe_ms"):
                    raw_result = (
                        raw_tracker.track(frame.image, timestamp_ms=timestamp_ms) if raw_tracker else None
                    )
                    segmented_result = (
                        processed_tracker.track(keypoint_frame, timestamp_ms=timestamp_ms)
                        if processed_tracker
                        else None
                    )
            raw_metrics = summarize_result(raw_result) if raw_result else {"num_hands_detected": 0}
            keypoint_metrics = (
                summarize_result(segmented_result) if segmented_result else {"num_hands_detected": 0}
            )

            with timings.measure("visualize_ms"):
                raw_vis = draw_landmarks(frame.image, raw_result) if raw_result else frame.image.copy()
                processed_vis = _build_processed_view(
                    keypoint_source_image,
                    segmented_result,
                    roi_crop,
                    args.keypoints_input,
                )
                if segmentation and args.keypoints_input == "processed-frame":
                    processed_vis = _draw_segments(processed_vis, segmentation.segments)
                mask_config = current_config["preprocessing"]["mask"]
                alpha = mask_config.get("overlay_alpha_percent", 35)
                overlay_enabled = bool(mask_config.get("overlay_enabled", True))
                processed_vis = overlay_mask(processed_vis, processed.mask, alpha, overlay_enabled)
                fps_value = fps.tick()
                composite = side_by_side(raw_vis, processed_vis)
                composite = fit_width(composite, args.display_width)
                composite = put_status(
                    composite,
                    [
                        f"raw hands: {raw_metrics['num_hands_detected']}   "
                        f"roi/keypoint hands: {keypoint_metrics['num_hands_detected']}   "
                        f"segments: {len(segmentation.segments) if segmentation else 0}   "
                        f"fps: {fps_value:.1f}   frame: {frame.frame_id}",
                        "space pause/resume   q/esc quit   s save profile   f record failure",
                    ],
                )
            with timings.measure("display_ms"):
                if gui_display_enabled:
                    cv2.imshow(display_window, composite)
                if web_control:
                    web_control.publish(
                        composite,
                        status={
                            "paused": paused,
                            "frame_id": frame.frame_id,
                            "timestamp_ms": frame.timestamp_ms,
                            "fps": fps_value,
                            "raw_hands": raw_metrics["num_hands_detected"],
                            "keypoint_hands": keypoint_metrics["num_hands_detected"],
                            "segments": len(segmentation.segments) if segmentation else 0,
                            "source": str(args.source),
                            "segmenter": args.segmenter,
                            "keypoints_input": args.keypoints_input,
                            "segment_select": args.segment_select,
                            "segment_roi": segment_roi,
                            "segment_point": segment_point,
                            "segment_refresh": args.segment_refresh,
                            "segment_top_k": args.segment_top_k,
                        },
                        config=current_config,
                    )
            if args.timing_every > 0 and frame.frame_id % args.timing_every == 0:
                print(_format_timings(frame.frame_id, timings.values))

            should_stop = False
            if web_control:
                for command in web_control.consume_commands():
                    action = command["action"]
                    if action in ("pause", "stop_playback"):
                        paused = True
                    elif action in ("resume", "start"):
                        paused = False
                    elif action == "toggle_pause":
                        paused = not paused
                    elif action == "stop":
                        should_stop = True
                    elif action == "save_profile":
                        profile_path = _profile_path(session_dir)
                        save_yaml(profile_path, current_config)
                        print(f"Saved profile: {profile_path}")
                    elif action == "save_failure":
                        _record_failure(
                            recorder,
                            frame,
                            processed,
                            current_config,
                            raw_metrics,
                            keypoint_metrics,
                        )
                    else:
                        print(f"Ignored unknown web command: {action}")
            if should_stop:
                break

            if gui_display_enabled:
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord(" "):
                    paused = not paused
                if key == ord("s"):
                    profile_path = _profile_path(session_dir)
                    save_yaml(profile_path, current_config)
                    print(f"Saved profile: {profile_path}")
                if key == ord("f"):
                    _record_failure(
                        recorder,
                        frame,
                        processed,
                        current_config,
                        raw_metrics,
                        keypoint_metrics,
                    )
            else:
                time.sleep(0.01)
    finally:
        source.release()
        if raw_tracker:
            raw_tracker.close()
        if processed_tracker:
            processed_tracker.close()
        if web_server:
            web_server.shutdown()
        if gui_display_enabled:
            cv2.destroyAllWindows()


def _profile_path(session_dir: Path | None) -> Path:
    if session_dir is None:
        return Path("tuning_profile.yaml")
    return session_dir / "tuning_profile.yaml"


def _record_failure(recorder, frame, processed, current_config, raw_metrics, keypoint_metrics) -> None:
    metadata_path = recorder.record_failure(
        frame_id=frame.frame_id,
        timestamp_ms=frame.timestamp_ms,
        raw_image=frame.image,
        processed_image=processed.image,
        profile=current_config["preprocessing"],
        raw_metrics=raw_metrics,
        processed_metrics=keypoint_metrics,
    )
    if metadata_path:
        print(f"Recorded failure: {metadata_path}")
    else:
        print("Set --save-session to record failure frames.")


def _build_processed_view(image, result, roi_crop, keypoints_input: str):
    if roi_crop is not None and keypoints_input in ("raw-crop", "masked-crop"):
        view = roi_crop.masked_image if keypoints_input == "masked-crop" else roi_crop.image
        return draw_landmarks(view, result) if result else view.copy()
    return draw_landmarks(image, result) if result else image.copy()


def _draw_segments(image, segments):
    output = image.copy()
    for index, segment in enumerate(segments[:8]):
        x, y, w, h = segment.bbox
        color = (0, 255, 0) if index == 0 else (0, 220, 255)
        thickness = 3 if index == 0 else 2
        cv2.rectangle(output, (x, y), (x + w, y + h), color, thickness)
        cv2.putText(
            output,
            f"{'selected ' if index == 0 else ''}{segment.label} area={segment.area}",
            (x, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return output


def _segment_or_track(segmenter_name, segmenter, tracker, early_mask, image, frame_id: int, args, timings):
    if segmenter_name == "none":
        return None, None
    segment_image, segment_mask, scale_x, scale_y = _resize_for_segmentation(
        image,
        early_mask,
        args.segment_width,
        args.segment_height,
    )

    is_stateful = getattr(segmenter, "is_stateful_video", False) if segmenter else False

    # Stateful video segmenters own temporal tracking internally.
    if is_stateful:
        with timings.measure("segment_ms"):
            _maybe_sync_torch_cuda(args)
            segmentation = _limit_segmentation(
                _segment_frame(segmenter_name, segmenter, segment_mask, segment_image, args),
                args.segment_top_k,
            )
            _maybe_sync_torch_cuda(args)
        return _scale_segmentation(segmentation, image.shape[:2], scale_x, scale_y), (
            segment_image,
            segmentation,
        )

    # Image-style path below (stateless segmenter + optical flow track).
    refresh_every = max(1, int(args.segment_refresh))
    should_refresh = frame_id % refresh_every == 0 or tracker is None
    if should_refresh:
        with timings.measure("segment_ms"):
            _maybe_sync_torch_cuda(args)
            segmentation = _limit_segmentation(
                _segment_frame(segmenter_name, segmenter, segment_mask, segment_image, args),
                args.segment_top_k,
            )
            _maybe_sync_torch_cuda(args)
        return _scale_segmentation(segmentation, image.shape[:2], scale_x, scale_y), (
            segment_image,
            segmentation,
        )
    with timings.measure("track_ms"):
        tracked = tracker.track(segment_image)
    if tracked and tracked.segments:
        return _scale_segmentation(_limit_segmentation(tracked, args.segment_top_k), image.shape[:2], scale_x, scale_y), None
    with timings.measure("segment_ms"):
        _maybe_sync_torch_cuda(args)
        segmentation = _limit_segmentation(
            _segment_frame(segmenter_name, segmenter, segment_mask, segment_image, args),
            args.segment_top_k,
        )
        _maybe_sync_torch_cuda(args)
    return _scale_segmentation(segmentation, image.shape[:2], scale_x, scale_y), (
        segment_image,
        segmentation,
    )


def _segment_frame(segmenter_name, segmenter, early_mask, image, args):
    if segmenter_name == "hsv-glove" and early_mask is not None:
        return SegmentationResult(segments=segments_from_mask(early_mask, args.segment_min_area))
    if segmenter is None:
        return None
    # Stateful video tracker: use initialize()/step() instead of stateless segment()
    if getattr(segmenter, "is_stateful_video", False):
        if segmenter.session is None:
            return segmenter.initialize(image)
        return segmenter.step(image)
    return segmenter.segment(image)


def _resize_for_segmentation(image, mask, target_width, target_height):
    height, width = image.shape[:2]
    if not target_width and not target_height:
        return image, mask, 1.0, 1.0
    if target_width and target_height:
        resized_width, resized_height = target_width, target_height
    elif target_width:
        scale = target_width / width
        resized_width, resized_height = target_width, max(1, int(height * scale))
    else:
        scale = target_height / height
        resized_width, resized_height = max(1, int(width * scale)), target_height
    if resized_width == width and resized_height == height:
        return image, mask, 1.0, 1.0
    resized_image = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    resized_mask = None
    if mask is not None:
        resized_mask = cv2.resize(mask, (resized_width, resized_height), interpolation=cv2.INTER_NEAREST)
    return resized_image, resized_mask, width / resized_width, height / resized_height


def _scale_segmentation(segmentation, output_shape, scale_x: float, scale_y: float):
    if segmentation is None or (abs(scale_x - 1.0) < 1e-9 and abs(scale_y - 1.0) < 1e-9):
        return segmentation
    height, width = output_shape
    scaled_segments = []
    for segment in segmentation.segments:
        mask = cv2.resize(segment.mask, (width, height), interpolation=cv2.INTER_NEAREST)
        x, y, w, h = segment.bbox
        scaled_segments.append(
            type(segment)(
                mask=mask,
                bbox=(
                    int(round(x * scale_x)),
                    int(round(y * scale_y)),
                    max(1, int(round(w * scale_x))),
                    max(1, int(round(h * scale_y))),
                ),
                area=int(mask.sum() // 255),
                confidence=segment.confidence,
                label=segment.label,
            )
        )
    return SegmentationResult(segments=scaled_segments)


def _select_segments(segments, image_shape, mode, roi, point):
    if not segments:
        return []
    height, width = image_shape[:2]
    candidates = list(segments)
    if roi is not None:
        candidates = [segment for segment in candidates if _bbox_intersects(segment.bbox, roi)]
        if not candidates:
            candidates = list(segments)
    if mode == "largest-in-roi" and roi is not None:
        return sorted(candidates, key=lambda segment: _intersection_area(segment.bbox, roi), reverse=True)
    if mode == "nearest-point" or point is not None:
        target = point or (width // 2, height // 2)
        return sorted(candidates, key=lambda segment: _center_distance(segment.bbox, target))
    if mode == "lower-half":
        return sorted(
            candidates,
            key=lambda segment: (_bbox_center(segment.bbox)[1], segment.area),
            reverse=True,
        )
    if mode == "right-half":
        return sorted(
            candidates,
            key=lambda segment: (_bbox_center(segment.bbox)[0], segment.area),
            reverse=True,
        )
    if mode == "left-half":
        return sorted(candidates, key=lambda segment: (_bbox_center(segment.bbox)[0], -segment.area))
    return sorted(candidates, key=lambda segment: segment.area, reverse=True)


def _parse_rect(value):
    if not value:
        return None
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise ValueError("--segment-roi must be formatted as x,y,w,h")
    return tuple(parts)


def _parse_point(value):
    if not value:
        return None
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 2:
        raise ValueError("--segment-point must be formatted as x,y")
    return tuple(parts)


def _bbox_center(bbox):
    x, y, w, h = bbox
    return x + w / 2, y + h / 2


def _center_distance(bbox, point):
    cx, cy = _bbox_center(bbox)
    return (cx - point[0]) ** 2 + (cy - point[1]) ** 2


def _bbox_intersects(a, b):
    return _intersection_area(a, b) > 0


def _intersection_area(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    return max(0, x2 - x1) * max(0, y2 - y1)


class FrameTimings:
    def __init__(self) -> None:
        self.values: dict[str, float] = {}

    @contextmanager
    def measure(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.values[name] = self.values.get(name, 0.0) + (time.perf_counter() - start) * 1000


def _format_timings(frame_id: int, timings: dict[str, float]) -> str:
    order = [
        "decode_ms",
        "ui_ms",
        "preprocess_ms",
        "segment_track_ms",
        "segment_ms",
        "track_ms",
        "roi_ms",
        "mediapipe_ms",
        "visualize_ms",
        "display_ms",
    ]
    parts = [f"{key}={timings[key]:.1f}" for key in order if key in timings]
    return f"timings frame={frame_id} " + " ".join(parts)


def _resolve_segment_refresh(segmenter_name: str, requested: int | None) -> int:
    if requested is not None:
        return max(1, int(requested))
    defaults = {
        "none": 1,
        "hsv-glove": 1,
        "sam3": 1,
        "sam3-video": 1,
        "sam3-lite-text-l": 60,
        "sam3-image": 60,
        "efficientsam3": 60,
    }
    return defaults.get(segmenter_name, 1)


def _limit_segmentation(segmentation, top_k: int):
    if segmentation is None or top_k <= 0:
        return segmentation
    return SegmentationResult(segments=segmentation.segments[:top_k])


def _maybe_sync_torch_cuda(args) -> None:
    if not args.gpu_sync_timing:
        return
    _sync_torch_cuda()


def _sync_torch_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        return


if __name__ == "__main__":
    main()
