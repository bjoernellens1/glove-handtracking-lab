from __future__ import annotations

# ruff: noqa: E402

import argparse
import csv
import json
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any

from glove_handtracking.runtime_env import configure_runtime_environment

configure_runtime_environment()

import cv2

from glove_handtracking.config import deep_merge, load_config, save_yaml
from glove_handtracking.mediapipe_tracker import HandTracker  # noqa: E402
from glove_handtracking.metrics import summarize_result
from glove_handtracking.preprocessing import PreprocessingPipeline

_FRAMES: list[Any] = []
_BASE_CONFIG: dict[str, Any] = {}
_MODEL_PATH = ""
_TIMESTAMPS_MS: list[int] = []
_TRACKER: HandTracker | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parallel preprocessing parameter sweep.")
    parser.add_argument("--source", required=True, help="Video path.")
    parser.add_argument("--model", default="models/hand_landmarker.task", help="MediaPipe task model.")
    parser.add_argument("--config", default="configs/default.yaml", help="Base YAML config.")
    parser.add_argument("--output-dir", default="data/sessions/sweeps", help="Sweep output directory.")
    parser.add_argument("--frame-start", type=int, default=0, help="First frame in the sweep window.")
    parser.add_argument("--frame-end", type=int, default=None, help="Exclusive end frame.")
    parser.add_argument("--frame-count", type=int, default=300, help="Frames per sweep window.")
    parser.add_argument("--time-start-sec", type=float, default=None, help="Sweep start time in seconds.")
    parser.add_argument("--time-end-sec", type=float, default=None, help="Exclusive sweep end time in seconds.")
    parser.add_argument(
        "--random-window",
        action="store_true",
        help="Choose one random comparable window of --frame-count frames.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for window/grid sampling.")
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker processes.")
    parser.add_argument("--num-hands", type=int, default=2, help="Maximum hands for sweep detection.")
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.1,
        help="MediaPipe hand detection threshold used during sweep.",
    )
    parser.add_argument(
        "--min-presence-confidence",
        type=float,
        default=0.1,
        help="MediaPipe hand presence threshold used during sweep.",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.1,
        help="MediaPipe tracking threshold used during sweep.",
    )
    parser.add_argument(
        "--max-combinations",
        type=int,
        default=96,
        help="Maximum grid settings to evaluate. Use 0 for full grid.",
    )
    parser.add_argument("--top-k", type=int, default=20, help="Number of ranked settings to print.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    randomizer = random.Random(args.seed)
    base_config = load_config(args.config)
    apply_sweep_tracker_thresholds(base_config, args)
    window = resolve_window(args, randomizer)
    frames, timestamps_ms, metadata = load_video_window(args.source, window)
    combinations = build_parameter_grid(base_config)
    if args.max_combinations > 0 and len(combinations) > args.max_combinations:
        combinations = randomizer.sample(combinations, args.max_combinations)

    output_dir = make_output_dir(args.output_dir)
    print(f"Loaded {len(frames)} frames into RAM from {args.source}")
    print(
        "Sweep window: "
        f"frames {metadata['frame_start']}..{metadata['frame_end_exclusive'] - 1} "
        f"({metadata['fps']:.3f} fps)"
    )
    print(f"Evaluating {len(combinations)} parameter settings with {args.workers or 'auto'} workers")

    results = run_parallel_sweep(
        frames=frames,
        timestamps_ms=timestamps_ms,
        base_config=base_config,
        model_path=args.model,
        combinations=combinations,
        workers=args.workers,
    )
    detected = [result for result in results if result["total_hands_detected"] > 0]
    detected.sort(
        key=lambda item: (
            item["frames_with_hands"],
            item["total_hands_detected"],
            item["mean_handedness_confidence"],
        ),
        reverse=True,
    )

    write_outputs(output_dir, args, metadata, detected, results)
    print_ranked(detected, args.top_k)
    print(f"Saved sweep outputs to {output_dir}")


def resolve_window(args: argparse.Namespace, randomizer: random.Random) -> dict[str, int]:
    capture = cv2.VideoCapture(args.source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()

    if args.time_start_sec is not None:
        if fps <= 0:
            raise RuntimeError("Cannot use --time-start-sec because video FPS is unavailable.")
        frame_start = int(args.time_start_sec * fps)
        if args.time_end_sec is not None:
            frame_end = int(args.time_end_sec * fps)
        else:
            frame_end = frame_start + args.frame_count
    elif args.random_window:
        max_start = max(0, total_frames - args.frame_count)
        frame_start = randomizer.randint(0, max_start) if max_start > 0 else 0
        frame_end = frame_start + args.frame_count
    else:
        frame_start = args.frame_start
        frame_end = args.frame_end if args.frame_end is not None else frame_start + args.frame_count

    if frame_end <= frame_start:
        raise ValueError("Sweep window is empty. Check frame/time window arguments.")
    if args.frame_count <= 0:
        raise ValueError("--frame-count must be positive.")
    frame_start = max(0, frame_start)
    return {"frame_start": frame_start, "frame_end": frame_end}


def load_video_window(source: str, window: dict[str, int]) -> tuple[list[Any], list[int], dict[str, Any]]:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_period_ms = 1000.0 / fps if fps > 0 else 1.0
    capture.set(cv2.CAP_PROP_POS_FRAMES, window["frame_start"])
    frames, timestamps_ms = _read_window(capture, window, frame_period_ms)
    if not frames and window["frame_start"] > 0:
        capture.release()
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise RuntimeError(f"Could not reopen video source: {source}")
        frames, timestamps_ms = _read_window_sequential(capture, window, frame_period_ms)
    capture.release()
    if not frames:
        raise RuntimeError("No frames loaded for sweep window.")
    metadata = {
        "frame_start": window["frame_start"],
        "frame_end_exclusive": window["frame_start"] + len(frames),
        "frame_count": len(frames),
        "fps": fps,
    }
    return frames, timestamps_ms, metadata


def _read_window(
    capture: cv2.VideoCapture,
    window: dict[str, int],
    frame_period_ms: float,
) -> tuple[list[Any], list[int]]:
    frames: list[Any] = []
    timestamps_ms: list[int] = []
    frame_index = window["frame_start"]
    while frame_index < window["frame_end"]:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
        timestamps_ms.append(int((frame_index - window["frame_start"]) * frame_period_ms))
        frame_index += 1
    return frames, timestamps_ms


def _read_window_sequential(
    capture: cv2.VideoCapture,
    window: dict[str, int],
    frame_period_ms: float,
) -> tuple[list[Any], list[int]]:
    frames: list[Any] = []
    timestamps_ms: list[int] = []
    frame_index = 0
    while frame_index < window["frame_end"]:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index >= window["frame_start"]:
            frames.append(frame)
            timestamps_ms.append(int((frame_index - window["frame_start"]) * frame_period_ms))
        frame_index += 1
    return frames, timestamps_ms


def apply_sweep_tracker_thresholds(config: dict[str, Any], args: argparse.Namespace) -> None:
    tracker = config.setdefault("tracker", {})
    tracker["num_hands"] = args.num_hands
    tracker["min_hand_detection_confidence"] = args.min_detection_confidence
    tracker["min_hand_presence_confidence"] = args.min_presence_confidence
    tracker["min_tracking_confidence"] = args.min_tracking_confidence


def build_parameter_grid(base_config: dict[str, Any]) -> list[dict[str, Any]]:
    values = {
        # Blue gloves in this scene respond best when shifted toward orange/skin-like hues.
        "hue_shift": [60, 70, 75, 80, 90],
        "saturation_percent": [120, 150, 180],
        "value_percent": [100, 120, 140],
        "contrast_percent": [90, 110, 130],
        "gamma": [0.8, 0.9, 1.0],
        "blur": [0, 1],
        "sharpen_percent": [0, 50],
        "negate": [False],
    }
    combinations = []
    for items in product(*values.values()):
        params = dict(zip(values.keys(), items, strict=True))
        config = deepcopy(base_config)
        preprocessing = config["preprocessing"]
        preprocessing["hsv"]["hue_shift"] = params["hue_shift"]
        preprocessing["hsv"]["saturation_percent"] = params["saturation_percent"]
        preprocessing["hsv"]["value_percent"] = params["value_percent"]
        preprocessing["contrast_percent"] = params["contrast_percent"]
        preprocessing["gamma"] = params["gamma"]
        preprocessing["blur"] = params["blur"]
        preprocessing["sharpen_percent"] = params["sharpen_percent"]
        preprocessing["negate"] = params["negate"]
        combinations.append(config)
    return combinations


def run_parallel_sweep(
    frames: list[Any],
    timestamps_ms: list[int],
    base_config: dict[str, Any],
    model_path: str,
    combinations: list[dict[str, Any]],
    workers: int | None,
) -> list[dict[str, Any]]:
    results = []
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(frames, timestamps_ms, base_config, model_path),
    ) as executor:
        futures = [
            executor.submit(_evaluate_config, index, combo["preprocessing"])
            for index, combo in enumerate(combinations)
        ]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results) % 10 == 0:
                print(f"Completed {len(results)}/{len(combinations)} settings")
    return results


def _init_worker(
    frames: list[Any],
    timestamps_ms: list[int],
    base_config: dict[str, Any],
    model_path: str,
) -> None:
    global _FRAMES, _TIMESTAMPS_MS, _BASE_CONFIG, _MODEL_PATH, _TRACKER
    _FRAMES = frames
    _TIMESTAMPS_MS = timestamps_ms
    _BASE_CONFIG = base_config
    _MODEL_PATH = model_path
    _TRACKER = HandTracker(_MODEL_PATH, _BASE_CONFIG, mode="image")


def _evaluate_config(index: int, preprocessing_config: dict[str, Any]) -> dict[str, Any]:
    config = deep_merge(_BASE_CONFIG, {"preprocessing": preprocessing_config})
    pipeline = PreprocessingPipeline(config)
    total_hands = 0
    frames_with_hands = 0
    confidence_sum = 0.0
    confidence_count = 0
    if _TRACKER is None:
        raise RuntimeError("Sweep worker tracker was not initialized.")
    for frame, timestamp_ms in zip(_FRAMES, _TIMESTAMPS_MS, strict=True):
        processed = pipeline.apply(frame)
        result = _TRACKER.detect(processed.image, timestamp_ms)
        summary = summarize_result(result)
        hands = int(summary["num_hands_detected"])
        total_hands += hands
        frames_with_hands += int(hands > 0)
        confidences = summary.get("handedness_confidence", [])
        confidence_sum += sum(confidences)
        confidence_count += len(confidences)

    return {
        "index": index,
        "frames_evaluated": len(_FRAMES),
        "frames_with_hands": frames_with_hands,
        "total_hands_detected": total_hands,
        "mean_handedness_confidence": confidence_sum / confidence_count
        if confidence_count
        else 0.0,
        "preprocessing": preprocessing_config,
    }


def make_output_dir(root: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = Path(root) / f"sweep_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def write_outputs(
    output_dir: Path,
    args: argparse.Namespace,
    metadata: dict[str, Any],
    detected: list[dict[str, Any]],
    all_results: list[dict[str, Any]],
) -> None:
    manifest = {
        "source": args.source,
        "model": args.model,
        "config": args.config,
        "window": metadata,
        "max_combinations": args.max_combinations,
        "workers": args.workers,
        "tracker": {
            "num_hands": args.num_hands,
            "min_hand_detection_confidence": args.min_detection_confidence,
            "min_hand_presence_confidence": args.min_presence_confidence,
            "min_tracking_confidence": args.min_tracking_confidence,
        },
        "detected_count": len(detected),
        "total_settings_evaluated": len(all_results),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output_dir / "all_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    (output_dir / "detected_ranked.json").write_text(json.dumps(detected, indent=2), encoding="utf-8")
    save_yaml(output_dir / "detected_ranked.yaml", {"results": detected})
    if detected:
        save_yaml(output_dir / "best_config.yaml", {"preprocessing": detected[0]["preprocessing"]})
    with (output_dir / "detected_ranked.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "rank",
                "frames_with_hands",
                "total_hands_detected",
                "mean_handedness_confidence",
                "hue_shift",
                "saturation_percent",
                "value_percent",
                "contrast_percent",
                "gamma",
                "blur",
                "sharpen_percent",
                "negate",
            ],
        )
        writer.writeheader()
        for rank, result in enumerate(detected, start=1):
            preprocessing = result["preprocessing"]
            row = {
                "rank": rank,
                "frames_with_hands": result["frames_with_hands"],
                "total_hands_detected": result["total_hands_detected"],
                "mean_handedness_confidence": result["mean_handedness_confidence"],
                "hue_shift": preprocessing["hsv"]["hue_shift"],
                "saturation_percent": preprocessing["hsv"]["saturation_percent"],
                "value_percent": preprocessing["hsv"]["value_percent"],
                "contrast_percent": preprocessing["contrast_percent"],
                "gamma": preprocessing["gamma"],
                "blur": preprocessing["blur"],
                "sharpen_percent": preprocessing["sharpen_percent"],
                "negate": preprocessing["negate"],
            }
            writer.writerow(row)


def print_ranked(detected: list[dict[str, Any]], top_k: int) -> None:
    if not detected:
        print("No settings detected hands in this sweep window.")
        return
    print("\nTop detected settings:")
    for rank, result in enumerate(detected[:top_k], start=1):
        preprocessing = result["preprocessing"]
        hsv = preprocessing["hsv"]
        print(
            f"{rank:02d}. frames={result['frames_with_hands']}/{result['frames_evaluated']} "
            f"hands={result['total_hands_detected']} "
            f"conf={result['mean_handedness_confidence']:.3f} "
            f"hue={hsv['hue_shift']} sat={hsv['saturation_percent']} "
            f"val={hsv['value_percent']} contrast={preprocessing['contrast_percent']} "
            f"gamma={preprocessing['gamma']} blur={preprocessing['blur']} "
            f"sharp={preprocessing['sharpen_percent']} negate={preprocessing['negate']}"
        )


if __name__ == "__main__":
    main()
