# glove-handtracking-lab

Diagnostic and tuning repo for custom hand-tracking applications, especially glove-based workflows where lighting, color, contrast, blur, and occlusion determine whether tracking succeeds.

The first milestone is intentionally practical:

- webcam or video input
- live OpenCV sliders for preprocessing
- MediaPipe Hand Landmarker on both raw and processed frames
- side-by-side raw/processed visualization
- YAML profile loading and saving
- failure-frame recording with parameter state and diagnostics

## Backend Direction

The repo keeps MediaPipe as the CPU baseline, but the runtime is moving toward backend-oriented components:

```text
video decode
-> GPU/CPU preprocessing backend
-> hand detector backend
-> landmark backend
-> temporal smoothing / tracking
-> visualization + logging
```

Current backend status:

- `--preprocess-backend opencv-cpu`: default, stable baseline
- `--preprocess-backend opencv-opencl`: OpenCV Transparent API / UMat for supported operations
- `--backend mediapipe`: current landmark baseline
- `--detector-backend onnx`: scaffolded, not implemented yet

Planned inference path:

- `CPUExecutionProvider`: fallback everywhere
- `OpenVINOExecutionProvider`: Intel CPU/iGPU/NPU path
- `DmlExecutionProvider`: Windows GPU path
- `MIGraphXExecutionProvider`: AMD ROCm path
- `CUDAExecutionProvider`: NVIDIA path
- `CoreMLExecutionProvider`: macOS path

The near-term goal is not to make MediaPipe GPU-vendor-agnostic. The cleaner path is `detector -> MediaPipe landmarks on cropped ROI` first, then optional ONNX keypoint models later.

## Setup

```bash
uv sync
uv run python scripts/download_model.py
```

The model is downloaded to `models/hand_landmarker.task`.

## Run

Webcam:

```bash
uv run python -m glove_handtracking.app \
  --source 0 \
  --model models/hand_landmarker.task \
  --config configs/default.yaml \
  --save-session data/sessions/blue_glove_test_01
```

Video:

```bash
uv run python -m glove_handtracking.app \
  --source path/to/video.mp4 \
  --model models/hand_landmarker.task \
  --config configs/default.yaml
```

Shell wrappers:

```bash
scripts/run_webcam.sh
scripts/run_video.sh path/to/video.mp4
```

## Streaming Pipeline

The new streaming entrypoint is `glove_handtracking.stream_app`. It is designed for
slow segmenters and high-resolution video:

```text
async OpenCV decode
-> bounded latest-frame queue
-> CPU/OpenCL preprocessing
-> sparse async SAM/EfficientSAM3 keyframe refresh
-> per-frame affine optical-flow mask tracking
-> MediaPipe on processed frame or ROI crop
-> non-blocking OpenCV/web visualization
```

The design goal is that video decode, web serving, and display do not block while a
SAM-family refresh is still running. In live mode, old frames are dropped and the
pipeline tracks the latest frame. Use `--benchmark-mode` when every frame must be
processed. Use `--realtime` for video files when playback should be capped to the
recorded timestamps; this throttles the decoder so it does not race through the
file and fill/drop the queue.

Fast HSV segmented ROI baseline:

```bash
uv run python -m glove_handtracking.stream_app \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves_segmented.yaml \
  --process-width 960 \
  --display-mode web \
  --segmenter hsv-glove \
  --segment-top-k 3 \
  --roi-expand 0.45 \
  --roi-size 256 \
  --keypoints-input masked-crop \
  --roi-background black \
  --web-host 0.0.0.0 \
  --web-port 8765 \
  --realtime \
  --timing-every 30
```

Sparse SAM3-LiteText keyframe segmentation on ROCm:

```bash
source scripts/rocm_safe_env.sh

uv run python -m glove_handtracking.stream_app \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves_segmented.yaml \
  --process-width 960 \
  --display-mode web \
  --segmenter sam3-lite-text-l \
  --segment-prompts "blue glove" \
  --sam3-model models/hf/yonigozlan_sam3-litetext-l \
  --torch-device rocm \
  --torch-dtype fp32 \
  --torch-compile none \
  --segment-width 384 \
  --segment-refresh 120 \
  --segment-top-k 3 \
  --segment-mode keyframe-track \
  --roi-expand 0.45 \
  --roi-size 256 \
  --keypoints-input masked-crop \
  --roi-background black \
  --web-host 0.0.0.0 \
  --web-port 8765 \
  --timing-every 30
```

EfficientSAM3 in the ROCm 7.2 container:

```bash
VIDEO="$VIDEO" WEB_PORT=8765 scripts/run_rocm72_container.sh bash -lc '
scripts/setup_rocm72_container_deps.sh
python -m glove_handtracking.stream_app \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves_segmented.yaml \
  --process-width 960 \
  --display-mode web \
  --segmenter efficientsam3 \
  --segment-prompts "blue glove" \
  --sam3-model models/hf/Simon7108528_EfficientSAM3 \
  --torch-device rocm \
  --torch-dtype fp32 \
  --segment-width 384 \
  --segment-refresh 120 \
  --segment-top-k 3 \
  --roi-expand 0.45 \
  --roi-size 256 \
  --keypoints-input masked-crop \
  --roi-background black \
  --web-host 0.0.0.0 \
  --web-port 8765 \
  --timing-every 30
'
```

Open the web UI from the host at:

```text
http://127.0.0.1:8765/
http://<machine-ip>:8765/
```

Streaming-specific options:

- `--queue-size 4`: bounded decode queue size.
- `--benchmark-mode`: disable live frame dropping and process every queued frame.
- `--realtime`: throttle file playback to recorded timestamps instead of running as fast as possible.
- `--playback-rate 1.0`: speed multiplier for `--realtime`; use `0.5` for half speed or `2.0` for 2x.
- `--segment-mode keyframe-track|every-frame`: sparse keyframe refresh with tracking, or force segmentation submissions whenever the worker is free.
- `--segment-refresh 120`: keyframe interval for expensive segmenters.
- `--segment-width 384 --segment-height N`: fixed segmentation input size. Keep this stable on ROCm.
- `--segment-top-k 3`: prune masks before scaling, drawing, ROI extraction, and keypoints.
- `--torch-device auto|cpu|cuda|rocm`: PyTorch device for SAM-family segmenters. ROCm uses PyTorch's `cuda` device internally.
- `--torch-dtype auto|fp32|bf16|fp16`: dtype policy. Use `fp32` first on ROCm, then try bf16/fp16.
- `--torch-compile none|default|reduce-overhead`: reserved for fixed-shape torch segmenters. Default is `none`.
- `--timing-every 30`: print Rich timing tables for preprocess, segmentation, tracking, ROI/keypoints, visualization, and web publish.
- `--display-mode web|opencv|both|none`: browser UI, OpenCV window, both, or headless.

The stream app creates repo-local ROCm caches by default:

```text
.cache/miopen
.cache/torchinductor
```

This avoids repeatedly JIT-compiling into unstable global cache locations.

## Example Commands

Example video used during development:

```bash
VIDEO=/mnt/cps_scratch1_tmp/icp_project_ip6.b/videos/Saubermacher_161125/cam1/cam1_20251121_051021.mp4
```

Live tuning with the default profile:

```bash
uv run python -m glove_handtracking.app \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/default.yaml \
  --save-session data/sessions/cam1_20251121_051021
```

Live tuning for blue gloves, using the hue-shifted orange/skin-like preset:

```bash
uv run python -m glove_handtracking.app \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves.yaml \
  --save-session data/sessions/cam1_blue_gloves
```

Current best blue-glove defaults from sweep `data/sessions/sweeps_blue/sweep_20260427T154323Z`:

```text
frames=145/300 hands=166 conf=0.829
hue=75 sat=120 val=100 contrast=90 gamma=0.8 blur=1 sharp=0 negate=False
```

Faster live tuning for high-resolution video:

```bash
uv run python -m glove_handtracking.app \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves.yaml \
  --save-session data/sessions/cam1_blue_gloves \
  --processed-only \
  --process-width 960 \
  --display-width 1800
```

Try OpenCV Transparent API / OpenCL preprocessing. MediaPipe inference still remains the CPU baseline:

```bash
uv run python -m glove_handtracking.app \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves.yaml \
  --save-session data/sessions/cam1_blue_gloves \
  --processed-only \
  --process-width 640 \
  --display-width 1600 \
  --preprocess-backend opencv-opencl \
  --backend mediapipe
```

Check local backend capabilities:

```bash
uv run python -m glove_handtracking.backend_info
```

Segment blue gloves first, recolor only the selected segment, run MediaPipe on the masked ROI crop, and serve the result as a local MJPEG stream:

```bash
uv run python -m glove_handtracking.app \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves_segmented.yaml \
  --processed-only \
  --process-width 960 \
  --display-width 1600 \
  --segmenter hsv-glove \
  --segment-top-k 3 \
  --roi-expand 0.35 \
  --roi-size 384 \
  --keypoints-input masked-crop \
  --roi-background black \
  --web-port 8765
```

Webserver-only display mode with browser controls and spacebar pause/resume:

```bash
uv run python -m glove_handtracking.app \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves_segmented.yaml \
  --processed-only \
  --process-width 960 \
  --display-mode web \
  --segmenter hsv-glove \
  --segment-top-k 3 \
  --roi-expand 0.35 \
  --roi-size 384 \
  --keypoints-input masked-crop \
  --roi-background black \
  --web-port 8765
```

Open the live stream at:

```text
http://127.0.0.1:8765/
```

If you bind with `--web-host 0.0.0.0`, use the machine's IP address from another host:

```text
http://<machine-ip>:8765/
```

Web API examples:

```bash
curl http://127.0.0.1:8765/api/status
curl http://127.0.0.1:8765/api/config
curl http://127.0.0.1:8765/api/state
curl http://127.0.0.1:8765/snapshot.jpg --output snapshot.jpg
```

Pause, resume, stop:

```bash
curl -X POST http://127.0.0.1:8765/api/pause
curl -X POST http://127.0.0.1:8765/api/resume
curl -X POST http://127.0.0.1:8765/api/stop
```

Patch parameters live:

```bash
curl -X PATCH http://127.0.0.1:8765/api/config \
  -H 'Content-Type: application/json' \
  -d '{"preprocessing":{"hsv":{"hue_shift":80,"saturation_percent":120},"gamma":0.8}}'
```

Patch segment-only glove-to-skin colorization live. This leaves source video and blue-glove
segmentation unchanged, then recolors only the selected segment before MediaPipe sees the ROI:

```bash
curl -X PATCH http://127.0.0.1:8765/api/config \
  -H 'Content-Type: application/json' \
  -d '{"preprocessing":{"segment_colorize":{"enabled":true,"target_hue":20,"target_saturation":70,"value_percent":120,"min_value":125,"alpha_percent":95,"feather":3}}}'
```

If the glove ROI is too red, increase `target_hue` toward `22..26` and lower
`target_saturation` toward `50..65`.

Save current view/profile/failure case:

```bash
curl -X POST http://127.0.0.1:8765/api/save-snapshot
curl -X POST http://127.0.0.1:8765/api/save-profile
curl -X POST http://127.0.0.1:8765/api/save-failure
```

Generic command endpoint:

```bash
curl -X POST http://127.0.0.1:8765/api/control \
  -H 'Content-Type: application/json' \
  -d '{"action":"toggle_pause"}'
```

SAM3-family segmentation on ROCm uses Hugging Face Transformers and PyTorch ROCm.
Set up the gfx1151 ROCm environment and download weights:

```bash
scripts/setup_rocm_gfx1151.sh
uv run hf auth login
uv run python scripts/download_sam3.py
uv run python scripts/check_sam3_rocm.py
```

Download the lighter promptable frontends:

```bash
uv run python scripts/download_segmenter.py sam3-lite-text-l
uv run python scripts/download_segmenter.py efficientsam3
```

Set up the EfficientSAM3 code package once:

```bash
scripts/setup_efficientsam3_code.sh
```

If the EfficientSAM3 ROCm path hits MIOpen JIT issues, source the safer runtime overrides first:

```bash
source scripts/rocm_safe_env.sh
```

For quieter MediaPipe/TensorFlow native logs:

```bash
source scripts/quiet_env.sh
```

Run full SAM3 as a sparse keyframe segmenter. This is the heaviest backend, so keep one prompt, low segment resolution, top-k pruning, and a long refresh interval:

```bash
uv run python -m glove_handtracking.stream_app \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves_segmented.yaml \
  --process-width 960 \
  --display-mode web \
  --segmenter sam3 \
  --segment-prompts "blue glove" \
  --sam3-model models/hf/facebook_sam3 \
  --torch-device rocm \
  --torch-dtype fp32 \
  --torch-compile none \
  --segment-width 384 \
  --segment-refresh 120 \
  --segment-top-k 3 \
  --segment-mode keyframe-track \
  --roi-expand 0.45 \
  --roi-size 256 \
  --keypoints-input masked-crop \
  --roi-background black \
  --web-host 0.0.0.0 \
  --web-port 8765 \
  --realtime \
  --timing-every 30
```

Run SAM3-LiteText. This is usually the best Transformers text-prompt path on the host ROCm environment:

```bash
uv run python -m glove_handtracking.stream_app \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves_segmented.yaml \
  --process-width 960 \
  --display-mode web \
  --segmenter sam3-lite-text-l \
  --segment-prompts "blue glove" \
  --sam3-model models/hf/yonigozlan_sam3-litetext-l \
  --torch-device rocm \
  --torch-dtype fp32 \
  --torch-compile none \
  --segment-width 384 \
  --segment-refresh 90 \
  --segment-top-k 3 \
  --segment-mode keyframe-track \
  --roi-expand 0.45 \
  --roi-size 256 \
  --keypoints-input masked-crop \
  --roi-background black \
  --web-host 0.0.0.0 \
  --web-port 8765 \
  --realtime \
  --timing-every 30
```

Run EfficientSAM3 inside the ROCm 7.2 container. This backend currently depends on the container path; keep `sam3-lite-text-l` on the host and use the container mainly for EfficientSAM3 experiments:

```bash
VIDEO="$VIDEO" WEB_PORT=8765 scripts/run_rocm72_container.sh bash -lc '
scripts/setup_rocm72_container_deps.sh
python -m glove_handtracking.stream_app \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves_segmented.yaml \
  --process-width 960 \
  --display-mode web \
  --segmenter efficientsam3 \
  --segment-prompts "blue glove" \
  --sam3-model models/hf/Simon7108528_EfficientSAM3 \
  --torch-device rocm \
  --torch-dtype fp32 \
  --torch-compile none \
  --segment-width 384 \
  --segment-refresh 120 \
  --segment-top-k 3 \
  --segment-mode keyframe-track \
  --roi-expand 0.45 \
  --roi-size 256 \
  --keypoints-input masked-crop \
  --roi-background black \
  --web-host 0.0.0.0 \
  --web-port 8765 \
  --realtime \
  --timing-every 30
'
```

When comparing segmentation cost, change one variable at a time:

```text
segment-width:    384 -> 512 -> 640
segment-refresh:  120 -> 60 -> 30
roi-size:         256 -> 384
prompt count:     1 -> 2 -> 3
```

Current run option reference:

- `--segmenter hsv-glove|sam3|sam3-lite-text-l|efficientsam3`: segmentation frontend.
- `--torch-device auto|cpu|cuda|rocm`: PyTorch device for SAM-family backends.
- `--onnx-provider`: reserved for future ONNX Runtime detector/keypoint backends; it does not run SAM through ONNX Runtime.
- `--segment-prompts "blue glove"`: prompt text for SAM-family backends. Multiple prompts currently mean multiple prompt passes.
- `--segment-width 384`: downscale segmentation input before SAM/HVS segmentation and map masks back.
- `--segment-refresh N`: run the expensive segmenter every N frames and track masks between refreshes.
- `--segment-top-k 3`: keep only the top K segment candidates before scaling, tracking, drawing, or ROI extraction.
- `--segment-select largest|lower-half|nearest-point|largest-in-roi|left-half|right-half`: choose the ROI segment.
- `--segment-roi x,y,w,h`: prefer segments intersecting a fixed processed-frame ROI.
- `--segment-point x,y`: prefer the segment nearest a processed-frame point.
- `--keypoints-input masked-crop|raw-crop|processed-frame|full-frame`: image passed to MediaPipe.
- `--roi-expand 0.45`: expand segment bbox before crop.
- `--roi-size 256`: max crop side passed to MediaPipe.
- `--roi-background black|white|keep`: fill outside the segment mask for masked-crop mode.
- `--timing-every 30`: print decode, preprocess, segment, track, ROI, MediaPipe, visualization, and display timings.
- `--display-mode gui|web|both`: OpenCV window, web stream, or both.
- `--web-host 0.0.0.0 --web-port 8765`: expose the stream/API on the network.

Use the ROCm 7.2 container to test EfficientSAM3 on a newer ROCm stack:

```bash
scripts/run_rocm72_container.sh bash -lc '
python -m pip install -q -e . --no-deps
python -m pip install -q mediapipe opencv-python-headless numpy pyyaml pillow huggingface-hub safetensors transformers timm iopath ftfy==6.1.1 regex psutil einops hydra-core yacs pycocotools
python -m pip install -q -e external/efficientsam3 --no-deps
python scripts/check_sam3_rocm.py efficientsam3
'
```

If Hugging Face returns an access error, accept the `facebook/sam3` model terms and run `huggingface-cli login`.
If you prefer the lighter text-prompt frontend, swap `--segmenter sam3` for `--segmenter sam3-lite-text-l` and point `--sam3-model` at `models/hf/yonigozlan_sam3-litetext-l`. For the distilled runtime-oriented model, use `--segmenter efficientsam3` and `models/hf/Simon7108528_EfficientSAM3` inside the ROCm 7.2 container. EfficientSAM3 also needs the upstream `sam3` code package installed once with `scripts/setup_efficientsam3_code.sh`.

The `facebook/sam3` repository is gated, so a Hugging Face token with accepted model terms is required before weights can be downloaded.

Run the ROCm checker for a specific model:

```bash
uv run python scripts/check_sam3_rocm.py sam3-lite-text-l
uv run python scripts/check_sam3_rocm.py efficientsam3
```

On this ROCm workstation, `sam3-lite-text-l` runs on the AMD GPU path. `efficientsam3` should be run in the ROCm 7.2 container, which avoids the local MIOpen batchnorm failure seen on the host stack. The same container was slower for `sam3-lite-text-l` than the host ROCm nightly, so keep `sam3-lite-text-l` on the host and use the container mainly for EfficientSAM3 experiments.

Preprocessing UI without MediaPipe:

```bash
uv run python -m glove_handtracking.app \
  --source "$VIDEO" \
  --config configs/default.yaml \
  --save-session data/sessions/cam1_20251121_051021 \
  --no-tracker
```

Focused 300-frame sweep for blue gloves:

```bash
uv run python -m glove_handtracking.sweep \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves.yaml \
  --output-dir data/sessions/sweeps_blue
```

Sweep a specific 300-frame window with permissive thresholds:

```bash
uv run python -m glove_handtracking.sweep \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves.yaml \
  --frame-start 250 \
  --frame-count 300 \
  --min-detection-confidence 0.05 \
  --min-presence-confidence 0.05 \
  --min-tracking-confidence 0.05 \
  --output-dir data/sessions/sweeps_blue
```

Sweep one random comparable 300-frame window:

```bash
uv run python -m glove_handtracking.sweep \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves.yaml \
  --random-window \
  --seed 7 \
  --output-dir data/sessions/sweeps_blue
```

## Parameter Sweep

Run a headless parallel preprocessing sweep over a comparable 300-frame window. By default this uses frames `0..299`, loads that window into RAM first, evaluates sampled parameter combinations in parallel, and writes ranked settings that actually detected hands.
Sweep mode uses permissive MediaPipe thresholds by default (`0.1`) so weak-but-useful detections are not filtered out during tuning.

```bash
uv run python -m glove_handtracking.sweep \
  --source /path/to/video.mp4 \
  --model models/hand_landmarker.task \
  --config configs/default.yaml \
  --output-dir data/sessions/sweeps
```

Useful window controls:

```bash
uv run python -m glove_handtracking.sweep --source /path/to/video.mp4 --frame-start 1200 --frame-count 300
uv run python -m glove_handtracking.sweep --source /path/to/video.mp4 --frame-start 1200 --frame-end 1500
uv run python -m glove_handtracking.sweep --source /path/to/video.mp4 --time-start-sec 40 --time-end-sec 50
uv run python -m glove_handtracking.sweep --source /path/to/video.mp4 --random-window --seed 7
```

Detector threshold controls:

```bash
uv run python -m glove_handtracking.sweep \
  --source /path/to/video.mp4 \
  --min-detection-confidence 0.05 \
  --min-presence-confidence 0.05 \
  --min-tracking-confidence 0.05
```

Outputs per sweep:

- `manifest.json`
- `all_results.json`
- `detected_ranked.json`
- `detected_ranked.yaml`
- `detected_ranked.csv`
- `best_config.yaml`

Useful development commands:

```bash
uv run ruff check .
uv run python -m compileall src scripts
```

## Controls

The OpenCV window exposes trackbars for:

- hue shift
- saturation/value/contrast/gamma
- blur/sharpen
- crop x/y/w/h
- negate
- HSV mask min/max
- morphology open/close
- mask overlay alpha

The HSV glove mask is computed early, directly after crop/resize and before hue shift, saturation/value scaling, contrast, gamma, blur, sharpen, or negate. This lets a blue-glove mask remain stable even when the processed frame is shifted toward orange/skin-like colors for MediaPipe.

Keyboard controls:

- `q` or `Esc`: quit
- `s`: save the current tuning profile to the session directory
- `f`: record the current frame as a failure case with raw frame, processed frame, and JSON metadata

## Recording Schema

Failure metadata includes:

- `frame_id`
- `timestamp`
- preprocessing profile
- hand counts for raw and processed tracking
- handedness confidence
- bounding box size
- raw frame path
- processed frame path

This creates a dataset for later experiments with segmentation models, fine-tuned detectors, RGB-D fusion, or alternate pose models.
