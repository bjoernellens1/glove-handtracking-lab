# glove-handtracking-lab

Diagnostic and tuning tools for robust glove-based hand tracking with SAM3-video segmentation + MediaPipe keypoints, targeting AMD ROCm.

**Primary entry point:** `stream_app.py` (async pipeline, SAM3-video, ROCm-ready, web UI)

**Legacy debug app:** `app.py` (synchronous, OpenCV trackbars — blocks during SAM inference)

---

## Setup

### 1. Python environment

```bash
uv sync                    # install all project deps from pyproject.toml
```

### 2. ROCm PyTorch (required for SAM3 backends — AMD GPUs only)

`torch`, `torchvision`, `triton`, `timm`, and `iopath` are **not** listed in `pyproject.toml`
because they are platform-specific. On AMD ROCm:

```bash
# Step 1: ROCm PyTorch + torchvision + iopath from the nightly index
uv pip install torch torchvision iopath \
  --index-url https://download.pytorch.org/whl/nightly/rocm7.1/

# Step 2: ROCm Triton
uv pip install triton \
  --index-url https://download.pytorch.org/whl/pytorch-triton-rocm/

# Step 3: timm WITHOUT its torch dependency (torch already ROCm)
uv pip install timm --no-deps
```

**Why `--no-deps` on timm?** `timm` declares `torch` as a dependency. If resolved from
standard PyPI, that pulls CUDA torch and all `nvidia-*` packages, overwriting the
ROCm build installed in step 1. `--no-deps` skips the dependency resolution
and uses the already-installed ROCm torch.

Verify ROCm is active:

```bash
uv run python -c "import torch; print('HIP:', torch.version.hip); print(torch.cuda.get_device_name(0))"
```

Expected: `HIP: 7.x.xxxxx` with `Radeon 8060S Graphics` (or your GPU name).

**Important:** Running `uv sync` after these manual installs will **not** break ROCm
torch because `timm`/`iopath`/`torch` are no longer tracked in `pyproject.toml`.
`uv sync` only manages packages listed as dependencies.

### gfx1151 (Strix Halo / Radeon 8060S) limitation

The host ROCm stack crashes with `libhsa-runtime64.so` segfault during GPU kernel
launch on this GPU. SAM3-video workloads require the **ROCm 7.2 container**:

**Web UI (headless — no X11 needed):**

```bash
VIDEO="path/to/video.mp4" WEB_PORT=8765 scripts/run_rocm72_container.sh bash -lc '
  scripts/setup_rocm72_container_deps.sh
  source scripts/rocm_safe_env.sh
  python -m glove_handtracking.stream_app \
    --source "$VIDEO" \
    --model models/hand_landmarker.task \
    --config configs/default.yaml \
    --segmenter sam3-video \
    --segment-prompts "gloves" \
    --torch-device rocm --torch-dtype fp32 \
    --segment-width 384 --segment-top-k 3 \
    --display-mode web --web-port 8765
'
```

Open http://127.0.0.1:8765/ from the host.

**OpenCV GUI (requires X11 on host):**

```bash
DISPLAY="$DISPLAY" XAUTHORITY="$XAUTHORITY" \
VIDEO="path/to/video.mp4" scripts/run_rocm72_container.sh bash -lc '
  scripts/setup_rocm72_container_deps.sh
  source scripts/rocm_safe_env.sh
  python -m glove_handtracking.stream_app \
    --source "$VIDEO" \
    --model models/hand_landmarker.task \
    --config configs/default.yaml \
    --segmenter sam3-video \
    --segment-prompts "gloves" \
    --torch-device rocm --torch-dtype fp32 \
    --segment-width 384 --segment-top-k 3 \
    --display-mode opencv --web-port 8765
'
```

### 3. Download models

```bash
uv run python scripts/download_model.py          # models/hand_landmarker.task
uv run python scripts/download_sam3.py           # facebook/sam3 (video model)
uv run python scripts/download_segmenter.py sam3-lite-text-l  # image fallback
```

---

## Run (primary pipeline — stream_app.py)

Streaming async pipeline with SAM3-video segmentation, ROI crop, MediaPipe keypoints, and a browser-based tuning UI:

```bash
uv run python -m glove_handtracking.stream_app \
  --source "$VIDEO" \
  --model models/hand_landmarker.task \
  --config configs/blue_gloves.yaml \
  --segmenter sam3-video \
  --segment-prompts "blue glove" \
  --torch-device rocm \
  --torch-dtype bf16 \
  --segment-width 384 \
  --segment-top-k 2 \
  --keypoints-input raw-crop \
  --roi-expand 1.0 \
  --roi-size 384 \
  --display-mode web \
  --web-port 8765 \
  --timing-every 30
```

Open the web UI at **http://127.0.0.1:8765/** — all 31 tuning sliders (HSV, mask, crop, colorize, etc.) are available in the browser panel.

**Container run with belt compensation, ROI feeding, and playback rate:**

```bash
VIDEO="/home/bjoern/Downloads/GX020084.MP4" WEB_PORT=8765 scripts/run_rocm72_container.sh bash -lc '
  scripts/setup_rocm72_container_deps.sh
  source scripts/rocm_safe_env.sh
  python -m glove_handtracking.stream_app \
    --source "$VIDEO" \
    --model models/hand_landmarker.task \
    --config configs/default.yaml \
    --segmenter sam3-video \
    --segment-prompts "gloves" \
    --torch-device rocm --torch-dtype bf16 \
    --segment-width 384 --segment-top-k 3 \
    --display-mode web --web-port 8765 --timing-every 30 --playback-rate 0.2 --belt-roi 0,400,960,200 \
    --roi-sam-feeding
'
```

---

## Web UI controls

| Control | Action |
|---|---|
| **Space** | Toggle pause/resume |
| **← / → arrows** | Step backward/forward one frame (pauses, runs sync segmentation) |
| **Web panel sliders** | Tune HSV, mask, crop, colorize parameters live |
| **Step Back / Forward buttons** | Same as arrow keys, in the web UI |
| **Pause button** | Pauses decoder + stops background frame accumulation |

---

## Segmenter backends

| `--segmenter` | Type | Model | Use |
|---|---|---|---|
| `sam3-video` (or `sam3`) | **Stateful video** | `facebook/sam3` | Primary: propagates masks across frames via video memory |
| `sam3-image` (or `sam3-lite-text-l`) | **Stateless image** | `yonigozlan/sam3-litetext-l` | Fallback/repair: single-frame text-prompt segmentation |
| `efficientsam3` | **Stateless image** | local `sam3` package | Container-only: inside ROCm 7.2 container |
| `hsv-glove` | **Classical CV** | None | HSV threshold mask, fast, no GPU needed |

### Key capabilility: `is_stateful_video`

- **Stateful** (`sam3-video`): owns internal temporal memory, no external `TemporalMaskTracker` needed. Called every frame via `initialize()`/`step()`.
- **Stateless** (all others): called on keyframes only; `TemporalMaskTracker` (optical flow) tracks between keyframes.

---

## Important flags

| Flag | Default | Description |
|---|---|---|
| `--segment-mode` | `keyframe-track` | `keyframe-track` = sparse seg + optical flow; `every-frame` = run seg every frame |
| `--segment-refresh` | 30 (sam3-video) | Keyframe interval in frames |
| `--segment-source` | `processed` | Image fed to segmenter: `process` (raw resized) or `processed` (after HSV/contrast/gamma) |
| `--segment-select` | `largest` | How to pick one segment: `largest`, `lower-half`, `nearest-point`, `largest-in-roi`, `right-half`, `left-half` |
| `--segment-roi` | — | Constrain selection: `x,y,w,h` in process-frame coords |
| `--segment-point` | — | Prefer segment nearest: `x,y` in process-frame coords |
| `--keypoints-input` | `masked-crop` | What MediaPipe sees: `raw-crop`, `masked-crop`, `processed-frame`, `full-frame` |
| `--roi-background` | `black` | Background outside mask: `black`, `white`, `dim`, `keep` |
| `--roi-expand` | 1.0 | Expand segment bbox before crop |
| `--roi-size` | 256 | Letterbox-square crop size for MediaPipe (stable input) |
| `--torch-device` | `auto` | `auto`, `cpu`, `cuda`, `rocm` |
| `--torch-dtype` | `auto` | `auto`, `fp32`, `bf16`, `fp16` |
| `--gpu-sync-timing` | off | Enable `torch.cuda.synchronize()` (stuttery, for profiling only) |
| `--playback-rate` | 1.0 | Speed multiplier for video files |
| `--force-segmentation` | off | Run seg on every stepped frame regardless of keyframe interval |

---

## Frame stepping

Press **← / →** (or use web buttons) to step frame-by-frame while paused:

- Forward: fetches next frame from the capture, runs sync segmentation
- Backward: looks up frame in the ring buffer (last 200 frames), re-initializes SAM3-video session
- Each step runs synchronous segmentation (not through the async worker) so results appear immediately

---

## Architecture

```text
video source
  → AsyncOpenCvCapture (background decode thread)
    → PreprocessingPipeline (HSV, contrast, gamma, blur, sharpen)
      → AsyncSegmentationWorker (SAM3 in background thread)
        → TemporalMaskTracker (optical flow between keyframes)
          → extract_roi (square letterbox crop)
            → MediaPipe HandLandmarker (on cropped ROI)
              → visualization + web MJPEG stream
```

For stateful `sam3-video`, the path skips the async worker and `TemporalMaskTracker`:

```text
  → Sam3VideoSegmenter (in async worker, initialize/step per keyframe)
    → SegmentationResult (masks propagated via video memory)
      → ROI crop
        → MediaPipe
```

---

## Model weight directories

```
models/hand_landmarker.task               # MediaPipe hand landmarker
models/hf/facebook_sam3/                   # SAM3 video model (gated, requires HF login)
models/hf/yonigozlan_sam3-litetext-l/      # SAM3 LiteText-L image model
models/hf/Simon7108528_EfficientSAM3/      # EfficientSAM3 weights
```

---

## Docker (ROCm container with SAM3)

Build and run in the ROCm 7.2 container (required for gfx1151 Strix Halo):

```bash
# Build
docker compose build

# Run with web UI (headless)
VIDEO="path/to/video.mp4" VIDEO_DIR="$(dirname "$VIDEO")" \
WEB_PORT=8765 docker compose up

# Run with OpenCV GUI (requires X11 on host)
VIDEO="path/to/video.mp4" VIDEO_DIR="$(dirname "$VIDEO")" \
WEB_PORT=8765 DISPLAY="$DISPLAY" XAUTHORITY="$XAUTHORITY" \
docker compose up
```

Open http://127.0.0.1:8765/ from the host.

---

## Useful development commands

```bash
uv run ruff check .                        # Lint
uv run python -m compileall src/ scripts/  # Check syntax
```
