# ---- ROCm 7.2.2 PyTorch image with glove-handtracking-lab ----
# Build:
#   docker build -t glove-handtracking-lab .
#
# Run (web UI, no X11 needed):
#   docker run --rm -it --device=/dev/kfd --device=/dev/dri \
#     --ipc=host --security-opt seccomp=unconfined \
#     -e HSA_OVERRIDE_GFX_VERSION=11.0.0 \
#     -e VIDEO=/mnt/video.mp4 \
#     -v /path/to/video.mp4:/mnt/video.mp4:ro \
#     -p 8765:8765 \
#     glove-handtracking-lab \
#     bash -lc 'python -m glove_handtracking.stream_app \
#       --source "$VIDEO" --model models/hand_landmarker.task \
#       --config configs/default.yaml \
#       --segmenter sam3-video --segment-prompts "gloves" \
#       --torch-device rocm --torch-dtype fp32 \
#       --segment-width 384 --segment-top-k 3 \
#       --display-mode web --web-port 8765'
#
# See README.md and docker-compose.yml for more options.

FROM rocm/pytorch:rocm7.2.2_ubuntu24.04_py3.12_pytorch_release_2.10.0

LABEL maintainer="glove-handtracking-lab"
LABEL description="Diagnostic glove hand-tracking pipeline with SAM3-video + MediaPipe on AMD ROCm"

# ── System dependencies ──────────────────────────────────────────────
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    build-essential \
    libstdc++-13-dev \
    libgl1 \
    libglib2.0-0 \
    libgles2 \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ────────────────────────────────────────────────
WORKDIR /workspace/glove-handtracking-lab

# ── Copy project files ───────────────────────────────────────────────
COPY pyproject.toml README.md ./
COPY src/ src/
COPY configs/ configs/
COPY scripts/download_model.py scripts/download_sam3.py scripts/download_segmenter.py scripts/check_sam3_rocm.py ./scripts/
COPY external/efficientsam3/ external/efficientsam3/

# ── Install Python dependencies ──────────────────────────────────────
RUN pip install --no-cache-dir -e . --no-deps && \
    pip install --no-cache-dir \
        mediapipe \
        opencv-python \
        numpy \
        pyyaml \
        pillow \
        huggingface-hub \
        safetensors \
        transformers \
        timm \
        iopath \
        ftfy==6.1.1 \
        regex \
        psutil \
        einops \
        hydra-core \
        yacs \
        pycocotools \
        kernels && \
    pip install --no-cache-dir -e external/efficientsam3 --no-deps

# ── Download models ──────────────────────────────────────────────────
RUN python scripts/download_model.py
RUN python scripts/download_sam3.py
RUN python scripts/download_segmenter.py sam3-lite-text-l

# ── Runtime defaults (overridable via -e) ────────────────────────────
ENV HSA_OVERRIDE_GFX_VERSION=11.0.0
ENV HSA_ENABLE_SDMA=0
ENV MIOPEN_FIND_MODE=1
ENV MIOPEN_FIND_ENFORCE=SEARCH
ENV TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
ENV GLOG_minloglevel=2
ENV TF_CPP_MIN_LOG_LEVEL=2
ENV ABSL_MIN_LOG_LEVEL=2

# ── Default entrypoint ───────────────────────────────────────────────
ENTRYPOINT ["bash", "-lc"]
CMD ["python -m glove_handtracking.stream_app --help"]
