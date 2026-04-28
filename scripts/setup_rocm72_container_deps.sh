#!/usr/bin/env bash
set -euo pipefail

apt-get update -qq
apt-get install -y -qq build-essential libstdc++-13-dev libgl1 libglib2.0-0 libgles2

python -m pip install -q -e . --no-deps
python -m pip install -q \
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
  kernels
python -m pip install -q -e external/efficientsam3 --no-deps
