#!/usr/bin/env bash
set -euo pipefail

apt-get update -qq
apt-get install -y -qq libgl1 libglib2.0-0 libgles2

python -m pip install -q -e . --no-deps
python -m pip install -q \
  mediapipe \
  opencv-python-headless \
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
  pycocotools
python -m pip install -q -e external/efficientsam3 --no-deps
