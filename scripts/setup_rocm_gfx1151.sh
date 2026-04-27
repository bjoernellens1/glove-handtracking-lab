#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/rocm_safe_env.sh"

uv python install 3.12
uv sync
uv pip uninstall torch torchvision torchaudio triton pytorch-triton-rocm rocm-sdk-libraries-gfx1151 rocm-sdk-libraries-run rocm-sdk || true
uv pip install --pre --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ \
  torch torchvision rocm-sdk-libraries-gfx1151

uv run python - <<'PY'
import torch
print("torch", torch.__version__)
print("hip", torch.version.hip)
print("cuda available", torch.cuda.is_available())
print("device count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device 0", torch.cuda.get_device_name(0))
    x = torch.ones((256, 256), device="cuda")
    print("sum", float((x + 2).sum().item()))
PY

echo
echo "ROCm PyTorch is installed for gfx1151."
echo "Safe ROCm env defaults loaded from scripts/rocm_safe_env.sh"
echo "Next, authenticate to Hugging Face if needed and download SAM3:"
echo "  uv run hf auth login"
echo "  uv run python scripts/download_sam3.py"
echo "  uv run python scripts/check_sam3_rocm.py"
