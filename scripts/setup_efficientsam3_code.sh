#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="${ROOT_DIR}/external/efficientsam3"
REPO_URL="https://github.com/SimonZeng7108/efficientsam3.git"

mkdir -p "${ROOT_DIR}/external"

if [[ ! -d "${DEST_DIR}/.git" ]]; then
  rm -rf "${DEST_DIR}"
  git clone --depth 1 "${REPO_URL}" "${DEST_DIR}"
fi

uv pip install timm iopath ftfy==6.1.1 regex psutil einops hydra-core yacs pycocotools
uv pip install -e "${DEST_DIR}" --no-deps

printf '%s\n' "${DEST_DIR}"
