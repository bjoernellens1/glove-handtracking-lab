#!/usr/bin/env bash
set -euo pipefail

IMAGE="${ROCM_PYTORCH_IMAGE:-rocm/pytorch:rocm7.2.2_ubuntu24.04_py3.12_pytorch_release_2.10.0}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if command -v podman >/dev/null 2>&1; then
  RUNTIME=podman
elif command -v docker >/dev/null 2>&1; then
  RUNTIME=docker
else
  echo "Neither podman nor docker is available." >&2
  exit 1
fi

COMMON_ARGS=(
  run
  --rm
  --device=/dev/kfd
  --device=/dev/dri
  --ipc=host
  --security-opt=seccomp=unconfined
  -e HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-11.0.0}"
  -e HSA_ENABLE_SDMA="${HSA_ENABLE_SDMA:-0}"
  -e MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-1}"
  -e MIOPEN_FIND_ENFORCE="${MIOPEN_FIND_ENFORCE:-SEARCH}"
  -e TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-1}"
  -e GLOG_minloglevel="${GLOG_minloglevel:-2}"
  -e GLOG_v="${GLOG_v:--1}"
  -e TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
  -e ABSL_MIN_LOG_LEVEL="${ABSL_MIN_LOG_LEVEL:-2}"
  -e VIDEO="${VIDEO:-}"
  -e WEB_PORT="${WEB_PORT:-}"
  -e DISPLAY="${DISPLAY:-}"
  -e XAUTHORITY="${XAUTHORITY:-}"
  -v "${ROOT_DIR}:/workspace/glove-handtracking-lab:Z"
  -w /workspace/glove-handtracking-lab
)

if [[ -d /mnt ]]; then
  COMMON_ARGS+=(-v /mnt:/mnt:ro)
fi

# Mount the video's parent directory explicitly (handles CephFS / NFS sub-mounts)
if [[ -n "${VIDEO:-}" ]]; then
  video_dir="$(dirname "$(readlink -f "$VIDEO")")"
  if [[ -d "$video_dir" ]]; then
    COMMON_ARGS+=(-v "${video_dir}:${video_dir}:ro")
  fi
fi

if [[ -n "${WEB_PORT:-}" ]]; then
  COMMON_ARGS+=(-p "${WEB_PORT}:${WEB_PORT}")
fi

if [[ -n "${XAUTHORITY:-}" && -f "${XAUTHORITY}" ]]; then
  COMMON_ARGS+=(-v "${XAUTHORITY}:${XAUTHORITY}:ro")
fi

# Mount X11 socket for OpenCV display forwarding
if [[ -n "${DISPLAY:-}" ]]; then
  COMMON_ARGS+=(-v /tmp/.X11-unix:/tmp/.X11-unix:ro)
fi

if [[ -t 0 && -t 1 ]]; then
  COMMON_ARGS+=(-it)
fi

if [[ "${RUNTIME}" == "podman" ]]; then
  COMMON_ARGS+=(--group-add keep-groups)
else
  COMMON_ARGS+=(--group-add video --group-add render)
fi

exec "${RUNTIME}" "${COMMON_ARGS[@]}" "${IMAGE}" "${@:-bash}"
