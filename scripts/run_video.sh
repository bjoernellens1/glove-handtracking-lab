#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: scripts/run_video.sh path/to/video.mp4" >&2
  exit 2
fi

args=(
  --source "$1" \
  --model models/hand_landmarker.task \
  --config "${CONFIG:-configs/default.yaml}"
)

if [[ -n "${SAVE_SESSION:-}" ]]; then
  args+=(--save-session "$SAVE_SESSION")
fi

uv run python -m glove_handtracking.stream_app "${args[@]}" --display-mode web
