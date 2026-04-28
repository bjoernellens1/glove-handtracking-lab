#!/usr/bin/env bash
set -euo pipefail

args=(
  --source "${1:-0}" \
  --model models/hand_landmarker.task \
  --config "${CONFIG:-configs/default.yaml}"
)

if [[ -n "${SAVE_SESSION:-}" ]]; then
  args+=(--save-session "$SAVE_SESSION")
fi

uv run python -m glove_handtracking.stream_app "${args[@]}" --display-mode web
