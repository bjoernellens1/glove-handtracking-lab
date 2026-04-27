#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError


REPOS = {
    "sam3": "facebook/sam3",
    "sam3-lite-text-l": "yonigozlan/sam3-litetext-l",
    "efficientsam3": "Simon7108528/EfficientSAM3",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a SAM3-family segmenter from Hugging Face.")
    parser.add_argument("segmenter", choices=sorted(REPOS), help="Which segmenter repo to download.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Local cache directory. Defaults to models/hf/<repo_name>.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_id = REPOS[args.segmenter]
    output_dir = Path(args.output_dir or f"models/hf/{repo_id.replace('/', '_')}")
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        path = snapshot_download(repo_id=repo_id, local_dir=output_dir)
    except GatedRepoError as exc:
        raise SystemExit(
            f"{repo_id} is gated on Hugging Face.\n"
            f"Authenticate and accept the model terms, then rerun:\n"
            f"  uv run hf auth login\n"
            f"  uv run python scripts/download_segmenter.py {args.segmenter}"
        ) from exc
    print(path)


if __name__ == "__main__":
    main()
