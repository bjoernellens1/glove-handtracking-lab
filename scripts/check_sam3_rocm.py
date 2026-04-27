#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


REPOS = {
    "sam3": "facebook/sam3",
    "sam3-lite-text-l": "yonigozlan/sam3-litetext-l",
    "efficientsam3": "Simon7108528/EfficientSAM3",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check ROCm and load a SAM3-family model.")
    parser.add_argument("segmenter", choices=sorted(REPOS), nargs="?", default="sam3")
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Local model directory. Defaults to models/hf/<repo_name> for the selected segmenter.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    print(f"torch={torch.__version__}")
    print(f"hip={torch.version.hip}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"device={torch.cuda.get_device_name(0)}")
        x = torch.ones((256, 256), device="cuda")
        print(f"kernel_sum={float((x + 2).sum().item())}")
    else:
        print("device=cpu")

    repo_id = REPOS[args.segmenter]
    model_dir = Path(args.model_dir or f"models/hf/{repo_id.replace('/', '_')}")

    if args.segmenter in {"sam3", "sam3-lite-text-l"}:
        from transformers import AutoModel, AutoProcessor

        if not (model_dir / "config.json").exists():
            print(
                "ROCm works and Transformers has SAM3 classes, but weights are missing. "
                f"Run: uv run python scripts/download_segmenter.py {args.segmenter}"
            )
            raise SystemExit(2)
        processor = AutoProcessor.from_pretrained(model_dir)
        model = AutoModel.from_pretrained(model_dir).to("cuda" if torch.cuda.is_available() else "cpu")
        model.eval()
        print(f"loaded_processor={processor.__class__.__name__}")
        print(f"loaded_model={model.__class__.__name__}")
        image = Image.fromarray(np.zeros((128, 128, 3), dtype=np.uint8) + 64)
        inputs = processor(images=image, text="blue glove", return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs)
        post = processor.post_process_instance_segmentation(
            outputs,
            threshold=0.5,
            mask_threshold=0.5,
            target_sizes=inputs.get("original_sizes").tolist(),
        )[0]
        print(f"execution_masks={len(post.get('masks', []))}")
        return

    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    import sam3 as sam3_pkg

    checkpoint_path = _resolve_efficientsam3_checkpoint(model_dir)
    bpe_path = Path(sam3_pkg.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    if not bpe_path.exists():
        raise SystemExit(f"SAM3 BPE vocabulary not found: {bpe_path}")
    image = Image.fromarray(np.zeros((128, 128, 3), dtype=np.uint8) + 64)

    def run_check(device: str) -> None:
        model = build_sam3_image_model(
            bpe_path=str(bpe_path),
            checkpoint_path=str(checkpoint_path),
            load_from_HF=False,
            enable_segmentation=True,
            enable_inst_interactivity=False,
            compile=False,
            text_encoder_type="MobileCLIP-S0",
            text_encoder_context_length=16,
            device=device,
        )
        model.eval()
        processor = Sam3Processor(model, device=device, confidence_threshold=0.1)
        state = processor.set_image(image)
        state = processor.set_text_prompt(state=state, prompt="blue glove")
        print(f"loaded_processor={processor.__class__.__name__}")
        print(f"loaded_model={model.__class__.__name__}")
        print(f"execution_masks={len(state.get('masks', []))}")

    try:
        run_check("cuda" if torch.cuda.is_available() else "cpu")
    except RuntimeError as exc:
        if torch.cuda.is_available() and _should_fallback_to_cpu(exc):
            print(f"rocm_fallback={exc.__class__.__name__}: {exc}")
            run_check("cpu")
        else:
            raise


def _resolve_efficientsam3_checkpoint(model_dir: Path) -> Path:
    candidates = [
        model_dir / "stage1_all_converted" / "efficient_sam3_tinyvit_s.pt",
        model_dir / "stage1_all_converted" / "efficient_sam3_tinyvit_l.pt",
        model_dir / "stage1_all_converted" / "efficient_sam3_efficientvit_s.pt",
        model_dir / "stage1_all_converted" / "efficient_sam3_tinyvit_m.pt",
        model_dir / "stage1_all_converted" / "efficient_sam3_efficientvit_m.pt",
        model_dir / "stage1_all_converted" / "efficient_sam3_efficientvit_l.pt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise SystemExit(
        f"Could not find an EfficientSAM3 checkpoint under {model_dir}. "
        "Run: uv run python scripts/download_segmenter.py efficientsam3"
    )


def _should_fallback_to_cpu(exc: RuntimeError) -> bool:
    message = str(exc).lower()
    return "miopen" in message or "hiprtc" in message or "hip" in message


if __name__ == "__main__":
    main()
