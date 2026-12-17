"""Merge Stage 1 + Stage 2 adapters into standalone Anima-2.9B Diffusers + single-file safetensors."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.common_anima import export_merged_diffusers_and_safetensors


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Anima-2.9B Stage 1 + Stage 2 checkpoints.")
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--comfy-ckpt", default=None, help="Optional base ComfyUI/Forge-Neo single-file .safetensors checkpoint")
    parser.add_argument("--llm-adapter-pt", default=None, help="Optional explicit llm_adapter .pt/.safetensors override")
    parser.add_argument("--checkpoints", nargs="*", default=[], help="Ordered list of checkpoints to merge")
    parser.add_argument("--out-dir", required=True, help="Export directory")
    parser.add_argument("--out-filename", default="Anima-Gem-2.9B-v1.safetensors", help="Output single-file safetensors filename")
    args = parser.parse_args()

    export_merged_diffusers_and_safetensors(
        model_id=args.model_id,
        stage_checkpoints=args.checkpoints,
        export_dir=Path(args.out_dir),
        dtype=torch.bfloat16,
        comfy_ckpt=args.comfy_ckpt,
        llm_adapter_pt=args.llm_adapter_pt,
        out_filename=args.out_filename,
    )


if __name__ == "__main__":
    main()
