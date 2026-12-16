"""Upload checkpoints, merged safetensors, eval reports, and golden manifests to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional


def build_model_card(repo_id: str, eval_metrics_path: Optional[Path]) -> str:
    metrics_block = ""
    if eval_metrics_path and eval_metrics_path.exists():
        data = json.loads(eval_metrics_path.read_text(encoding="utf-8"))
        summary = data.get("summary", data)
        metrics_block = f"\n## Benchmark Metrics (`gemini-decision-2` Pixiv 2D Eval)\n\n```json\n{json.dumps(summary, indent=2)}\n```\n"

    return f"""---
license: other
license_name: circlestone-labs-non-commercial-license
base_model: Gazingstars123/Anima-2.9B
tags:
  - anime
  - pixiv
  - 2d
  - anima
  - flow-matching
  - flow-dpo
  - diffusers
  - comfyui
pipeline_tag: text-to-image
---

# {repo_id}

Pure 2D Pixiv anime post-training breakthrough built on **`Gazingstars123/Anima-2.9B`** (40-layer CosmosTransformer3D + Qwen3-0.6B + AnimaLLMAdapter + Wan VAE).

## Training Pipeline (Track 2)
1. **Golden Pixiv 2D Dataset Curation**: Offline-filtered `deepghs/danbooru2024-webp-4Mpixel`, gated by **`gemini-decision-2`** (strict anti-2.5D/CGI penalty) + **`gemini-embedding-2`** multimodal deduplication, and hybrid-captioned with **`gemini-4-hydrogen`**.
2. **Stage 1 — Joint 40-Layer Harmonization SFT**: High-rank DoRA across all 40 transformer blocks + low-LR `AnimaLLMAdapter` harmonization to synchronize Preview v1's 28 frozen base blocks with its 12 newly inserted blocks.
3. **Stage 2 — Margin-Weighted Iterative Flow-DPO**: On-policy preference optimization driven by `gemini-decision-2` continuous expected-value multi-axis rubrics + position-debiased pairwise confirmation + `gemini-embedding-2` anti-mode-collapse diversity.
{metrics_block}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload Anima-2.9B artifacts directly to Hugging Face Hub.")
    parser.add_argument("--repo-id", required=True, help="Target HF repo, e.g. username/anima-2.9b-pixiv-v1")
    parser.add_argument("--repo-type", choices=["model", "dataset"], default="model")
    parser.add_argument("--folder", required=True, help="Local folder to upload")
    parser.add_argument("--path-in-repo", default="", help="Optional subfolder inside HF repo")
    parser.add_argument("--eval-metrics", default=None, help="Optional eval metrics.json to embed in README.md")
    parser.add_argument("--private", action="store_true", help="Create private repo if it does not exist")
    parser.add_argument("--commit-message", default="Upload Anima-2.9B Pixiv 2D breakthrough artifacts")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN", "").strip() or None
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type=args.repo_type, private=args.private, exist_ok=True)

    folder = Path(args.folder)
    if args.repo_type == "model" and not args.path_in_repo:
        card_path = folder / "README.md"
        if not card_path.exists():
            card_path.write_text(
                build_model_card(args.repo_id, Path(args.eval_metrics) if args.eval_metrics else None),
                encoding="utf-8",
            )

    print(f"Uploading {folder} -> hf://{args.repo_type}s/{args.repo_id}/{args.path_in_repo} ...")
    url = api.upload_folder(
        folder_path=str(folder),
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        path_in_repo=args.path_in_repo,
        commit_message=args.commit_message,
        ignore_patterns=["*.sqlite", "*.sqlite-journal", "__pycache__/*"],
    )
    print(f"Upload complete: {url}")


if __name__ == "__main__":
    main()
