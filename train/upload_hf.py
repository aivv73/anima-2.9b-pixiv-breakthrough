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
  - anima-gem
  - flow-matching
  - diffusion-nft
  - spare
  - colors
  - diffusers
  - comfyui
pipeline_tag: text-to-image
---

# Anima-Gem-2.9B (`{repo_id}`)

Pure 2D Pixiv anime post-training breakthrough built on **`Gazingstars123/Anima-2.9B`** (40-layer CosmosTransformer3D + Qwen3-0.6B + AnimaLLMAdapter + Wan VAE), curated and RL-aligned end-to-end with the Gemini model stack.

## Training Pipeline
1. **Golden 2025–2026 Pure-2D Pixiv Dataset (`6,682` images)**:
   - `6,439` verified 2025–2026 pure-2D Pixiv artworks (`1,556` from 2026, `3,552` unique `@artist` tags preserved) curated from `nyanko-devs/danbooru2026`, strictly gated against 2.5D/CGI plastic via **`gemini-decision-2`**, deduplicated via **`gemini-embedding-2`**, and hybrid-captioned in native Anima syntax via **`gemini-3.5-flash-lite`**.
   - `243` surgical S-tier hard-pose / complex-hands / 2-character pure-2D illustrations synthesized with **`gemini-nano-banana-3`** conditioned on top-300 real Pixiv style references and gated by `gemini-decision-2`.
2. **Stage 1 — Joint 40-Layer Harmonization SFT + SPARE (HASTE Early-Stop)**:
   - High-rank DoRA across all 40 transformer blocks + low-LR `AnimaLLMAdapter` harmonization synchronizing Preview v1's 28 frozen base blocks with its 12 newly inserted blocks, guided by parameter-free **`SPARE`** affinity alignment on block 16/40 followed by pure Flow-Matching polish.
3. **Stage 2 — C2F-DiffusionNFT + COLORS Orthogonal RL**:
   - Online negative-aware Flow-Matching RL (**`DiffusionNFT`**, ICLR 2026 Oral) with **`C2F`** Coarse-to-Fine exploration (**`gemini-4-hydrogen`**), continuous multi-axis rewards from **`gemini-decision-2`**, **`gemini-embedding-2`** diversity protection, and **`COLORS`** orthogonal QR subspace projection (`arXiv:2612.17876`) over a balanced mix of OC scenes, verified `@artist` styles (`anima.mooshieblob.com`), and canonical characters (`animadex.net`).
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
