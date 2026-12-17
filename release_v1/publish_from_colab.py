"""Build the verified 928-key ComfyUI/Forge-Neo single-file checkpoint and publish Anima-Gem-2.9B v1 to Hugging Face.

Runs cleanly on a CPU-only Colab runtime (~10-12 GB RAM, 0 GPU units).
By default creates/updates the target repo as PRIVATE so you can visually inspect the rendered
Model Card on Hugging Face before flipping it to Public in repository settings.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.convert_to_comfyui import convert_diffusers_to_comfyui


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert & upload Anima-Gem-2.9B v1 to Hugging Face.")
    parser.add_argument("--repo-id", default="zamay/Anima-Gem-2.9B", help="Target HF model repo ID")
    parser.add_argument(
        "--diffusers-dir",
        default="/content/drive/MyDrive/anima_waifu_breakthrough/export/anima_gem_2.9b_v1/diffusers_merged",
    )
    parser.add_argument("--comfy-out", default="/content/Anima-Gem-2.9B-v1.safetensors")
    parser.add_argument("--skip-convert", action="store_true")
    parser.add_argument("--skip-diffusers-upload", action="store_true")
    parser.add_argument("--public", action="store_true", help="Make repo public immediately (default: private)")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN env var is required.")

    rel_dir = ROOT / "release_v1"
    diffusers_dir = Path(args.diffusers_dir)
    comfy_out = Path(args.comfy_out)

    if not args.skip_convert:
        convert_diffusers_to_comfyui(
            diffusers_dir=diffusers_dir,
            out_path=comfy_out,
            ref_schema_json=rel_dir / "ref_keys_928.json",
        )

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=not args.public, exist_ok=True)

    # 1) README, LICENSE, assets/, examples/ (skip ref_keys_928.json and this script)
    readme_text = (rel_dir / "README.md").read_text(encoding="utf-8")
    if args.repo_id != "zamay/Anima-Gem-2.9B":
        readme_text = readme_text.replace("zamay/Anima-Gem-2.9B", args.repo_id)
        (rel_dir / "README.md").write_text(readme_text, encoding="utf-8")

    print(f"Uploading Model Card, LICENSE, assets & examples -> {args.repo_id} ...")
    api.upload_folder(
        folder_path=str(rel_dir),
        repo_id=args.repo_id,
        repo_type="model",
        ignore_patterns=["ref_keys_928.json", "publish_from_colab.py", "__pycache__/*"],
        commit_message="Upload Anima-Gem-2.9B v1 Model Card, license, and showcase assets",
    )

    # 2) Verified 928-key ComfyUI/Forge-Neo single-file safetensors
    print(f"Uploading {comfy_out.name} -> {args.repo_id} ...")
    api.upload_file(
        path_or_fileobj=str(comfy_out),
        path_in_repo="Anima-Gem-2.9B-v1.safetensors",
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload verified 928-key ComfyUI/Forge-Neo Anima-Gem-2.9B-v1.safetensors (with bundled llm_adapter)",
    )

    # 3) Clean diffusers_merged/ (no __pycache__)
    if not args.skip_diffusers_upload:
        print(f"Uploading clean diffusers_merged/ -> {args.repo_id}/diffusers_merged ...")
        api.upload_folder(
            folder_path=str(diffusers_dir),
            path_in_repo="diffusers_merged",
            repo_id=args.repo_id,
            repo_type="model",
            ignore_patterns=["**/__pycache__/**", "__pycache__/*", "*.pyc"],
            commit_message="Upload merged Diffusers pipeline (diffusers_merged)",
        )

    print(f"\nDONE! Inspect your release at: https://huggingface.co/{args.repo_id}")
    if not args.public:
        print("Repo is currently PRIVATE — flip to Public in HF Settings once you verify the rendered card.")


if __name__ == "__main__":
    main()
