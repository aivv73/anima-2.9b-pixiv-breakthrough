"""Zero-touch Autopilot Runner for Google Colab (Anima-2.9B Pixiv 2D Breakthrough).

Run with ONE line in Colab:
    !git pull && python run_all.py

Features:
  - Auto-detects GPU VRAM (80GB vs 40GB) and picks optimal batch_size / grad_accum.
  - Auto-resumes / skips already completed stages on Google Drive.
  - Automatically uploads Stage 1 eval, Stage 1 checkpoint, Stage 2 eval, and final merged
    safetensors to `zamay/anima-2.9b-pixiv-v1` so progress can be monitored live from HF Hub!
  - Optionally releases Colab GPU runtime at the end (`--unassign-when-done`) to save Compute Units.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd: list[str], title: str) -> None:
    print(f"\n{'='*72}\n>>> {title}\n>>> {' '.join(cmd)}\n{'='*72}\n", flush=True)
    subprocess.run(cmd, check=True)


def detect_gpu_vram_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gb = props.total_memory / (1024**3)
            print(f"[Autopilot] Detected GPU: {props.name} ({gb:.1f} GB VRAM)", flush=True)
            return gb
    except Exception as e:
        print(f"[Autopilot] GPU detection fallback: {e}", flush=True)
    return 40.0


def main() -> None:
    parser = argparse.ArgumentParser(description="One-command Colab autopilot for Anima-2.9B Pixiv 2D Breakthrough.")
    parser.add_argument("--drive-root", default="/content/drive/MyDrive/anima_waifu_breakthrough")
    parser.add_argument("--data-dir", default="/content/golden_dataset")
    parser.add_argument("--hf-model-repo", default="zamay/anima-2.9b-pixiv-v1")
    parser.add_argument("--hf-dataset-repo", default="zamay/anima-2.9b-pixiv-dataset")
    parser.add_argument("--sft-epochs", type=int, default=2)
    parser.add_argument("--nft-prompts", type=int, default=800, help="Prompts for DiffusionNFT iter 1 (800 x 6 = 4,800 rollouts)")
    parser.add_argument("--skip-stage2", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    drive_root = Path(args.drive_root)
    data_dir = Path(args.data_dir)
    drive_root.mkdir(parents=True, exist_ok=True)

    # 0) Ensure dataset is unpacked in /content/golden_dataset
    if not (data_dir / "golden_captioned.jsonl").exists() or not (data_dir / "golden_webp").exists():
        print("[Autopilot] Downloading & unpacking zamay/anima-2.9b-pixiv-dataset from HF Hub...", flush=True)
        from huggingface_hub import snapshot_download
        import glob

        snapshot_download(
            repo_id=args.hf_dataset_repo,
            repo_type="dataset",
            local_dir=str(data_dir),
            token=os.environ.get("HF_TOKEN"),
        )
        if not (data_dir / "golden_webp").exists():
            for tp in sorted(glob.glob(str(data_dir / "shards" / "*.tar"))):
                subprocess.run(["tar", "-xf", tp, "-C", str(data_dir)], check=True)
    print(f"[Autopilot] Dataset verified at {data_dir}", flush=True)

    vram_gb = detect_gpu_vram_gb()
    if vram_gb >= 70.0:
        sft_bs, sft_ga = 8, 2
        nft_bs, nft_ga = 4, 4
        eval_bs = 6
        rollout_bs = 6
    else:
        sft_bs, sft_ga = 4, 4
        nft_bs, nft_ga = 2, 8
        eval_bs = 4
        rollout_bs = 3

    print(
        f"[Autopilot] Selected profile: SFT bs={sft_bs}x{sft_ga}, NFT bs={nft_bs}x{nft_ga}, "
        f"eval_bs={eval_bs}, rollout_bs={rollout_bs}",
        flush=True,
    )

    # Stage 0: Baseline Eval (skip if metrics.json already exists)
    base_eval_dir = drive_root / "eval" / "baseline"
    if not (base_eval_dir / "metrics.json").exists():
        run(
            [
                py,
                "eval/run_eval.py",
                "--run-name",
                "baseline_anima_2.9b",
                "--out-dir",
                str(base_eval_dir),
                "--batch-size",
                str(eval_bs),
                "--steps",
                "28",
                "--guidance-scale",
                "4.5",
            ],
            "Stage 0: Baseline Eval",
        )
    else:
        print(f"[Autopilot] Stage 0 baseline already exists at {base_eval_dir / 'metrics.json'} — skipping.", flush=True)

    # Upload baseline metrics immediately so we can inspect from HF
    if os.environ.get("HF_TOKEN"):
        run(
            [
                py,
                "train/upload_hf.py",
                "--repo-id",
                args.hf_model_repo,
                "--folder",
                str(base_eval_dir),
                "--path-in-repo",
                "eval_baseline",
                "--private",
                "--commit-message",
                "Upload Stage 0 Baseline Eval metrics & samples",
            ],
            "Sync Stage 0 Baseline Eval -> HF Hub",
        )

    # Stage 1: Joint 40-Layer Harmonization SFT + SPARE (Aug 2026) + spacepxl DetVal
    stage1_dir = drive_root / "checkpoints" / "stage1_sft_spare"
    stage1_final = stage1_dir / "final"
    if not (stage1_final / "transformer_lora").exists():
        # Auto-discover the latest saved step_XXXXX checkpoint (e.g. step_00400, step_00350, step_00200)
        latest_ckpt = None
        latest_step = 0
        if stage1_dir.exists():
            for cand in sorted(stage1_dir.glob("step_*")):
                if (cand / "transformer_lora").exists():
                    try:
                        st = int(cand.name.split("_", 1)[1])
                    except ValueError:
                        continue
                    if st > latest_step:
                        latest_step = st
                        latest_ckpt = cand

        if latest_ckpt is not None:
            # Resume from latest SPARE-harmonized checkpoint, SPARE=0.0 (HASTE early-stop), pure-FM polish
            skip_micro = latest_step * sft_ga
            print(
                f"[Autopilot] Resuming Stage 1 from {latest_ckpt} (step={latest_step}, "
                f"skip_micro_batches={skip_micro}, pure-FM polish, SPARE=0.0, lr=2.5e-5, save_every=50).",
                flush=True,
            )
            run(
                [
                    py,
                    "train/train_sft_harmonize.py",
                    "--manifest",
                    str(data_dir / "golden_captioned.jsonl"),
                    "--image-root",
                    str(data_dir / "golden_webp"),
                    "--cache-dir",
                    "/content/sft_latent_cache",
                    "--out-dir",
                    str(stage1_dir),
                    "--resume-from",
                    str(latest_ckpt),
                    "--skip-micro-batches",
                    str(skip_micro),
                    "--lr",
                    "2.5e-5",
                    "--llm-adapter-lr",
                    "5e-6",
                    "--spare-weight",
                    "0.0",
                    "--batch-size",
                    str(sft_bs),
                    "--grad-accum",
                    str(sft_ga),
                    "--epochs",
                    "1",
                    "--val-size",
                    "64",
                    "--val-every",
                    "100",
                    "--save-every",
                    "50",
                ],
                f"Stage 1 (Phase 2): Pure Flow-Matching Polish from step_{latest_step:05d} -> Full Epoch 1",
            )
        else:
            run(
                [
                    py,
                    "train/train_sft_harmonize.py",
                    "--manifest",
                    str(data_dir / "golden_captioned.jsonl"),
                    "--image-root",
                    str(data_dir / "golden_webp"),
                    "--cache-dir",
                    "/content/sft_latent_cache",
                    "--out-dir",
                    str(stage1_dir),
                    "--lora-rank",
                    "64",
                    "--lora-alpha",
                    "64",
                    "--lr",
                    "3.5e-5",
                    "--llm-adapter-lr",
                    "8e-6",
                    "--spare-weight",
                    "0.015",
                    "--spare-layer",
                    "16",
                    "--spare-stop-frac",
                    "0.50",
                    "--batch-size",
                    str(sft_bs),
                    "--grad-accum",
                    str(sft_ga),
                    "--epochs",
                    "1",
                    "--val-size",
                    "64",
                    "--val-every",
                    "100",
                    "--save-every",
                    "50",
                ],
                "Stage 1: 40-Layer Harmonization SFT + SPARE (1 Epoch)",
            )
    else:
        print(f"[Autopilot] Stage 1 final checkpoint already exists at {stage1_final} — skipping.", flush=True)

    # Stage 1 Blind Pairwise Eval vs Baseline
    s1_eval_dir = drive_root / "eval" / "stage1_sft_spare"
    if not (s1_eval_dir / "metrics.json").exists():
        run(
            [
                py,
                "eval/run_eval.py",
                "--run-name",
                "stage1_sft_spare",
                "--lora-path",
                str(stage1_final),
                "--baseline-dir",
                str(base_eval_dir),
                "--out-dir",
                str(s1_eval_dir),
                "--batch-size",
                str(eval_bs),
                "--steps",
                "28",
                "--guidance-scale",
                "4.5",
            ],
            "Stage 1 Blind Pairwise Eval vs Baseline",
        )

    if os.environ.get("HF_TOKEN"):
        run(
            [
                py,
                "train/upload_hf.py",
                "--repo-id",
                args.hf_model_repo,
                "--folder",
                str(s1_eval_dir),
                "--path-in-repo",
                "eval_stage1_sft_spare",
                "--private",
                "--commit-message",
                "Upload Stage 1 SFT+SPARE blind eval vs baseline",
            ],
            "Sync Stage 1 Eval -> HF Hub",
        )
        run(
            [
                py,
                "train/upload_hf.py",
                "--repo-id",
                args.hf_model_repo,
                "--folder",
                str(stage1_final),
                "--path-in-repo",
                "checkpoints/stage1_sft_spare",
                "--private",
                "--commit-message",
                "Backup Stage 1 SFT+SPARE DoRA checkpoint",
            ],
            "Backup Stage 1 Checkpoint -> HF Hub",
        )

    if args.skip_stage2:
        print("[Autopilot] --skip-stage2 set; stopping cleanly after Stage 1.", flush=True)
        return

    # Stage 2A: C2F (arXiv:2612.17983) On-Policy Rollouts + Gemini Decision-2 Continuous Rewards
    # Prefer repo's enriched dpo_prompts_1500.json (60% OC / 20% @artist / 10% character / 10% char+@artist)
    repo_rl_prompts = ROOT / "data" / "dpo_prompts_1500.json"
    rl_prompts_path = repo_rl_prompts if repo_rl_prompts.exists() else (data_dir / "dpo_prompts_1500.json")
    nft_dir = drive_root / "nft_iter1"
    run(
        [
            py,
            "train/generate_nft_rollouts.py",
            "--prompts",
            str(rl_prompts_path),
            "--out-dir",
            str(nft_dir),
            "--prev-ckpt",
            str(stage1_final),
            "--k-rollouts",
            "6",
            "--batch-size",
            str(rollout_bs),
            "--steps",
            "26",
            "--c2f-explore",
            "--use-diversity",
            "--workers",
            "8",
            "--limit",
            str(args.nft_prompts),
        ],
        f"Stage 2A: C2F-DiffusionNFT Rollouts ({args.nft_prompts} prompts x 6)",
    )

    # Stage 2B: DiffusionNFT (ICLR 2026 Oral) + COLORS Orthogonal LoRA Subspaces (arXiv:2612.17876)
    stage2_dir = drive_root / "checkpoints" / "stage2_nft_iter1"
    stage2_final = stage2_dir / "final"
    if not (stage2_final / "transformer_lora").exists():
        run(
            [
                py,
                "train/train_diffusion_nft.py",
                "--rollouts",
                str(nft_dir / "nft_rollouts.jsonl"),
                "--cache-dir",
                "/content/nft_iter1_cache",
                "--out-dir",
                str(stage2_dir),
                "--prev-ckpt",
                str(stage1_final),
                "--lora-rank",
                "64",
                "--lora-alpha",
                "64",
                "--beta-nft",
                "1.0",
                "--kl-weight",
                "0.05",
                "--colors-ortho",
                "--lr",
                "2.5e-5",
                "--batch-size",
                str(nft_bs),
                "--grad-accum",
                str(nft_ga),
                "--epochs",
                "1",
                "--save-every",
                "100",
            ],
            "Stage 2B: DiffusionNFT + COLORS Orthogonal RL",
        )

    # Stage 3: Merge, Final Blind Eval vs Baseline & Upload Final Model to HF Hub
    export_dir = drive_root / "export" / "anima_gem_2.9b_v1"
    if not (export_dir / "Anima-Gem-2.9B-v1.safetensors").exists():
        run(
            [
                py,
                "train/export_model.py",
                "--checkpoints",
                str(stage1_final),
                str(stage2_final),
                "--out-dir",
                str(export_dir),
            ],
            "Stage 3A: Merge Stage 1 + Stage 2 -> Diffusers & Single-File Safetensors",
        )

    final_eval_dir = drive_root / "eval" / "final_v1"
    if not (final_eval_dir / "metrics.json").exists():
        run(
            [
                py,
                "eval/run_eval.py",
                "--run-name",
                "Anima-Gem-2.9B-v1",
                "--model-id",
                str(export_dir / "diffusers_merged"),
                "--baseline-dir",
                str(base_eval_dir),
                "--out-dir",
                str(final_eval_dir),
                "--batch-size",
                str(eval_bs),
                "--steps",
                "28",
                "--guidance-scale",
                "4.5",
            ],
            "Stage 3B: Final Blind Pairwise Eval vs Baseline",
        )

    if os.environ.get("HF_TOKEN"):
        run(
            [
                py,
                "train/upload_hf.py",
                "--repo-id",
                args.hf_model_repo,
                "--folder",
                str(export_dir),
                "--eval-metrics",
                str(final_eval_dir / "metrics.json"),
                "--private",
                "--commit-message",
                "Upload final Anima-Gem-2.9B v1 (Stage 1 SPARE SFT + Stage 2 C2F-DiffusionNFT + COLORS)",
            ],
            "Stage 3C: Upload Final Model -> zamay/anima-2.9b-pixiv-v1",
        )
        run(
            [
                py,
                "train/upload_hf.py",
                "--repo-id",
                args.hf_model_repo,
                "--folder",
                str(final_eval_dir),
                "--path-in-repo",
                "eval_final_v1",
                "--private",
                "--commit-message",
                "Upload Final Blind Pairwise Eval report & samples",
            ],
            "Stage 3D: Upload Final Eval Report -> zamay/anima-2.9b-pixiv-v1",
        )

    print("\n=== ALL STAGES COMPLETE! Model & evals live on https://huggingface.co/zamay/anima-2.9b-pixiv-v1 ===", flush=True)


if __name__ == "__main__":
    main()
