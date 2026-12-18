"""Resumable two-stage Colab autopilot for `Anima-Gem-2.9B v2`.

Base: `SilvermoonMix-Anima29B-Evolved-V2.3.safetensors` + frozen `la2b_0.75_adapter.pt`
      (`0.75 * circlestone-labs/Anima base-v1.0 + 0.25 * Anima-2.9B` `llm_adapter`, `lr=0`).

Stages (`--stage`):
  - `stage1` (default): Surgical Stage 1 SFT on `data/v2_sft_manifest.jsonl` (3,066 strictly
    full-scene, pure-2D, low-artifact images; split MLP r=64 / Attn r=16; early blocks 1.3x LR;
    attn 0.35x LR; frozen `llm_adapter`; 25% hires buckets; 20% NL-only / 15% tag-only caption
    dropout; outer-border MSE mask) + eval of `step_00100` & `final` on `civitai_24` (vs Nova
    Orange v7 and Silvermoon+la2b 0.75) and `final` on `knowledge_24`.
  - `stage2`: C2F-DiffusionNFT rollouts (`data/v2_rl_prompts_600.json`, `--reward-profile v2`
    boosting Comp/Light 0.22, Face 0.24, Hands 0.24, Artf penalty 0.30, Anat penalty 0.40) +
    DiffusionNFT training (`COLORS` orthogonal protection, `kl_weight=0.06`, `r=32/16`) +
    verified 928-key `Anima-Gem-2.9B-v2.safetensors` export + eval on `civitai_24` & `knowledge_24`.
  - `all`: Runs `stage1`, auto-selects the best Stage 1 checkpoint (or bare base if Stage 1 drops
    below baseline `0.440`), and runs `stage2`.

Uses local `/tmp` SQLite caches (never Google Drive FUSE) and local `/content` caches for fast I/O.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SILVERMOON_URL = (
    "https://huggingface.co/silvermoong/SilvermoonMix-Anima-Evolved/resolve/main/"
    "SilvermoonMix-Anima29B-Evolved-V2.3.safetensors"
)
BASE_MODEL_ID = "CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers"
BASELINE_CIV24_COMPOSITE = 0.4430  # silvermoon_la2b_0.75 Euler CFG 4.5 + neg


def run(cmd: List[str], title: str) -> None:
    print(f"\n{'=' * 74}\n>>> {title}\n>>> {' '.join(cmd)}\n{'=' * 74}\n", flush=True)
    subprocess.run(cmd, check=True)


def detect_gpu_vram_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gb = props.total_memory / (1024 ** 3)
            print(f"[v2] Detected GPU: {props.name} ({gb:.1f} GB VRAM)", flush=True)
            return gb
    except Exception as exc:
        print(f"[v2] GPU detection fallback: {exc}", flush=True)
    return 40.0


def ensure_dataset(data_dir: Path, hf_dataset_repo: str) -> None:
    if (data_dir / "golden_webp").exists() and any((data_dir / "golden_webp").iterdir()):
        print(f"[v2] Dataset verified at {data_dir / 'golden_webp'}", flush=True)
        return
    print(f"[v2] Downloading & unpacking {hf_dataset_repo} -> {data_dir} ...", flush=True)
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=hf_dataset_repo,
        repo_type="dataset",
        local_dir=str(data_dir),
        token=os.environ.get("HF_TOKEN") or None,
    )
    if not (data_dir / "golden_webp").exists():
        for tp in sorted(glob.glob(str(data_dir / "shards" / "*.tar"))):
            subprocess.run(["tar", "-xf", tp, "-C", str(data_dir)], check=True)
    print(f"[v2] Dataset ready at {data_dir / 'golden_webp'}", flush=True)


def ensure_silvermoon(ckpt_path: Path) -> Path:
    from eval.bench_civitai_rivals import download_checkpoint

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    download_checkpoint(SILVERMOON_URL, ckpt_path)
    return ckpt_path


def _extract_pw_summary(metrics_path: Path) -> Optional[Dict]:
    if not metrics_path.exists():
        return None
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    per = data.get("per_item", {})
    margins = [v["pairwise"]["margin"] for v in per.values() if "pairwise" in v]
    if not margins:
        return None
    n = len(margins)
    wins = sum(1 for x in margins if x > 0.0)
    subs = {}
    for axis in ("overall_winner", "anatomy_winner", "aesthetic_2d_winner"):
        am = [
            v["pairwise"]["sub_winners"][axis]["p_a"] - v["pairwise"]["sub_winners"][axis]["p_b"]
            for v in per.values()
            if axis in v.get("pairwise", {}).get("sub_winners", {})
        ]
        if am:
            subs[axis] = {
                "wins": sum(1 for x in am if x > 0.0),
                "n": len(am),
                "margin": round(sum(am) / len(am), 4),
            }
    return {
        "wins": wins,
        "n": n,
        "win_rate": round(wins / n, 4),
        "margin": round(sum(margins) / n, 4),
        "sub_winners": subs,
    }


def _summarize_run(metrics_path: Path) -> Dict:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    s = data["summary"]
    out = {
        "composite": round(s["mean_composite_reward"], 4),
        "num_scored": s["num_scored"],
        "by_category": {k: round(v, 4) for k, v in s["by_category"].items()},
        "scores": {k: round(v, 4) for k, v in s["mean_scores"].items()},
        "defects": {k: round(v, 4) for k, v in s["mean_defects"].items()},
    }
    cats = s["by_category"]
    if "natural_language" in cats:
        non_nl = [v for k, v in cats.items() if k != "natural_language"]
        out["excl_nl"] = round(sum(non_nl) / max(len(non_nl), 1), 4)
        out["nl"] = round(cats["natural_language"], 4)
    pw = _extract_pw_summary(metrics_path)
    if pw:
        out["pairwise"] = pw
    return out


def eval_with_extra_pairwise(
    run_name: str,
    prompts_path: Path,
    out_dir: Path,
    primary_anchor: Optional[Path],
    secondary_anchor: Optional[Path],
    secondary_name: str,
    comfy_ckpt: Path,
    llm_adapter_pt: Optional[Path],
    lora_path: Optional[Path],
    eval_bs: int,
    cache_db: str,
) -> Dict:
    """Generate (if missing) + score + pairwise against primary anchor, plus score-only secondary pairwise."""
    py = sys.executable
    if not (out_dir / "metrics.json").exists():
        cmd = [
            py, str(ROOT / "eval" / "run_eval.py"),
            "--run-name", run_name,
            "--prompts", str(prompts_path),
            "--out-dir", str(out_dir),
            "--comfy-ckpt", str(comfy_ckpt),
            "--batch-size", str(eval_bs),
            "--steps", "28",
            "--guidance-scale", "4.5",
            "--cache-db", cache_db,
        ]
        if llm_adapter_pt is not None:
            cmd += ["--llm-adapter-pt", str(llm_adapter_pt)]
        if lora_path is not None:
            cmd += ["--lora-path", str(lora_path)]
        if primary_anchor is not None and (primary_anchor / "images").exists():
            cmd += ["--baseline-dir", str(primary_anchor)]
        run(cmd, f"Eval: {run_name}")
    else:
        print(f"[v2] Eval already exists: {out_dir / 'metrics.json'} — skipping.", flush=True)

    summary = _summarize_run(out_dir / "metrics.json")

    if secondary_anchor is not None and (secondary_anchor / "images").exists():
        sec_metrics = out_dir / f"metrics_vs_{secondary_name}.json"
        if not sec_metrics.exists():
            # Use a /tmp symlink so Google Drive FUSE never rejects symlink creation
            tmp_dir = Path(f"/tmp/v2_pw_{run_name}_vs_{secondary_name}")
            if tmp_dir.exists() or tmp_dir.is_symlink():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            os.symlink(str((out_dir / "images").resolve()), str(tmp_dir / "images"))
            run(
                [
                    py, str(ROOT / "eval" / "run_eval.py"),
                    "--run-name", f"{run_name}_vs_{secondary_name}",
                    "--prompts", str(prompts_path),
                    "--out-dir", str(tmp_dir),
                    "--baseline-dir", str(secondary_anchor),
                    "--score-only",
                    "--cache-db", cache_db,
                ],
                f"Pairwise: {run_name} vs {secondary_name}",
            )
            shutil.copy2(tmp_dir / "metrics.json", sec_metrics)
            shutil.rmtree(tmp_dir, ignore_errors=True)
        pw2 = _extract_pw_summary(sec_metrics)
        if pw2:
            summary[f"vs_{secondary_name}"] = pw2
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Autopilot runner for Anima-Gem-2.9B v2.")
    parser.add_argument("--stage", choices=("stage1", "stage2", "all"), default="stage1")
    parser.add_argument("--drive-root", default="/content/drive/MyDrive/anima_waifu_breakthrough")
    parser.add_argument("--v2-dir", default=None, help="Override v2 output dir (default <drive-root>/v2_run)")
    parser.add_argument("--data-dir", default="/content/golden_dataset")
    parser.add_argument("--hf-dataset-repo", default="zamay/anima-2.9b-pixiv-dataset")
    parser.add_argument("--silvermoon-ckpt", default="/content/rivals_v2/SilvermoonMix-Anima29B-Evolved-V2.3.safetensors")
    parser.add_argument("--llm-adapter-pt", default=None, help="Default <drive-root>/eval/silv_la2b_verify/la2b_0.75_adapter.pt")
    # Stage 1 SFT knobs
    parser.add_argument("--sft-epochs", type=int, default=1)
    parser.add_argument("--sft-max-steps", type=int, default=0)
    parser.add_argument("--sft-lr", type=float, default=1.5e-5)
    parser.add_argument("--sft-rank", type=int, default=64)
    parser.add_argument("--sft-attn-rank", type=int, default=16)
    parser.add_argument("--sft-attn-lr-mult", type=float, default=0.35)
    parser.add_argument("--sft-early-lr-mult", type=float, default=1.30)
    parser.add_argument("--sft-hires-frac", type=float, default=0.25)
    parser.add_argument("--sft-nl-only-prob", type=float, default=0.20)
    parser.add_argument("--sft-tag-only-prob", type=float, default=0.15)
    parser.add_argument("--sft-border-mask-weight", type=float, default=0.25)
    parser.add_argument("--sft-save-every", type=int, default=100)
    # Stage 2 NFT knobs
    parser.add_argument("--nft-base", default="auto", help="'auto' (best Stage 1 or base), 'none' (bare Silvermoon+la2b), or path to checkpoint dir")
    parser.add_argument("--nft-prompts", type=int, default=400, help="Prompts from data/v2_rl_prompts_600.json (400 x 6 = 2,400 rollouts)")
    parser.add_argument("--nft-rank", type=int, default=32)
    parser.add_argument("--nft-attn-rank", type=int, default=16)
    parser.add_argument("--nft-lr", type=float, default=1.5e-5)
    parser.add_argument("--nft-attn-lr-mult", type=float, default=0.40)
    parser.add_argument("--nft-early-lr-mult", type=float, default=1.20)
    parser.add_argument("--nft-late-cv-lr-mult", type=float, default=1.0, help="Extra LR mult on blocks >= late-blocks-start attn2.to_v")
    parser.add_argument("--nft-late-blocks-start", type=int, default=30)
    parser.add_argument("--nft-no-dora", action="store_true", help="Train pure LoRA without DoRA magnitude vector")
    parser.add_argument("--nft-kl-weight", type=float, default=0.06)
    parser.add_argument("--nft-beta", type=float, default=1.0)
    parser.add_argument("--nft-epochs", type=int, default=1)
    parser.add_argument("--nft-save-every", type=int, default=50)
    parser.add_argument("--nft-tag", default="", help="Optional suffix to isolate ckpt/export/eval dirs (e.g. 'purelora350')")
    parser.add_argument("--nft-eval-steps", nargs="*", default=[], help="Optional intermediate step dirs to also eval on civitai_24 (e.g. step_00080 step_00160)")
    parser.add_argument("--no-c2f", action="store_true")
    parser.add_argument("--no-diversity", action="store_true")
    parser.add_argument("--unassign-when-done", action="store_true")
    args = parser.parse_args()

    if not os.environ.get("GEMINI_API_KEY", "").strip():
        raise RuntimeError("GEMINI_API_KEY env var is required for Decision-2 eval & RL rollouts.")

    py = sys.executable
    drive_root = Path(args.drive_root)
    v2_dir = Path(args.v2_dir) if args.v2_dir else (drive_root / "v2_run")
    v2_dir.mkdir(parents=True, exist_ok=True)

    la_pt = Path(args.llm_adapter_pt) if args.llm_adapter_pt else (
        drive_root / "eval" / "silv_la2b_verify" / "la2b_0.75_adapter.pt"
    )
    if not la_pt.exists():
        raise FileNotFoundError(f"Missing required la2b_0.75 adapter: {la_pt}")

    vram_gb = detect_gpu_vram_gb()
    if vram_gb >= 70.0:
        sft_bs, sft_hbs, sft_ga = 8, 4, 2
        nft_bs, nft_ga = 4, 4
        eval_bs, rollout_bs = 6, 6
    else:
        sft_bs, sft_hbs, sft_ga = 4, 2, 4
        nft_bs, nft_ga = 2, 8
        eval_bs, rollout_bs = 4, 3
    print(
        f"[v2] Profile: SFT bs={sft_bs} (hires={sft_hbs}) x ga={sft_ga} | "
        f"NFT bs={nft_bs} x ga={nft_ga} | eval_bs={eval_bs} | rollout_bs={rollout_bs}",
        flush=True,
    )

    silvermoon = ensure_silvermoon(Path(args.silvermoon_ckpt))

    prompts_civ = ROOT / "eval" / "prompts_civitai_anima_24.json"
    prompts_kn = ROOT / "eval" / "prompts_anima_knowledge.json"
    anchor_nova = drive_root / "eval" / "civitai_24" / "nova_orange_am_v7"
    anchor_silv = drive_root / "eval" / "civitai_24_la2b" / "silvermoon_la2b_0.75"
    anchor_kn_silv = drive_root / "eval" / "silv_la2b_verify" / "knowledge_silv_la2b_0.75"
    eval_cache_db = "/tmp/v2_eval_decision_cache.sqlite"

    summary_path = v2_dir / "v2_summary.json"
    summary: Dict = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    sft_dir = v2_dir / "ckpt_stage1_sft"
    eval_root = v2_dir / "eval"

    # ---------------- STAGE 1: SURGICAL SFT ----------------
    if args.stage in ("stage1", "all"):
        ensure_dataset(Path(args.data_dir), args.hf_dataset_repo)
        manifest = ROOT / "data" / "v2_sft_manifest.jsonl"
        assert manifest.exists(), f"Missing {manifest}"
        if not (sft_dir / "final" / "transformer_lora").exists():
            cmd = [
                py, str(ROOT / "train" / "train_sft_harmonize.py"),
                "--manifest", str(manifest),
                "--image-root", str(Path(args.data_dir) / "golden_webp"),
                "--out-dir", str(sft_dir),
                "--cache-dir", "/content/v2_sft_cache",
                "--model-id", BASE_MODEL_ID,
                "--comfy-ckpt", str(silvermoon),
                "--llm-adapter-pt", str(la_pt),
                "--freeze-llm-adapter",
                "--lora-rank", str(args.sft_rank),
                "--attn-rank", str(args.sft_attn_rank),
                "--lora-alpha", str(args.sft_rank),
                "--lr", str(args.sft_lr),
                "--attn-lr-mult", str(args.sft_attn_lr_mult),
                "--early-lr-mult", str(args.sft_early_lr_mult),
                "--early-blocks", "13",
                "--batch-size", str(sft_bs),
                "--hires-batch-size", str(sft_hbs),
                "--grad-accum", str(sft_ga),
                "--epochs", str(args.sft_epochs),
                "--max-steps", str(args.sft_max_steps),
                "--hires-frac", str(args.sft_hires_frac),
                "--nl-only-prob", str(args.sft_nl_only_prob),
                "--tag-only-prob", str(args.sft_tag_only_prob),
                "--border-mask-weight", str(args.sft_border_mask_weight),
                "--spare-weight", "0.0",
                "--val-size", "64",
                "--val-every", "50",
                "--save-every", str(args.sft_save_every),
            ]
            run(cmd, "Stage 1: Surgical MLP-Weighted SFT (v2)")
        else:
            print(f"[v2] Stage 1 final checkpoint exists at {sft_dir / 'final'} — skipping training.", flush=True)

        # Eval Stage 1 candidates on civitai_24
        s1_cands: List[tuple[str, Path]] = []
        for sub in ("step_00100", "step_00200", "final"):
            p = sft_dir / sub
            if (p / "transformer_lora").exists():
                s1_cands.append((sub, p))
        best_s1_name, best_s1_comp = "none", BASELINE_CIV24_COMPOSITE - 0.003
        for sub, ckpt_p in s1_cands:
            res = eval_with_extra_pairwise(
                run_name=f"v2_sft_{sub}_civ24",
                prompts_path=prompts_civ,
                out_dir=eval_root / f"sft_{sub}_civ24",
                primary_anchor=anchor_nova,
                secondary_anchor=anchor_silv,
                secondary_name="silv_la2b",
                comfy_ckpt=silvermoon,
                llm_adapter_pt=la_pt,
                lora_path=ckpt_p,
                eval_bs=eval_bs,
                cache_db=eval_cache_db,
            )
            summary[f"sft_{sub}_civ24"] = res
            if res["composite"] > best_s1_comp:
                best_s1_comp = res["composite"]
                best_s1_name = sub

        # Eval Stage 1 final (and best if different) on knowledge_24
        kn_targets = ["final"]
        if best_s1_name not in ("none", "final"):
            kn_targets.append(best_s1_name)
        for sub in kn_targets:
            ckpt_p = sft_dir / sub
            if (ckpt_p / "transformer_lora").exists():
                summary[f"sft_{sub}_knowledge24"] = eval_with_extra_pairwise(
                    run_name=f"v2_sft_{sub}_knowledge24",
                    prompts_path=prompts_kn,
                    out_dir=eval_root / f"sft_{sub}_knowledge24",
                    primary_anchor=anchor_kn_silv,
                    secondary_anchor=drive_root / "eval" / "knowledge_final_v1",
                    secondary_name="gem_v1",
                    comfy_ckpt=silvermoon,
                    llm_adapter_pt=la_pt,
                    lora_path=ckpt_p,
                    eval_bs=eval_bs,
                    cache_db=eval_cache_db,
                )

        summary["stage1_best_auto"] = {
            "name": best_s1_name,
            "composite": round(BASELINE_CIV24_COMPOSITE if best_s1_name == "none" else best_s1_comp, 4),
            "baseline": BASELINE_CIV24_COMPOSITE,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n[v2] Stage 1 summary saved to {summary_path}:\n{json.dumps(summary['stage1_best_auto'], indent=2)}", flush=True)

    # ---------------- STAGE 2: C2F-DIFFUSIONNFT + COLORS ----------------
    if args.stage in ("stage2", "all"):
        prev_ckpt: Optional[Path] = None
        if args.nft_base == "none":
            prev_ckpt = None
        elif args.nft_base == "auto":
            best = summary.get("stage1_best_auto", {}).get("name")
            if best and best != "none" and (sft_dir / best / "transformer_lora").exists():
                prev_ckpt = sft_dir / best
            elif (sft_dir / "final" / "transformer_lora").exists():
                prev_ckpt = sft_dir / "final"
        else:
            prev_ckpt = Path(args.nft_base)
            assert (prev_ckpt / "transformer_lora").exists(), f"Invalid --nft-base: {prev_ckpt}"
        print(f"[v2] Stage 2 starting adapter: {prev_ckpt or 'NONE (bare Silvermoon+la2b_0.75)'}", flush=True)

        rollout_dir = v2_dir / "nft_rollouts"
        rollout_jsonl = rollout_dir / "nft_rollouts.jsonl"
        rcmd = [
            py, str(ROOT / "train" / "generate_nft_rollouts.py"),
            "--prompts", str(ROOT / "data" / "v2_rl_prompts_600.json"),
            "--out-dir", str(rollout_dir),
            "--model-id", BASE_MODEL_ID,
            "--comfy-ckpt", str(silvermoon),
            "--llm-adapter-pt", str(la_pt),
            "--reward-profile", "v2",
            "--k-rollouts", "6",
            "--batch-size", str(rollout_bs),
            "--steps", "26",
            "--limit", str(args.nft_prompts),
            "--cache-db", "/tmp/v2_nft_decision_cache.sqlite",
        ]
        if prev_ckpt is not None:
            rcmd += ["--prev-ckpt", str(prev_ckpt)]
        if not args.no_c2f:
            rcmd.append("--c2f-explore")
        if not args.no_diversity:
            rcmd += ["--use-diversity", "--diversity-weight", "0.10"]
        run(rcmd, f"Stage 2a: Generate C2F-DiffusionNFT Rollouts ({args.nft_prompts} prompts)")

        tag = args.nft_tag.strip()
        tag_sfx = f"_{tag}" if tag else ""
        nft_dir = v2_dir / f"ckpt_stage2_nft{tag_sfx}"
        if not (nft_dir / "final" / "transformer_lora").exists():
            ncmd = [
                py, str(ROOT / "train" / "train_diffusion_nft.py"),
                "--rollouts", str(rollout_jsonl),
                "--out-dir", str(nft_dir),
                "--cache-dir", "/content/v2_nft_cache",
                "--model-id", BASE_MODEL_ID,
                "--comfy-ckpt", str(silvermoon),
                "--llm-adapter-pt", str(la_pt),
                "--lora-rank", str(args.nft_rank),
                "--attn-rank", str(args.nft_attn_rank),
                "--lora-alpha", str(args.nft_rank),
                "--lr", str(args.nft_lr),
                "--attn-lr-mult", str(args.nft_attn_lr_mult),
                "--early-lr-mult", str(args.nft_early_lr_mult),
                "--late-cv-lr-mult", str(args.nft_late_cv_lr_mult),
                "--late-blocks-start", str(args.nft_late_blocks_start),
                "--beta-nft", str(args.nft_beta),
                "--kl-weight", str(args.nft_kl_weight),
                "--batch-size", str(nft_bs),
                "--grad-accum", str(nft_ga),
                "--epochs", str(args.nft_epochs),
                "--save-every", str(args.nft_save_every),
            ]
            if args.nft_no_dora:
                ncmd.append("--no-dora")
            if prev_ckpt is not None:
                ncmd += ["--prev-ckpt", str(prev_ckpt), "--colors-ortho"]
            mode_lbl = "Pure LoRA" if args.nft_no_dora else "DoRA"
            run(ncmd, f"Stage 2b: Train DiffusionNFT ({mode_lbl}, tag={tag or 'default'})")
        else:
            print(f"[v2] Stage 2 final checkpoint exists at {nft_dir / 'final'} — skipping training.", flush=True)

        # Optional intermediate epoch checkpoint evals on civitai_24 (adapter-only, fast check for peak epoch)
        final_step = None
        final_meta = nft_dir / "final" / "train_meta.json"
        if final_meta.exists():
            try:
                final_step = int(json.loads(final_meta.read_text(encoding="utf-8")).get("step", 0))
            except Exception:
                final_step = None
        for sub in args.nft_eval_steps:
            ckpt_p = nft_dir / sub
            if not (ckpt_p / "transformer_lora").exists():
                print(f"[v2] Intermediate step {sub} not found in {nft_dir} — skipping.", flush=True)
                continue
            if final_step is not None and sub.startswith("step_"):
                try:
                    if abs(int(sub.split("_", 1)[1]) - final_step) <= 5:
                        print(f"[v2] Skipping {sub} (within 5 steps of final={final_step}).", flush=True)
                        continue
                except ValueError:
                    pass
            if prev_ckpt is None:
                key = f"v2{tag_sfx}_{sub}_civ24"
                summary[key] = eval_with_extra_pairwise(
                    run_name=key,
                    prompts_path=prompts_civ,
                    out_dir=eval_root / key,
                    primary_anchor=anchor_nova,
                    secondary_anchor=anchor_silv,
                    secondary_name="silv_la2b",
                    comfy_ckpt=silvermoon,
                    llm_adapter_pt=la_pt,
                    lora_path=ckpt_p,
                    eval_bs=eval_bs,
                    cache_db=eval_cache_db,
                )
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        # Export verified 928-key single-file checkpoint and evaluate THAT exact file!
        export_dir = v2_dir / f"export_v2{tag_sfx}"
        out_filename = f"Anima-Gem-2.9B-v2-{tag}.safetensors" if tag else "Anima-Gem-2.9B-v2.safetensors"
        out_st = export_dir / out_filename
        if not out_st.exists():
            ckpts = ([str(prev_ckpt)] if prev_ckpt is not None else []) + [str(nft_dir / "final")]
            run(
                [
                    py, str(ROOT / "train" / "export_model.py"),
                    "--model-id", BASE_MODEL_ID,
                    "--comfy-ckpt", str(silvermoon),
                    "--llm-adapter-pt", str(la_pt),
                    "--checkpoints", *ckpts,
                    "--out-dir", str(export_dir),
                    "--out-filename", out_filename,
                ],
                f"Stage 2c: Export Verified 928-Key {out_filename}",
            )

        civ_key = f"v2{tag_sfx}_final_civ24"
        kn_key = f"v2{tag_sfx}_final_knowledge24"
        summary[civ_key] = eval_with_extra_pairwise(
            run_name=civ_key,
            prompts_path=prompts_civ,
            out_dir=eval_root / civ_key,
            primary_anchor=anchor_nova,
            secondary_anchor=anchor_silv,
            secondary_name="silv_la2b",
            comfy_ckpt=out_st,
            llm_adapter_pt=None,  # already bundled inside exported 928-key safetensors!
            lora_path=None,
            eval_bs=eval_bs,
            cache_db=eval_cache_db,
        )
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary[kn_key] = eval_with_extra_pairwise(
            run_name=kn_key,
            prompts_path=prompts_kn,
            out_dir=eval_root / kn_key,
            primary_anchor=anchor_kn_silv,
            secondary_anchor=drive_root / "eval" / "knowledge_final_v1",
            secondary_name="gem_v1",
            comfy_ckpt=out_st,
            llm_adapter_pt=None,
            lora_path=None,
            eval_bs=eval_bs,
            cache_db=eval_cache_db,
        )
        summary[f"v2{tag_sfx}_base_used"] = str(prev_ckpt) if prev_ckpt else "none"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n[v2] Final summary saved to {summary_path}", flush=True)

    print("\n=== v2 RUN COMPLETE ===")
    print(json.dumps({k: v.get("composite", v) if isinstance(v, dict) else v for k, v in summary.items()}, indent=2))

    if args.unassign_when_done:
        try:
            from google.colab import runtime  # type: ignore

            print("[v2] Unassigning Colab runtime to save compute units...", flush=True)
            runtime.unassign()
        except Exception as exc:
            print(f"[v2] Could not unassign runtime: {exc}", flush=True)


if __name__ == "__main__":
    main()
