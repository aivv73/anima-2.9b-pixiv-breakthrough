"""Head-to-head benchmark of Anima-Gem-2.9B vs Base & top rival Anima-2.9B checkpoints.

Loads the base Anima-2.9B Diffusers pipeline (Qwen3-0.6B + Wan VAE + scheduler) ONCE,
generates all images for each model by swapping the transformer + bundled llm_adapter
weights in place from single-file ComfyUI/Forge-Neo `.safetensors` (deleting each 5.8 GB
file right after generation to save disk), and then scores every run + blind pairwise
comparisons against `anima_gem_v1` via `eval/run_eval.py --score-only`.

100% resumable: skips any model whose `images/*.png` or `metrics.json` are already complete.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Note: base_anima_2.9b runs FIRST while untouched base Diffusers weights are loaded.
MODEL_SPECS: List[Dict[str, Optional[str]]] = [
    {
        "name": "base_anima_2.9b",
        "label": "Base Anima-2.9B",
        "url": None,
    },
    {
        "name": "anima_gem_v1",
        "label": "Anima-Gem-2.9B v1 (ours, HF)",
        "url": "https://huggingface.co/zamay/Anima-Gem-2.9B/resolve/main/Anima-Gem-2.9B-v1.safetensors",
    },
    {
        "name": "silvermoon_v2.3",
        "label": "SilvermoonMix-Evolved V2.3",
        "url": "https://huggingface.co/silvermoong/SilvermoonMix-Anima-Evolved/resolve/main/SilvermoonMix-Anima29B-Evolved-V2.3.safetensors",
    },
    {
        "name": "nova_orange_am_v7",
        "label": "Nova Orange AM v7.0",
        "url": "https://civitai.com/api/download/models/3511589",
    },
    {
        "name": "anima_delta_mix_v8",
        "label": "Anima Delta Mix v8.0",
        "url": "https://civitai.com/api/download/models/3485184",
    },
    {
        "name": "nova_anime_al_v8",
        "label": "Nova Anime AL v8.0",
        "url": "https://civitai.com/api/download/models/3496613",
    },
]

DEFAULT_MODELS = [m["name"] for m in MODEL_SPECS]


def download_checkpoint(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 4_500_000_000:
        print(f"Using cached checkpoint {dest} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)
        return

    req_url = url
    civitai_key = os.environ.get("CIVITAI_API_KEY", "").strip()
    if civitai_key and "civitai.com/api/download/" in req_url and "token=" not in req_url:
        sep = "&" if "?" in req_url else "?"
        req_url = f"{req_url}{sep}token={civitai_key}"

    t0 = time.time()
    print(f"Downloading {dest.name} from {url} ...", flush=True)
    if shutil.which("aria2c"):
        cmd = [
            "aria2c",
            "-x",
            "8",
            "-s",
            "8",
            "-k",
            "4M",
            "--continue=true",
            "--allow-overwrite=true",
            "--summary-interval=15",
            "--console-log-level=warn",
            "-d",
            str(dest.parent),
            "-o",
            dest.name,
            req_url,
        ]
    else:
        cmd = [
            "curl",
            "-L",
            "--fail",
            "--retry",
            "3",
            "--retry-delay",
            "5",
            "-C",
            "-",
            "-sS",
            "-o",
            str(dest),
            req_url,
        ]
    res = subprocess.run(cmd)
    if res.returncode != 0 or not dest.exists() or dest.stat().st_size < 1_000_000_000:
        raise RuntimeError(f"Download failed for {dest.name} (exit={res.returncode})")
    dt = time.time() - t0
    sz_gb = dest.stat().st_size / 1e9
    print(f"Downloaded {dest.name} ({sz_gb:.2f} GB) in {dt:.1f}s ({sz_gb*1000/max(dt,0.1):.1f} MB/s)", flush=True)


def run_scoring(
    prompts_path: Path,
    run_dir: Path,
    run_name: str,
    anchor_dir: Optional[Path],
    cache_db: Path,
    workers: int,
    force: bool = False,
) -> dict:
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists() and not force:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        has_pw = "pairwise_vs_baseline" in data.get("summary", {})
        if anchor_dir is None or has_pw:
            print(f"[Score] {run_name} already scored at {metrics_path} — skipping.", flush=True)
            return data

    cmd = [
        sys.executable,
        str(ROOT / "eval" / "run_eval.py"),
        "--prompts",
        str(prompts_path),
        "--out-dir",
        str(run_dir),
        "--run-name",
        run_name,
        "--score-only",
        "--cache-db",
        str(cache_db),
        "--workers",
        str(workers),
    ]
    if anchor_dir is not None:
        cmd.extend(["--baseline-dir", str(anchor_dir)])
    subprocess.run(cmd, check=True)
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Anima-Gem-2.9B vs rival Anima-2.9B checkpoints.")
    parser.add_argument("--prompts", default=str(ROOT / "eval" / "prompts_civitai_anima_24.json"))
    parser.add_argument("--out-root", required=True, help="Output root dir (e.g. $DRIVE/eval/civitai_24)")
    parser.add_argument("--cache-dir", default="/content/rivals", help="Temp dir for downloaded .safetensors")
    parser.add_argument(
        "--cache-db",
        default="/tmp/civitai_decision_cache.sqlite",
        help="SQLite cache path (keep on local disk, NOT Google Drive FUSE, because SQLite WAL locks on FUSE)",
    )
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help=f"Subset/order of models from: {', '.join(DEFAULT_MODELS)}",
    )
    parser.add_argument("--anchor", default="anima_gem_v1", help="Anchor model for blind pairwise comparison")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=4.5)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--keep-ckpts", action="store_true", help="Do not delete downloaded .safetensors after gen")
    parser.add_argument("--skip-score", action="store_true", help="Only generate images")
    parser.add_argument("--score-only", action="store_true", help="Skip generation; only score & build leaderboard")
    parser.add_argument("--force-score", action="store_true", help="Re-run scoring even if metrics.json exists")
    args = parser.parse_args()

    spec_by_name = {m["name"]: m for m in MODEL_SPECS}
    unknown = [m for m in args.models if m not in spec_by_name]
    if unknown:
        raise ValueError(f"Unknown model(s): {unknown}. Allowed: {list(spec_by_name)}")
    selected = [spec_by_name[m] for m in args.models]
    # Keep base_anima_2.9b first during generation so we never overwrite untouched base weights before using them.
    selected_gen = sorted(selected, key=lambda m: 0 if m["url"] is None else 1)

    prompts_path = Path(args.prompts).resolve()
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    from eval.run_eval import DEFAULT_NEGATIVE, generate_images_with_pipeline

    # Phase 1: Generation (single pipeline load)
    if not args.score_only:
        need_gen = [
            m
            for m in selected_gen
            if not all((out_root / m["name"] / "images" / f"{p['id']}.png").exists() for p in prompts)
        ]
        if need_gen:
            import torch
            from train.common_anima import load_anima_pipeline
            from train.convert_to_comfyui import load_comfyui_into_anima_pipeline

            print(f"\n=== Phase 1: Generating {len(prompts)} prompts x {len(need_gen)} model(s) ===", flush=True)
            pipe = load_anima_pipeline(model_id=args.model_id, dtype=torch.bfloat16, device="cuda")
            base_la_sd = {k: v.detach().cpu().clone() for k, v in pipe.llm_adapter.state_dict().items()}

            for m in need_gen:
                name = m["name"]
                url = m["url"]
                print(f"\n--- [{name}] {m['label']} ---", flush=True)
                ckpt_file: Optional[Path] = None
                if url is not None:
                    ckpt_file = cache_dir / f"{name}.safetensors"
                    download_checkpoint(url, ckpt_file)
                    load_comfyui_into_anima_pipeline(
                        pipe,
                        ckpt_file,
                        dtype=torch.bfloat16,
                        base_llm_adapter_sd=base_la_sd,
                    )
                t0 = time.time()
                generate_images_with_pipeline(
                    pipe=pipe,
                    prompts=prompts,
                    out_dir=out_root / name / "images",
                    steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    negative_prompt=DEFAULT_NEGATIVE,
                    batch_size=args.batch_size,
                    skip_existing=True,
                )
                print(f"[{name}] Generation finished in {time.time()-t0:.1f}s", flush=True)
                if ckpt_file is not None and ckpt_file.exists() and not args.keep_ckpts:
                    ckpt_file.unlink()
                    print(f"[{name}] Removed temp checkpoint {ckpt_file.name}", flush=True)

            del pipe, base_la_sd
            gc.collect()
            torch.cuda.empty_cache()
        else:
            print("All selected models already have complete generated images.", flush=True)

    # Phase 2: Scoring + blind pairwise vs anchor
    if args.skip_score:
        return

    print("\n=== Phase 2: Gemini Decision-2 Scoring & Pairwise vs Anchor ===", flush=True)
    shared_cache = Path(args.cache_db)
    shared_cache.parent.mkdir(parents=True, exist_ok=True)
    anchor_name = args.anchor if args.anchor in [m["name"] for m in selected] else selected[0]["name"]
    anchor_dir = out_root / anchor_name

    # Score anchor first
    all_metrics: Dict[str, dict] = {}
    all_metrics[anchor_name] = run_scoring(
        prompts_path, anchor_dir, anchor_name, None, shared_cache, args.workers, force=args.force_score
    )
    for m in selected:
        name = m["name"]
        if name == anchor_name:
            continue
        all_metrics[name] = run_scoring(
            prompts_path, out_root / name, name, anchor_dir, shared_cache, args.workers, force=args.force_score
        )

    # Build combined leaderboard (express pairwise clearly from BOTH perspectives)
    rows = []
    for m in selected:
        name = m["name"]
        s = all_metrics[name]["summary"]
        per = all_metrics[name]["per_item"]
        row = {
            "name": name,
            "label": m["label"],
            "is_anchor": name == anchor_name,
            "num_scored": s.get("num_scored", 0),
            "num_blocked": s.get("num_api_blocked", 0),
            "composite": round(s.get("mean_composite_reward", 0.0), 4),
            "scores": {k: round(v, 4) for k, v in s.get("mean_scores", {}).items()},
            "defects": {k: round(v, 4) for k, v in s.get("mean_defects", {}).items()},
            "by_category": {k: round(v, 4) for k, v in s.get("by_category", {}).items()},
            "est_cost_usd": s.get("est_decision_cost_usd", 0.0),
        }
        if name != anchor_name:
            margins = [v["pairwise"]["margin"] for v in per.values() if "pairwise" in v]
            if margins:
                n = len(margins)
                rival_wins = sum(1 for x in margins if x > 0.0)
                anchor_wins = sum(1 for x in margins if x < 0.0)
                ties = n - rival_wins - anchor_wins
                sub_summary = {}
                for axis in ("overall_winner", "anatomy_winner", "aesthetic_2d_winner"):
                    am = [
                        v["pairwise"]["sub_winners"][axis]["p_b"] - v["pairwise"]["sub_winners"][axis]["p_a"]
                        for v in per.values()
                        if axis in v.get("pairwise", {}).get("sub_winners", {})
                    ]
                    if am:
                        sub_summary[axis] = {
                            "anchor_wins": sum(1 for x in am if x > 0.0),
                            "anchor_win_rate": round(sum(1 for x in am if x > 0.0) / len(am), 4),
                            "anchor_mean_margin": round(sum(am) / len(am), 4),
                        }
                row["vs_anchor"] = {
                    "anchor": anchor_name,
                    "compared": n,
                    "rival_wins": rival_wins,
                    "anchor_wins": anchor_wins,
                    "ties": ties,
                    "rival_win_rate": round(rival_wins / n, 4),
                    "anchor_win_rate": round(anchor_wins / n, 4),
                    "anchor_mean_margin": round(-sum(margins) / n, 4),
                    "sub_winners": sub_summary,
                }
        rows.append(row)

    rows.sort(key=lambda r: r["composite"], reverse=True)
    leaderboard = {
        "prompts_file": str(prompts_path.name),
        "num_prompts": len(prompts),
        "anchor": anchor_name,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "total_est_cost_usd": round(sum(r["est_cost_usd"] for r in rows), 4),
        "models": rows,
    }
    lb_path = out_root / "leaderboard.json"
    lb_path.write_text(json.dumps(leaderboard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== LEADERBOARD ===")
    print(f"{'Model':22s} | {'Comp':6s} | {'2D':6s} | {'Hands':6s} | {'Face':6s} | {'Artf':6s} | {'2.5D':6s} | Anchor({anchor_name}) W-L-T (margin)")
    print("-" * 112)
    for r in rows:
        sc, df = r["scores"], r["defects"]
        vs = r.get("vs_anchor")
        vs_str = "ANCHOR" if r["is_anchor"] else (
            f"{vs['anchor_wins']}-{vs['rival_wins']}-{vs['ties']} ({vs['anchor_win_rate']*100:.1f}%, {vs['anchor_mean_margin']:+.3f})"
            if vs else "n/a"
        )
        print(
            f"{r['name']:22s} | {r['composite']:.4f} | {sc.get('pixiv_2d_aesthetic',0):.4f} | "
            f"{sc.get('hands_anatomy',0):.4f} | {sc.get('face_eyes_craft',0):.4f} | "
            f"{df.get('has_artifacts_or_text',0):.4f} | {df.get('is_25d_or_3d_plastic',0):.4f} | {vs_str}"
        )
    print(f"\nSaved leaderboard -> {lb_path}")


if __name__ == "__main__":
    main()
