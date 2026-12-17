"""Quick controlled A/B: swap `llm_adapter` to official `anima-base-v1.0` (`la2b`) on
`Anima-Gem-2.9B v1` and `SilvermoonMix-Anima29B-Evolved-V2.3` (1.0 and 0.75 blend).

100% resumable, single pipeline load, deletes downloaded multi-GB safetensors right after use,
uses local `/tmp` SQLite cache (never Google Drive FUSE), and scores against `anima_gem_v1`
(plus optional direct blind pairwise against `nova_orange_am_v7`).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CIRCLESTONE_BASE_2B = "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-base-v1.0.safetensors"
GEM_V1_URL = "https://huggingface.co/zamay/Anima-Gem-2.9B/resolve/main/Anima-Gem-2.9B-v1.safetensors"
SILVERMOON_URL = "https://huggingface.co/silvermoong/SilvermoonMix-Anima-Evolved/resolve/main/SilvermoonMix-Anima29B-Evolved-V2.3.safetensors"


@dataclass(frozen=True)
class SwapSpec:
    name: str
    ckpt_key: str
    la_2b_weight: float


CKPT_URLS = {
    "gem_v1": GEM_V1_URL,
    "silvermoon": SILVERMOON_URL,
}

DEFAULT_SPECS: List[SwapSpec] = [
    SwapSpec("gem_v1_la2b_1.0", "gem_v1", 1.0),
    SwapSpec("silvermoon_la2b_1.0", "silvermoon", 1.0),
    SwapSpec("silvermoon_la2b_0.75", "silvermoon", 0.75),
]


def _extract_pw_stats(metrics_data: dict) -> Optional[dict]:
    per = metrics_data.get("per_item", {})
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
                "win_rate": round(sum(1 for x in am if x > 0.0) / len(am), 4),
                "mean_margin": round(sum(am) / len(am), 4),
            }
    return {
        "wins": wins,
        "compared": n,
        "win_rate": round(wins / n, 4),
        "mean_margin": round(sum(margins) / n, 4),
        "sub_winners": subs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B test official base-v1.0 llm_adapter swap on GEM v1 & SilvermoonMix.")
    parser.add_argument("--prompts", default=str(ROOT / "eval" / "prompts_civitai_anima_24.json"))
    parser.add_argument("--out-root", required=True, help="Output root (e.g. $DRIVE/eval/civitai_24_la2b)")
    parser.add_argument("--anchor-gem", required=True, help="Path to civitai_24/anima_gem_v1")
    parser.add_argument("--anchor-nova", default=None, help="Optional path to civitai_24/nova_orange_am_v7")
    parser.add_argument("--cache-dir", default="/content/rivals_la2b")
    parser.add_argument("--cache-db", default="/tmp/ab_la2b_decision_cache.sqlite")
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--variants", nargs="+", default=[s.name for s in DEFAULT_SPECS])
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=4.5)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--keep-ckpts", action="store_true")
    args = parser.parse_args()

    by_name = {s.name: s for s in DEFAULT_SPECS}
    specs = [by_name[v] for v in args.variants]

    prompts_path = Path(args.prompts).resolve()
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    from eval.bench_civitai_rivals import download_checkpoint, run_scoring
    from eval.run_eval import DEFAULT_NEGATIVE, generate_images_with_pipeline

    if not args.score_only:
        need = [
            s for s in specs
            if not all((out_root / s.name / "images" / f"{p['id']}.png").exists() for p in prompts)
        ]
        if need:
            import torch
            from safetensors.torch import load_file
            from train.common_anima import load_anima_pipeline
            from train.convert_to_comfyui import (
                convert_comfyui_state_dict_to_diffusers,
                load_comfyui_into_anima_pipeline,
            )

            print("=== Phase 1: Extracting official anima-base-v1.0 llm_adapter ===", flush=True)
            f_base2b = cache_dir / "anima-base-v1.0.safetensors"
            download_checkpoint(CIRCLESTONE_BASE_2B, f_base2b)
            raw2b = load_file(str(f_base2b), device="cpu")
            _, base2b_la, _ = convert_comfyui_state_dict_to_diffusers(raw2b, dtype=torch.bfloat16, expected_layers=28)
            base2b_la = {k: v.contiguous().clone() for k, v in base2b_la.items()}
            del raw2b
            gc.collect()
            if not args.keep_ckpts and f_base2b.exists():
                f_base2b.unlink()

            pipe = load_anima_pipeline(model_id=args.model_id, dtype=torch.bfloat16, device="cuda")

            # Group needed specs by ckpt_key so each 5.8 GB checkpoint is downloaded & loaded once
            grouped: Dict[str, List[SwapSpec]] = {}
            for s in need:
                grouped.setdefault(s.ckpt_key, []).append(s)

            for ckpt_key, group in grouped.items():
                f_ckpt = cache_dir / f"{ckpt_key}.safetensors"
                download_checkpoint(CKPT_URLS[ckpt_key], f_ckpt)
                load_comfyui_into_anima_pipeline(pipe, f_ckpt, dtype=torch.bfloat16)
                orig_la = {k: v.detach().cpu().to(torch.bfloat16).clone() for k, v in pipe.llm_adapter.state_dict().items()}
                if not args.keep_ckpts and f_ckpt.exists():
                    f_ckpt.unlink()

                for s in group:
                    w = s.la_2b_weight
                    print(f"\n--- [{s.name}] ({ckpt_key}, la_2b_weight={w:.2f}) ---", flush=True)
                    if w >= 1.0:
                        pipe.llm_adapter.load_state_dict(base2b_la, strict=True)
                    elif w <= 0.0:
                        pipe.llm_adapter.load_state_dict(orig_la, strict=True)
                    else:
                        blended = {
                            k: ((1.0 - w) * orig_la[k].float() + w * base2b_la[k].float()).to(torch.bfloat16)
                            for k in orig_la
                        }
                        pipe.llm_adapter.load_state_dict(blended, strict=True)
                        del blended
                    t0 = time.time()
                    generate_images_with_pipeline(
                        pipe=pipe,
                        prompts=prompts,
                        out_dir=out_root / s.name / "images",
                        steps=args.steps,
                        guidance_scale=args.guidance_scale,
                        negative_prompt=DEFAULT_NEGATIVE,
                        batch_size=args.batch_size,
                        skip_existing=True,
                    )
                    print(f"[{s.name}] Done in {time.time()-t0:.1f}s", flush=True)
                del orig_la
                gc.collect()

            del pipe, base2b_la
            gc.collect()
            torch.cuda.empty_cache()

    print("\n=== Phase 2: Scoring with Decision-2 ===", flush=True)
    cache_db = Path(args.cache_db)
    cache_db.parent.mkdir(parents=True, exist_ok=True)
    anchor_gem = Path(args.anchor_gem).resolve()
    anchor_nova = Path(args.anchor_nova).resolve() if args.anchor_nova else None

    rows = []
    for s in specs:
        run_dir = out_root / s.name
        m_gem = run_scoring(prompts_path, run_dir, s.name, anchor_gem, cache_db, args.workers)
        sm = m_gem["summary"]
        bc = sm["by_category"]
        excl_nl = sum(v for k, v in bc.items() if k != "natural_language") / 5
        cost = sm.get("est_decision_cost_usd", 0.0)
        row = {
            "name": s.name,
            "composite": round(sm["mean_composite_reward"], 4),
            "excl_nl": round(excl_nl, 4),
            "nl": round(bc["natural_language"], 4),
            "scores": {k: round(v, 4) for k, v in sm["mean_scores"].items()},
            "defects": {k: round(v, 4) for k, v in sm["mean_defects"].items()},
            "by_category": {k: round(v, 4) for k, v in bc.items()},
            "vs_gem": _extract_pw_stats(m_gem),
        }
        if anchor_nova is not None:
            # Put symlink on /tmp (Google Drive FUSE rejects symlinks), save metrics JSON to Drive
            import shutil

            tmp_dir = Path("/tmp/ab_la2b_vs_nova") / s.name
            tmp_dir.mkdir(parents=True, exist_ok=True)
            img_link = tmp_dir / "images"
            if img_link.is_symlink() or img_link.exists():
                img_link.unlink()
            img_link.symlink_to(run_dir / "images")
            m_nova = run_scoring(prompts_path, tmp_dir, f"{s.name}_vs_nova", anchor_nova, cache_db, args.workers)
            shutil.copy2(tmp_dir / "metrics.json", out_root / f"{s.name}_vs_nova_metrics.json")
            row["vs_nova"] = _extract_pw_stats(m_nova)
            cost += m_nova["summary"].get("est_decision_cost_usd", 0.0)
        row["est_cost_usd"] = round(cost, 4)
        rows.append(row)

    rows.sort(key=lambda r: r["composite"], reverse=True)
    lb_path = out_root / "la2b_leaderboard.json"
    lb_path.write_text(json.dumps({"total_est_cost_usd": round(sum(r["est_cost_usd"] for r in rows), 4), "models": rows}, indent=2), encoding="utf-8")

    print(f"\n{'Variant':22s} | {'Comp':6s} | {'ExNL':6s} | {'NL':6s} | {'2D':5s} | {'Hand':5s} | {'Face':5s} | {'Artf':5s} | {'2.5D':5s} | {'vs GEM':14s} | {'vs Nova Or.':14s}")
    print("-" * 118)
    for r in rows:
        sc, df = r["scores"], r["defects"]
        vg = r.get("vs_gem")
        vn = r.get("vs_nova")
        s_g = f"{vg['wins']}/{vg['compared']} ({vg['mean_margin']:+.2f})" if vg else "n/a"
        s_n = f"{vn['wins']}/{vn['compared']} ({vn['mean_margin']:+.2f})" if vn else "n/a"
        print(f"{r['name']:22s} | {r['composite']:.4f} | {r['excl_nl']:.4f} | {r['nl']:+.3f} | {sc['pixiv_2d_aesthetic']:.3f} | {sc['hands_anatomy']:.3f} | {sc['face_eyes_craft']:.3f} | {df['has_artifacts_or_text']:.3f} | {df['is_25d_or_3d_plastic']:.3f} | {s_g:14s} | {s_n:14s}")
    print(f"\nSaved -> {lb_path}")


if __name__ == "__main__":
    main()
