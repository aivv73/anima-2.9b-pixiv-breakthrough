"""Step 0 A/B test: 100% first-party Anima-2.9B delta-transplant (no third-party merges).

Transplants official CircleStone Labs 2B deltas (`anima-aesthetic-v1.1 - anima-base-v1.0`,
optionally `anima-turbo-v1.2b - anima-base-v1.0`) onto the 40-layer `Anima-2.9B-preview-v1`
chassis using the exact `expand_manifest_28_40` block mapping, and A/B-tests keeping the
2.9B `llm_adapter` vs restoring the untouched official `anima-base-v1.0` `llm_adapter`.

Loads `AnimaTextToImagePipeline` once, evaluates on `eval/prompts_civitai_anima_24.json`
(or any prompt file), and scores + compares pairwise against an anchor run (default
`anima_gem_v1`) using a local `/tmp` SQLite cache (never Google Drive FUSE).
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

# Exact official Anima 28 -> 40 interleaved expansion manifest (expand_manifest_28_40.json)
INSERTED_BLOCKS_40 = {2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36}
ORIG_28_TO_40 = [i for i in range(40) if i not in INSERTED_BLOCKS_40]
assert len(ORIG_28_TO_40) == 28
INSERTED_TO_SOURCE_28: Dict[int, int] = {
    2: 1,
    5: 3,
    8: 5,
    11: 7,
    14: 9,
    17: 11,
    21: 14,
    24: 16,
    27: 18,
    30: 20,
    33: 22,
    36: 24,
}

CIRCLESTONE_BASE_2B = "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-base-v1.0.safetensors"
CIRCLESTONE_AES_11 = "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-aesthetic-v1.1.safetensors"
CIRCLESTONE_TURBO_12B = "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-turbo-v1.2b.safetensors"


@dataclass(frozen=True)
class TransplantSpec:
    name: str
    aes_stem: float
    aes_ins: float
    turbo_stem: float
    turbo_ins: float
    la_2b_weight: float  # 0.0 = keep 2.9B llm_adapter, 1.0 = official base-v1.0 llm_adapter, 0.75 = blend


DEFAULT_SPECS: List[TransplantSpec] = [
    TransplantSpec("a11_stem1.0_la29", aes_stem=1.0, aes_ins=0.0, turbo_stem=0.0, turbo_ins=0.0, la_2b_weight=0.0),
    TransplantSpec("a11_stem1.0_la2b", aes_stem=1.0, aes_ins=0.0, turbo_stem=0.0, turbo_ins=0.0, la_2b_weight=1.0),
    TransplantSpec("a11_s1.0_i0.5_la2b", aes_stem=1.0, aes_ins=0.5, turbo_stem=0.0, turbo_ins=0.0, la_2b_weight=1.0),
    TransplantSpec("a11_1.0_t12b_0.25_la2b", aes_stem=1.0, aes_ins=0.0, turbo_stem=0.25, turbo_ins=0.0, la_2b_weight=1.0),
    TransplantSpec("a11_1.0_t12b_0.25_la29", aes_stem=1.0, aes_ins=0.0, turbo_stem=0.25, turbo_ins=0.0, la_2b_weight=0.0),
]


def load_2b_diffusers_dicts(ckpt_path: Path):
    """Load an official 28-block CircleStone Anima .safetensors into Diffusers `(tf_sd, la_sd)` on CPU."""
    from safetensors.torch import load_file
    from train.convert_to_comfyui import convert_comfyui_state_dict_to_diffusers

    raw = load_file(str(ckpt_path), device="cpu")
    tf_sd, la_sd, _ = convert_comfyui_state_dict_to_diffusers(raw, dtype=None, expected_layers=28)
    del raw
    return tf_sd, la_sd


def remap_28_to_40_delta(
    delta_2b: Dict[str, "object"],
    stem_scale: float,
    ins_scale: float = 0.0,
) -> Dict[str, "object"]:
    """Map a 28-block Diffusers transformer delta dict onto 40-block Diffusers keys."""
    out = {}
    if stem_scale == 0.0 and ins_scale == 0.0:
        return out
    for k, dv in delta_2b.items():
        if k.startswith("transformer_blocks."):
            parts = k.split(".", 2)
            idx28 = int(parts[1])
            suffix = parts[2]
            if stem_scale != 0.0:
                idx40 = ORIG_28_TO_40[idx28]
                out[f"transformer_blocks.{idx40}.{suffix}"] = (dv, stem_scale)
            if ins_scale != 0.0:
                for ins40, src28 in INSERTED_TO_SOURCE_28.items():
                    if src28 == idx28:
                        out[f"transformer_blocks.{ins40}.{suffix}"] = (dv, ins_scale)
        else:
            if stem_scale != 0.0:
                out[k] = (dv, stem_scale)
    return out


def apply_transplant(
    pipe,
    base40_tf,
    base40_la,
    base2b_la,
    delta_aes_2b,
    delta_turbo_2b,
    spec: TransplantSpec,
) -> None:
    """Apply `spec` cleanly on top of untouched `base40_tf` and `base40_la` in place."""
    import torch

    aes_map = remap_28_to_40_delta(delta_aes_2b, spec.aes_stem, spec.aes_ins)
    trb_map = remap_28_to_40_delta(delta_turbo_2b, spec.turbo_stem, spec.turbo_ins) if delta_turbo_2b else {}

    new_tf = {}
    touched = 0
    for k, v in base40_tf.items():
        a = aes_map.get(k)
        t = trb_map.get(k)
        if a is None and t is None:
            new_tf[k] = v
            continue
        acc = v.float()
        if a is not None:
            acc = acc + a[1] * a[0].float()
        if t is not None:
            acc = acc + t[1] * t[0].float()
        new_tf[k] = acc.to(torch.bfloat16)
        touched += 1

    incompat = pipe.transformer.load_state_dict(new_tf, strict=False)
    bad = [k for k in incompat.missing_keys if not (k.startswith("rope.") or k.startswith("pos_embed."))]
    if bad or incompat.unexpected_keys:
        raise RuntimeError(f"Mismatch applying {spec.name}: missing={bad[:5]}, extra={incompat.unexpected_keys[:5]}")
    del new_tf

    w = spec.la_2b_weight
    if w <= 0.0:
        pipe.llm_adapter.load_state_dict(base40_la, strict=True)
    elif w >= 1.0:
        pipe.llm_adapter.load_state_dict(base2b_la, strict=True)
    else:
        blended = {
            k: ((1.0 - w) * base40_la[k].float() + w * base2b_la[k].float()).to(torch.bfloat16)
            for k in base40_la
        }
        pipe.llm_adapter.load_state_dict(blended, strict=True)
        del blended
    gc.collect()
    print(f"Applied {spec.name}: updated {touched} transformer tensors, la_2b_weight={w:.2f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 0 A/B test of official CircleStone 2B -> 2.9B delta transplants.")
    parser.add_argument("--prompts", default=str(ROOT / "eval" / "prompts_civitai_anima_24.json"))
    parser.add_argument("--out-root", required=True, help="Output root (e.g. $DRIVE/eval/civitai_24_ab_base)")
    parser.add_argument("--anchor-dir", default=None, help="Existing run dir for pairwise comparison (e.g. .../civitai_24/anima_gem_v1)")
    parser.add_argument("--rivals-leaderboard", default=None, help="Optional existing leaderboard.json to merge into comparison printout")
    parser.add_argument("--cache-dir", default="/content/circlestone_2b")
    parser.add_argument("--cache-db", default="/tmp/ab_base_decision_cache.sqlite")
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--variants", nargs="+", default=[s.name for s in DEFAULT_SPECS])
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=4.5)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--keep-2b-ckpts", action="store_true")
    args = parser.parse_args()

    by_name = {s.name: s for s in DEFAULT_SPECS}
    unknown = [v for v in args.variants if v not in by_name]
    if unknown:
        raise ValueError(f"Unknown variants: {unknown}. Allowed: {list(by_name)}")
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
            from train.common_anima import load_anima_pipeline

            print(f"\n=== Phase 1: Downloading official CircleStone 2B checkpoints ===", flush=True)
            f_base = cache_dir / "anima-base-v1.0.safetensors"
            f_aes = cache_dir / "anima-aesthetic-v1.1.safetensors"
            f_trb = cache_dir / "anima-turbo-v1.2b.safetensors"
            download_checkpoint(CIRCLESTONE_BASE_2B, f_base)
            download_checkpoint(CIRCLESTONE_AES_11, f_aes)
            need_turbo = any(s.turbo_stem != 0.0 or s.turbo_ins != 0.0 for s in need)
            if need_turbo:
                download_checkpoint(CIRCLESTONE_TURBO_12B, f_trb)

            print("Computing 28-block FP32 deltas in CPU RAM...", flush=True)
            base2b_tf, base2b_la = load_2b_diffusers_dicts(f_base)
            base2b_la = {k: v.to(torch.bfloat16).contiguous() for k, v in base2b_la.items()}

            aes_tf, _ = load_2b_diffusers_dicts(f_aes)
            delta_aes_2b = {k: (aes_tf[k].float() - base2b_tf[k].float()).to(torch.bfloat16) for k in base2b_tf}
            del aes_tf
            gc.collect()

            delta_turbo_2b = None
            if need_turbo:
                trb_tf, _ = load_2b_diffusers_dicts(f_trb)
                delta_turbo_2b = {k: (trb_tf[k].float() - base2b_tf[k].float()).to(torch.bfloat16) for k in base2b_tf}
                del trb_tf
                gc.collect()
            del base2b_tf
            gc.collect()

            if not args.keep_2b_ckpts:
                for fp in (f_base, f_aes, f_trb):
                    if fp.exists():
                        fp.unlink()

            pipe = load_anima_pipeline(model_id=args.model_id, dtype=torch.bfloat16, device="cuda")
            base40_tf = {k: v.detach().cpu().to(torch.bfloat16).clone() for k, v in pipe.transformer.state_dict().items()}
            base40_la = {k: v.detach().cpu().to(torch.bfloat16).clone() for k, v in pipe.llm_adapter.state_dict().items()}

            for spec in need:
                print(f"\n--- [{spec.name}] ---", flush=True)
                apply_transplant(pipe, base40_tf, base40_la, base2b_la, delta_aes_2b, delta_turbo_2b, spec)
                t0 = time.time()
                generate_images_with_pipeline(
                    pipe=pipe,
                    prompts=prompts,
                    out_dir=out_root / spec.name / "images",
                    steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    negative_prompt=DEFAULT_NEGATIVE,
                    batch_size=args.batch_size,
                    skip_existing=True,
                )
                print(f"[{spec.name}] Done in {time.time()-t0:.1f}s", flush=True)

            del pipe, base40_tf, base40_la, base2b_la, delta_aes_2b, delta_turbo_2b
            gc.collect()
            torch.cuda.empty_cache()

    print("\n=== Phase 2: Scoring with Decision-2 ===", flush=True)
    anchor_dir = Path(args.anchor_dir).resolve() if args.anchor_dir else None
    cache_db = Path(args.cache_db)
    cache_db.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for spec in specs:
        data = run_scoring(prompts_path, out_root / spec.name, spec.name, anchor_dir, cache_db, args.workers)
        s = data["summary"]
        per = data["per_item"]
        bc = s.get("by_category", {})
        excl_nl = sum(v for k, v in bc.items() if k != "natural_language") / max(sum(1 for k in bc if k != "natural_language"), 1)
        row = {
            "name": spec.name,
            "composite": round(s.get("mean_composite_reward", 0.0), 4),
            "excl_nl": round(excl_nl, 4),
            "nl": round(bc.get("natural_language", 0.0), 4),
            "scores": {k: round(v, 4) for k, v in s.get("mean_scores", {}).items()},
            "defects": {k: round(v, 4) for k, v in s.get("mean_defects", {}).items()},
            "by_category": {k: round(v, 4) for k, v in bc.items()},
            "est_cost_usd": s.get("est_decision_cost_usd", 0.0),
        }
        margins = [v["pairwise"]["margin"] for v in per.values() if "pairwise" in v]
        if margins:
            n = len(margins)
            wins = sum(1 for x in margins if x > 0.0)
            row["vs_anchor"] = {
                "variant_wins": wins,
                "compared": n,
                "variant_win_rate": round(wins / n, 4),
                "variant_mean_margin": round(sum(margins) / n, 4),
            }
        rows.append(row)

    rows.sort(key=lambda r: r["composite"], reverse=True)
    lb_out = out_root / "ab_leaderboard.json"
    lb_out.write_text(json.dumps({"anchor": str(anchor_dir.name) if anchor_dir else None, "total_est_cost_usd": round(sum(r["est_cost_usd"] for r in rows), 4), "models": rows}, indent=2), encoding="utf-8")

    print(f"\n{'Variant':24s} | {'Comp':6s} | {'ExNL':6s} | {'NL':6s} | {'2D':5s} | {'Hand':5s} | {'Face':5s} | {'Artf':5s} | {'2.5D':5s} | vs Anchor (var wins)")
    print("-" * 108)
    for r in rows:
        sc, df = r["scores"], r["defects"]
        vs = r.get("vs_anchor")
        vstr = f"{vs['variant_wins']}/{vs['compared']} ({vs['variant_mean_margin']:+.3f})" if vs else "n/a"
        print(f"{r['name']:24s} | {r['composite']:.4f} | {r['excl_nl']:.4f} | {r['nl']:.4f} | {sc.get('pixiv_2d_aesthetic',0):.3f} | {sc.get('hands_anatomy',0):.3f} | {sc.get('face_eyes_craft',0):.3f} | {df.get('has_artifacts_or_text',0):.3f} | {df.get('is_25d_or_3d_plastic',0):.3f} | {vstr}")
    print(f"\nSaved -> {lb_out} (est cost ${sum(r['est_cost_usd'] for r in rows):.4f})")


if __name__ == "__main__":
    main()
