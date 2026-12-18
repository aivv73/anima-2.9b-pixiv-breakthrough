"""Quick controlled v2 A/B on existing 561 DiffusionNFT rollouts (zero new rollout generation).

Compares on `SilvermoonMix-Anima29B-Evolved-V2.3` + frozen `la2b_0.75_adapter.pt`:
  1. `dora34_s1.5`, `dora34_s2.0`: exact linear delta scaling `W_base + s * (W_merged_fp32 - W_base)`
     of the existing 34-step DoRA adapter (`ckpt_stage2_nft/final`, avoids PEFT DoRA magnitude quirks).
  2. `purelora_ep1` (`step_00034`), `purelora_ep2` (`step_00068`), `purelora_ep3` (`final`):
     pure LoRA (`--no-dora`, `r=64`, `attn_rank=32`, `alpha=64`, `lr=1.5e-5`, `attn_lr_mult=0.50`,
     `early_lr_mult=1.0`, `late_cv_lr_mult=0.25` on `b30-39` `attn2.to_v`, `kl_weight=0.05`,
     `epochs=3` -> ~103 optim steps) matching `SilvermoonMix` weight forensics (no DoRA norm drift,
     r95~64, 4x quieter late cross-attn V, all conditioning layers bitwise frozen).

Single pipeline load for generation, local `/tmp` SQLite cache (never Drive FUSE), `/tmp` symlinks
for secondary pairwise comparisons, 100% resumable per image and per metrics JSON, and automatic
`knowledge_24` eval on the top `civitai_24` candidate.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.run_v2 import (
    BASE_MODEL_ID,
    _extract_pw_summary,
    _summarize_run,
    detect_gpu_vram_gb,
    ensure_silvermoon,
    run,
)

# Reference anchors for compact leaderboard output (all Euler CFG 4.5 + standard neg)
REF_ROWS = [
    {"name": "REF nova_orange_am_v7", "composite": 0.4527, "excl_nl": 0.4501, "nl": 0.4654},
    {"name": "REF v2_dora34_s1.0", "composite": 0.4459, "excl_nl": 0.4411, "nl": 0.4702},
    {"name": "REF silvermoon_la2b_0.75", "composite": 0.4430, "excl_nl": 0.4390, "nl": 0.4627},
]


@dataclass(frozen=True)
class VariantSpec:
    name: str
    kind: str  # "dora_scale" | "purelora"
    ckpt_sub: str  # relative to dora_dir or purelora_dir
    scale: float = 1.0


ALL_VARIANTS: List[VariantSpec] = [
    VariantSpec("dora34_s1.5", "dora_scale", "final", 1.5),
    VariantSpec("dora34_s2.0", "dora_scale", "final", 2.0),
    VariantSpec("purelora_ep1", "purelora", "step_00034", 1.0),
    VariantSpec("purelora_ep2", "purelora", "step_00068", 1.0),
    VariantSpec("purelora_ep3", "purelora", "final", 1.0),
]


def _resolve_adapter_dir(ckpt_dir: Path) -> Path:
    sub = ckpt_dir / "transformer_lora"
    return sub if sub.exists() else ckpt_dir


def _all_images_exist(img_dir: Path, prompts: List[Dict]) -> bool:
    return all((img_dir / f"{p['id']}.png").exists() for p in prompts)


def _restore_base_transformer(transformer, base_tf_sd: Dict) -> None:
    import torch

    with torch.no_grad():
        for name, param in transformer.named_parameters():
            src = base_tf_sd[name]
            if param.dtype != src.dtype:
                param.data = src.to(device=param.device, dtype=src.dtype).clone()
            else:
                param.copy_(src.to(device=param.device))
        for name, buf in transformer.named_buffers():
            if name in base_tf_sd:
                src = base_tf_sd[name]
                if buf.dtype != src.dtype:
                    buf.data = src.to(device=buf.device, dtype=src.dtype).clone()
                else:
                    buf.copy_(src.to(device=buf.device))


def _compute_merged_delta_fp32(pipe, base_tf_sd: Dict, adapter_dir: Path) -> Dict:
    """Merge adapter into Linear layers in FP32 and return exact CPU FP32 weight deltas (W_merged - W_base).

    Only `nn.Linear` modules are upcast during merge so RoPE/pos_embed/norm buffers keep original dtypes.
    """
    import torch
    import torch.nn as nn
    from peft import PeftModel

    _restore_base_transformer(pipe.transformer, base_tf_sd)
    t0 = time.time()
    linear_mods: List[Tuple[nn.Linear, torch.dtype]] = []
    for mod in pipe.transformer.modules():
        if isinstance(mod, nn.Linear) and mod.weight.dtype != torch.float32:
            linear_mods.append((mod, mod.weight.dtype))
            mod.to(dtype=torch.float32)

    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(adapter_dir))
    pipe.transformer = pipe.transformer.merge_and_unload()

    delta_cpu: Dict[str, torch.Tensor] = {}
    rel_l2s: List[float] = []
    max_abs_all = 0.0
    with torch.no_grad():
        for name, param in pipe.transformer.named_parameters():
            base_f = base_tf_sd[name].to(device=param.device, dtype=torch.float32)
            diff = param.detach().float() - base_f
            max_abs = float(diff.abs().max().item())
            if max_abs > 0.0:
                if not bool(torch.isfinite(diff).all().item()):
                    raise RuntimeError(f"Non-finite delta detected while merging {adapter_dir} on {name}")
                delta_cpu[name] = diff.cpu().contiguous()
                denom = float(base_f.norm().item())
                if denom > 0.0:
                    rel_l2s.append(float(diff.norm().item()) / denom)
                if max_abs > max_abs_all:
                    max_abs_all = max_abs

    for mod, orig_dtype in linear_mods:
        mod.to(dtype=orig_dtype)
    _restore_base_transformer(pipe.transformer, base_tf_sd)
    torch.cuda.empty_cache()

    mean_rel = sum(rel_l2s) / max(len(rel_l2s), 1)
    print(
        f"[Delta] Extracted exact FP32 merged delta from {adapter_dir}: "
        f"{len(delta_cpu)} modified tensors | mean_rel_l2={mean_rel:.5f} | "
        f"max_abs={max_abs_all:.5f} | {time.time() - t0:.1f}s",
        flush=True,
    )
    if not delta_cpu:
        raise RuntimeError(f"Adapter at {adapter_dir} produced zero weight delta!")
    return delta_cpu


def _apply_scaled_delta(transformer, base_tf_sd: Dict, delta_cpu: Dict, scale: float) -> None:
    import torch

    with torch.no_grad():
        for name, param in transformer.named_parameters():
            src = base_tf_sd[name]
            d = delta_cpu.get(name)
            if d is not None and scale != 0.0:
                updated = (
                    src.to(device=param.device, dtype=torch.float32)
                    + float(scale) * d.to(device=param.device, dtype=torch.float32)
                ).to(dtype=src.dtype)
                param.copy_(updated)
            else:
                param.copy_(src.to(device=param.device, dtype=param.dtype))


def _apply_variant(
    pipe,
    spec: VariantSpec,
    base_tf_sd: Dict,
    dora_dir: Path,
    purelora_dir: Path,
    dora_delta_cache: Dict[str, Dict],
) -> None:
    import torch
    from peft import PeftModel

    if spec.kind == "dora_scale":
        if "delta" not in dora_delta_cache:
            dora_delta_cache["delta"] = _compute_merged_delta_fp32(
                pipe, base_tf_sd, _resolve_adapter_dir(dora_dir / spec.ckpt_sub)
            )
        _apply_scaled_delta(pipe.transformer, base_tf_sd, dora_delta_cache["delta"], spec.scale)
        print(f"[Weights] Applied exact scaled DoRA delta: {spec.name} (scale={spec.scale:.2f})", flush=True)
    elif spec.kind == "purelora":
        _restore_base_transformer(pipe.transformer, base_tf_sd)
        adapter_dir = _resolve_adapter_dir(purelora_dir / spec.ckpt_sub)
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(adapter_dir))
        pipe.transformer = pipe.transformer.merge_and_unload()
        pipe.transformer.to(device="cuda")
        torch.cuda.empty_cache()
        print(f"[Weights] Merged pure LoRA: {spec.name} from {adapter_dir}", flush=True)
    else:
        raise ValueError(f"Unknown variant kind: {spec.kind}")


def _score_with_two_anchors(
    run_name: str,
    prompts_path: Path,
    run_dir: Path,
    primary_anchor: Optional[Path],
    primary_name: str,
    secondary_anchor: Optional[Path],
    secondary_name: str,
    cache_db: Path,
    workers: int,
) -> Dict:
    from eval.bench_civitai_rivals import run_scoring

    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    img_dir = run_dir / "images"
    missing = [p["id"] for p in prompts if not (img_dir / f"{p['id']}.png").exists()]
    if missing:
        raise FileNotFoundError(f"{run_name}: missing {len(missing)} images in {img_dir}: {missing[:5]}")

    p_anchor = primary_anchor if (primary_anchor is not None and (primary_anchor / "images").exists()) else None
    run_scoring(prompts_path, run_dir, run_name, p_anchor, cache_db, workers)
    summary = _summarize_run(run_dir / "metrics.json")
    if "pairwise" in summary:
        summary[f"vs_{primary_name}"] = summary.pop("pairwise")

    if secondary_anchor is not None and (secondary_anchor / "images").exists():
        sec_metrics = run_dir / f"metrics_vs_{secondary_name}.json"
        if not sec_metrics.exists():
            # Use /tmp symlink because Google Drive FUSE rejects symlink creation
            tmp_dir = Path(f"/tmp/v2_quick_pw_{run_name}_vs_{secondary_name}")
            if tmp_dir.exists() or tmp_dir.is_symlink():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            os.symlink(str(img_dir.resolve()), str(tmp_dir / "images"))
            run_scoring(prompts_path, tmp_dir, f"{run_name}_vs_{secondary_name}", secondary_anchor, cache_db, workers)
            shutil.copy2(tmp_dir / "metrics.json", sec_metrics)
            shutil.rmtree(tmp_dir, ignore_errors=True)
        pw2 = _extract_pw_summary(sec_metrics)
        if pw2:
            summary[f"vs_{secondary_name}"] = pw2
    return summary


def _fmt_pw(pw: Optional[Dict]) -> str:
    if not pw:
        return "n/a"
    return f"{pw['wins']}/{pw['n']} ({pw['margin']:+.3f})"


def _print_leaderboard(rows: List[Dict]) -> None:
    hdr = (
        f"{'Variant':24s} | {'Comp':6s} | {'ExNL':6s} | {'NL':6s} | "
        f"{'2D':5s} | {'CmpL':5s} | {'Hand':5s} | {'Face':5s} | {'Artf':5s} | {'Anat':5s} | "
        f"{'vs Nova':14s} | {'vs Silv+la2b':14s}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))
    combined = list(rows) + list(REF_ROWS)
    combined.sort(key=lambda r: r["composite"], reverse=True)
    for r in combined:
        if "scores" not in r:
            print(
                f"{r['name']:24s} | {r['composite']:.4f} | {r['excl_nl']:.4f} | {r['nl']:.4f} | "
                f"{'—':>5s} | {'—':>5s} | {'—':>5s} | {'—':>5s} | {'—':>5s} | {'—':>5s} | "
                f"{'—':>14s} | {'—':>14s}"
            )
            continue
        sc, df = r["scores"], r["defects"]
        print(
            f"{r['name']:24s} | {r['composite']:.4f} | {r['excl_nl']:.4f} | {r['nl']:.4f} | "
            f"{sc.get('pixiv_2d_aesthetic', 0):.3f} | {sc.get('composition_lighting', 0):.3f} | "
            f"{sc.get('hands_anatomy', 0):.3f} | {sc.get('face_eyes_craft', 0):.3f} | "
            f"{df.get('has_artifacts_or_text', 0):.3f} | {df.get('has_anatomy_or_hand_defect', 0):.3f} | "
            f"{_fmt_pw(r.get('vs_nova')):14s} | {_fmt_pw(r.get('vs_silv_la2b')):14s}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick v2 A/B: DoRA delta scale + 3-epoch pure LoRA DiffusionNFT.")
    parser.add_argument("--drive-root", default="/content/drive/MyDrive/anima_waifu_breakthrough")
    parser.add_argument("--v2-dir", default=None, help="Override v2_run dir (default <drive-root>/v2_run)")
    parser.add_argument("--out-dir", default=None, help="Output dir (default <v2-dir>/v2_quick_ab)")
    parser.add_argument("--silvermoon-ckpt", default="/content/rivals_v2/SilvermoonMix-Anima29B-Evolved-V2.3.safetensors")
    parser.add_argument("--llm-adapter-pt", default=None, help="Default <drive-root>/eval/silv_la2b_verify/la2b_0.75_adapter.pt")
    parser.add_argument("--nft-cache-dir", default="/content/v2_nft_cache")
    parser.add_argument("--cache-db", default="/tmp/v2_quick_decision_cache.sqlite")
    parser.add_argument("--variants", nargs="+", default=[v.name for v in ALL_VARIANTS], choices=[v.name for v in ALL_VARIANTS])
    # Pure LoRA DiffusionNFT knobs (informed by SilvermoonMix forensics)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--attn-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--attn-lr-mult", type=float, default=0.50)
    parser.add_argument("--early-lr-mult", type=float, default=1.0)
    parser.add_argument("--late-cv-lr-mult", type=float, default=0.25)
    parser.add_argument("--late-blocks-start", type=int, default=30)
    parser.add_argument("--kl-weight", type=float, default=0.05)
    parser.add_argument("--beta-nft", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--save-every", type=int, default=34)
    # Eval knobs
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=4.5)
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto (6 on >=70GB, 4 otherwise)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-train", action="store_true", help="Skip pure LoRA training")
    parser.add_argument("--skip-knowledge", action="store_true", help="Skip knowledge_24 eval on top candidate")
    parser.add_argument("--score-only", action="store_true", help="Skip training and generation; score existing images")
    parser.add_argument("--unassign-when-done", action="store_true")
    args = parser.parse_args()

    if not os.environ.get("GEMINI_API_KEY", "").strip():
        raise RuntimeError("GEMINI_API_KEY env var is required for Decision-2 scoring.")

    by_name = {v.name: v for v in ALL_VARIANTS}
    specs = [by_name[n] for n in args.variants]
    need_purelora = any(s.kind == "purelora" for s in specs)
    need_dora = any(s.kind == "dora_scale" for s in specs)

    drive_root = Path(args.drive_root)
    v2_dir = Path(args.v2_dir) if args.v2_dir else (drive_root / "v2_run")
    out_dir = Path(args.out_dir) if args.out_dir else (v2_dir / "v2_quick_ab")
    out_dir.mkdir(parents=True, exist_ok=True)

    la_pt = Path(args.llm_adapter_pt) if args.llm_adapter_pt else (
        drive_root / "eval" / "silv_la2b_verify" / "la2b_0.75_adapter.pt"
    )
    rollouts_jsonl = v2_dir / "nft_rollouts" / "nft_rollouts.jsonl"
    dora_dir = v2_dir / "ckpt_stage2_nft"
    purelora_dir = v2_dir / "ckpt_stage2_purelora"

    prompts_civ_path = ROOT / "eval" / "prompts_civitai_anima_24.json"
    prompts_kn_path = ROOT / "eval" / "prompts_anima_knowledge.json"
    prompts_civ = json.loads(prompts_civ_path.read_text(encoding="utf-8"))
    prompts_kn = json.loads(prompts_kn_path.read_text(encoding="utf-8"))

    anchor_nova = drive_root / "eval" / "civitai_24" / "nova_orange_am_v7"
    anchor_silv = drive_root / "eval" / "civitai_24_la2b" / "silvermoon_la2b_0.75"
    anchor_kn_silv = drive_root / "eval" / "silv_la2b_verify" / "knowledge_silv_la2b_0.75"
    anchor_kn_gem = drive_root / "eval" / "knowledge_final_v1"

    cache_db = Path(args.cache_db)
    cache_db.parent.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    vram_gb = 40.0 if args.score_only else detect_gpu_vram_gb()
    if vram_gb >= 70.0:
        nft_bs, nft_ga, auto_eval_bs = 4, 4, 6
    else:
        nft_bs, nft_ga, auto_eval_bs = 2, 8, 4
    eval_bs = args.batch_size if args.batch_size > 0 else auto_eval_bs
    print(f"[ab_v2_quick] Variants: {[s.name for s in specs]} | eval_bs={eval_bs}", flush=True)

    # Check required inputs early
    if not args.score_only:
        if not la_pt.exists():
            raise FileNotFoundError(f"Missing la2b_0.75 adapter: {la_pt}")
        if need_dora and not _resolve_adapter_dir(dora_dir / "final").exists():
            raise FileNotFoundError(f"Missing existing DoRA adapter: {dora_dir / 'final'}")

    # ---------------- PHASE 1: TRAIN PURE LORA (OPTIONAL) ----------------
    need_train = (
        not args.score_only
        and not args.skip_train
        and need_purelora
        and not (purelora_dir / "final" / "transformer_lora").exists()
    )
    need_any_civ_gen = not args.score_only and any(
        not _all_images_exist(out_dir / f"{s.name}_civ24" / "images", prompts_civ) for s in specs
    )
    silvermoon: Optional[Path] = None
    if need_train or need_any_civ_gen or (not args.score_only and not args.skip_knowledge):
        # Only download Silvermoon if training or at least one image (civ24 or possibly knowledge24) needs generation
        need_any_kn_maybe = not args.score_only and not args.skip_knowledge and any(
            not _all_images_exist(out_dir / f"{s.name}_knowledge24" / "images", prompts_kn) for s in specs
        )
        if need_train or need_any_civ_gen or need_any_kn_maybe:
            silvermoon = ensure_silvermoon(Path(args.silvermoon_ckpt))

    if need_train:
        assert silvermoon is not None
        if not rollouts_jsonl.exists():
            raise FileNotFoundError(f"Missing existing rollouts JSONL: {rollouts_jsonl}")
        cmd = [
            sys.executable, str(ROOT / "train" / "train_diffusion_nft.py"),
            "--rollouts", str(rollouts_jsonl),
            "--out-dir", str(purelora_dir),
            "--cache-dir", str(args.nft_cache_dir),
            "--model-id", BASE_MODEL_ID,
            "--comfy-ckpt", str(silvermoon),
            "--llm-adapter-pt", str(la_pt),
            "--no-dora",
            "--lora-rank", str(args.lora_rank),
            "--attn-rank", str(args.attn_rank),
            "--lora-alpha", str(args.lora_alpha),
            "--lr", str(args.lr),
            "--attn-lr-mult", str(args.attn_lr_mult),
            "--early-lr-mult", str(args.early_lr_mult),
            "--late-cv-lr-mult", str(args.late_cv_lr_mult),
            "--late-blocks-start", str(args.late_blocks_start),
            "--kl-weight", str(args.kl_weight),
            "--beta-nft", str(args.beta_nft),
            "--batch-size", str(nft_bs),
            "--grad-accum", str(nft_ga),
            "--epochs", str(args.epochs),
            "--save-every", str(args.save_every),
        ]
        run(cmd, f"Phase 1: Train Pure-LoRA DiffusionNFT (epochs={args.epochs}, r={args.lora_rank}/{args.attn_rank})")
    elif need_purelora and not args.score_only:
        print(f"[ab_v2_quick] Skipping training (using existing adapters in {purelora_dir}).", flush=True)

    # Verify requested purelora checkpoints exist before loading pipeline
    if not args.score_only and need_purelora:
        for s in specs:
            if s.kind == "purelora":
                ad = _resolve_adapter_dir(purelora_dir / s.ckpt_sub)
                if not ad.exists():
                    raise FileNotFoundError(f"Missing checkpoint for {s.name}: {ad}")

    # ---------------- PHASE 2: SINGLE-LOAD GENERATION (civitai_24) ----------------
    pipe = None
    base_tf_sd: Optional[Dict] = None
    la_checksum: Optional[float] = None
    dora_delta_cache: Dict[str, Dict] = {}

    def _ensure_pipe() -> None:
        nonlocal pipe, base_tf_sd, la_checksum
        if pipe is not None:
            return
        import torch
        from train.common_anima import load_anima_pipeline

        assert silvermoon is not None
        print("\n=== Loading Anima-2.9B pipeline ONCE (SilvermoonMix V2.3 + la2b_0.75) ===", flush=True)
        pipe = load_anima_pipeline(
            model_id=BASE_MODEL_ID,
            comfy_ckpt=str(silvermoon),
            llm_adapter_pt=str(la_pt),
            dtype=torch.bfloat16,
            device="cuda",
        )
        base_tf_sd = {k: v.detach().cpu().clone() for k, v in pipe.transformer.state_dict().items()}
        first_la = next(iter(pipe.llm_adapter.parameters()))
        la_checksum = float(first_la.detach().float().sum().item())
        print(
            f"[ab_v2_quick] Cached {len(base_tf_sd)} base transformer tensors on CPU "
            f"(la2b_0.75 checksum={la_checksum:.4f}).",
            flush=True,
        )

    def _check_la_unchanged() -> None:
        if pipe is None or la_checksum is None:
            return
        cur = float(next(iter(pipe.llm_adapter.parameters())).detach().float().sum().item())
        if abs(cur - la_checksum) > 1e-2:
            raise AssertionError(f"llm_adapter drifted unexpectedly: {la_checksum:.4f} -> {cur:.4f}")

    if not args.score_only:
        from eval.run_eval import DEFAULT_NEGATIVE, generate_images_with_pipeline

        # Order dora_scale first so delta is extracted & reused cleanly
        ordered_gen = [s for s in specs if s.kind == "dora_scale"] + [s for s in specs if s.kind == "purelora"]
        for s in ordered_gen:
            img_dir = out_dir / f"{s.name}_civ24" / "images"
            if _all_images_exist(img_dir, prompts_civ):
                print(f"[Gen] {s.name}_civ24 already complete (24/24) — skipping.", flush=True)
                continue
            _ensure_pipe()
            assert pipe is not None and base_tf_sd is not None
            t0 = time.time()
            _apply_variant(pipe, s, base_tf_sd, dora_dir, purelora_dir, dora_delta_cache)
            generate_images_with_pipeline(
                pipe=pipe,
                prompts=prompts_civ,
                out_dir=img_dir,
                steps=args.steps,
                guidance_scale=args.guidance_scale,
                negative_prompt=DEFAULT_NEGATIVE,
                batch_size=eval_bs,
                skip_existing=True,
            )
            _check_la_unchanged()
            print(f"[Gen] {s.name}_civ24 finished in {time.time() - t0:.1f}s", flush=True)

    # ---------------- PHASE 3: SCORE civitai_24 ----------------
    print("\n=== Phase 3: Scoring civitai_24 (Decision-2) ===", flush=True)
    rows: List[Dict] = []
    for s in specs:
        res = _score_with_two_anchors(
            run_name=f"v2q_{s.name}_civ24",
            prompts_path=prompts_civ_path,
            run_dir=out_dir / f"{s.name}_civ24",
            primary_anchor=anchor_nova,
            primary_name="nova",
            secondary_anchor=anchor_silv,
            secondary_name="silv_la2b",
            cache_db=cache_db,
            workers=args.workers,
        )
        res["name"] = s.name
        res["kind"] = s.kind
        res["scale"] = s.scale
        rows.append(res)

    rows.sort(key=lambda r: r["composite"], reverse=True)
    _print_leaderboard(rows)
    winner = rows[0]
    winner_spec = by_name[winner["name"]]
    summary_path = out_dir / "v2_quick_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "references": REF_ROWS,
                "civitai_24": rows,
                "winner": winner["name"],
                "winner_composite": winner["composite"],
                "knowledge_24_winner": None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # ---------------- PHASE 4: knowledge_24 ON TOP CANDIDATE ----------------
    kn_result: Optional[Dict] = None
    if not args.skip_knowledge:
        kn_dir = out_dir / f"{winner_spec.name}_knowledge24"
        print(f"\n=== Phase 4: knowledge_24 on top candidate: {winner_spec.name} ({winner['composite']:.4f}) ===", flush=True)
        if not args.score_only and not _all_images_exist(kn_dir / "images", prompts_kn):
            from eval.run_eval import DEFAULT_NEGATIVE, generate_images_with_pipeline

            _ensure_pipe()
            assert pipe is not None and base_tf_sd is not None
            t0 = time.time()
            _apply_variant(pipe, winner_spec, base_tf_sd, dora_dir, purelora_dir, dora_delta_cache)
            generate_images_with_pipeline(
                pipe=pipe,
                prompts=prompts_kn,
                out_dir=kn_dir / "images",
                steps=args.steps,
                guidance_scale=args.guidance_scale,
                negative_prompt=DEFAULT_NEGATIVE,
                batch_size=eval_bs,
                skip_existing=True,
            )
            _check_la_unchanged()
            print(f"[Gen] {winner_spec.name}_knowledge24 finished in {time.time() - t0:.1f}s", flush=True)

        kn_result = _score_with_two_anchors(
            run_name=f"v2q_{winner_spec.name}_knowledge24",
            prompts_path=prompts_kn_path,
            run_dir=kn_dir,
            primary_anchor=anchor_kn_silv,
            primary_name="silv_la2b",
            secondary_anchor=anchor_kn_gem,
            secondary_name="gem_v1",
            cache_db=cache_db,
            workers=args.workers,
        )
        kn_result["variant"] = winner_spec.name
        print(
            f"[knowledge_24] {winner_spec.name}: composite={kn_result['composite']:.4f} "
            f"(ref v2_dora34=0.4804, silv_la2b=0.4697) | "
            f"vs silv_la2b={_fmt_pw(kn_result.get('vs_silv_la2b'))} | "
            f"vs gem_v1={_fmt_pw(kn_result.get('vs_gem_v1'))}",
            flush=True,
        )

    if pipe is not None:
        del pipe, base_tf_sd, dora_delta_cache
        gc.collect()

    summary = {
        "config": {
            "variants": [s.name for s in specs],
            "purelora": {
                "lora_rank": args.lora_rank,
                "attn_rank": args.attn_rank,
                "lora_alpha": args.lora_alpha,
                "lr": args.lr,
                "attn_lr_mult": args.attn_lr_mult,
                "early_lr_mult": args.early_lr_mult,
                "late_cv_lr_mult": args.late_cv_lr_mult,
                "late_blocks_start": args.late_blocks_start,
                "kl_weight": args.kl_weight,
                "beta_nft": args.beta_nft,
                "epochs": args.epochs,
                "save_every": args.save_every,
                "nft_bs": nft_bs,
                "nft_ga": nft_ga,
            },
            "eval_steps": args.steps,
            "guidance_scale": args.guidance_scale,
            "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        },
        "references": REF_ROWS,
        "civitai_24": rows,
        "winner": winner["name"],
        "winner_composite": winner["composite"],
        "knowledge_24_winner": kn_result,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== QUICK A/B COMPLETE in {(time.time() - t_all) / 60.0:.1f}m ===")
    print(f"Saved summary -> {summary_path}", flush=True)

    if args.unassign_when_done:
        try:
            from google.colab import runtime  # type: ignore

            print("[ab_v2_quick] Unassigning Colab runtime...", flush=True)
            runtime.unassign()
        except Exception as exc:
            print(f"[ab_v2_quick] Could not unassign runtime: {exc}", flush=True)


if __name__ == "__main__":
    main()
