"""Anima-Gem-2.9B v3 — Stage 3b: Riemannion 300-step DiffusionNFT + Full 80+10 Eval + Niche Artist la2b Ablation + Export.

Phases (100% resumable per checkpoint / split / image):
  1) Train Riemannion (arXiv:2507.12142v2) on fresh on-policy C2F-DiffusionNFT rollouts
     saving FP32 low-rank factor checkpoints at steps 100, 200, 300.
  2) Evaluate base_g1_0.25, riem_100, riem_200, riem_300, and exact FP32 soup50(200, 300)
     on Civitai-24 + Knowledge-24 + Lizardon-4 with blind order-debiased H2H vs base_g1_0.25.
  3) Validate the selected best_v3 winner on unseen Stress-32 (pointwise + blind H2H) and run
     the Niche Artists 6-prompt ablation (@g_yuusuke, @huke, @redjuice, @take, @mika pikazo, @ask)
     comparing Anima 2B Base | v2 | v3 (la2b 0.75 default) | v3 (la2b 1.00) | v3 (la2b 0.00),
     plus Kn24 pointwise + H2H check for v3 (la2b 1.00 vs 0.75).
  4) Export verified 928-key ComfyUI/Forge-Neo Anima-Gem-2.9B-v3-candidate.safetensors.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from diffusers import CosmosTransformer3DModel
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.run_eval import DEFAULT_NEGATIVE
from reward.decision_reward import DecisionRewardEngine
from train.common_anima import load_anima_pipeline
from train.convert_to_comfyui import (
    convert_comfyui_state_dict_to_diffusers,
    convert_state_dicts_to_comfyui,
)
from train.riemannion import (
    RiemannionOptimizer,
    apply_deltas_to_transformer,
    attach_riemann_lora,
    disable_riemann,
    load_riemann_deltas,
)
from train.train_diffusion_nft import (
    build_batches,
    precache_nft_rollouts,
    sample_flow_sigmas,
)


def _gpu_gen_batch_size() -> int:
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    return 6 if vram_gb >= 60 else 3


def generate_split(
    pipe,
    prompts: Sequence[Dict[str, Any]],
    img_dir: Path,
    bs: int,
    tag: str,
) -> None:
    img_dir.mkdir(parents=True, exist_ok=True)
    pending = [it for it in prompts if not (img_dir / f"{it['id']}.png").exists()]
    if not pending:
        print(f"  [{tag}] all {len(prompts)} exist — skipping.", flush=True)
        return
    buckets: Dict[Tuple[int, int, str, int, float], List[Dict[str, Any]]] = defaultdict(list)
    for it in pending:
        w = int(it.get("width", 896))
        h = int(it.get("height", 1152))
        neg = it["negative_prompt"] if "negative_prompt" in it else DEFAULT_NEGATIVE
        steps = int(it.get("steps", 30))
        cfg = float(it.get("cfg", 4.5))
        buckets[(w, h, neg, steps, cfg)].append(it)

    t0 = time.time()
    done = 0
    for (w, h, neg, steps, cfg), items in buckets.items():
        for i in range(0, len(items), bs):
            chunk = items[i : i + bs]
            gens = [
                torch.Generator(device="cuda").manual_seed(int(it.get("seed", 42)))
                for it in chunk
            ]
            with torch.inference_mode():
                out = pipe(
                    prompt=[it["prompt"] for it in chunk],
                    negative_prompt=[neg] * len(chunk),
                    width=w,
                    height=h,
                    num_inference_steps=steps,
                    guidance_scale=cfg,
                    generator=gens,
                )
            for it, im in zip(chunk, out.images):
                im.save(img_dir / f"{it['id']}.png")
            done += len(chunk)
    print(f"  [{tag}] generated {done}/{len(prompts)} imgs in {time.time() - t0:.1f}s", flush=True)


def score_split(
    engine: DecisionRewardEngine,
    prompts: Sequence[Dict[str, Any]],
    img_dir: Path,
    workers: int = 8,
) -> Dict[str, Any]:
    pairs = [(img_dir / f"{it['id']}.png", it["prompt"]) for it in prompts]
    res = engine.score_batch(pairs, max_workers=workers, ignore_errors=False)
    per_item: Dict[str, Any] = {}
    by_cat: Dict[str, List[float]] = defaultdict(list)
    composites: List[float] = []
    score_acc: Dict[str, List[float]] = defaultdict(list)
    def_acc: Dict[str, List[float]] = defaultdict(list)

    for it, r in zip(prompts, res):
        pid = it["id"]
        cat = it.get("category", "all")
        per_item[pid] = {
            "category": cat,
            "composite": round(r.composite_reward, 4),
            "scores": {k: round(v, 4) for k, v in r.scores.items()},
            "defects": {k: round(v, 4) for k, v in r.defects.items()},
        }
        composites.append(r.composite_reward)
        by_cat[cat].append(r.composite_reward)
        for k, v in r.scores.items():
            score_acc[k].append(v)
        for k, v in r.defects.items():
            def_acc[k].append(v)

    return {
        "n": len(composites),
        "mean_composite": round(sum(composites) / max(len(composites), 1), 4),
        "scores": {k: round(sum(v) / len(v), 4) for k, v in sorted(score_acc.items())},
        "defects": {k: round(sum(v) / len(v), 4) for k, v in sorted(def_acc.items())},
        "by_category": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())},
        "per_item": per_item,
    }


def run_h2h(
    engine: DecisionRewardEngine,
    prompts: Sequence[Dict[str, Any]],
    dir_a: Path,
    dir_b: Path,
    label_a: str,
    label_b: str,
    workers: int = 8,
) -> Dict[str, Any]:
    def _one(it: Dict[str, Any]):
        pid = it["id"]
        res = engine.compare_pair(
            dir_a / f"{pid}.png",
            dir_b / f"{pid}.png",
            it["prompt"],
            debiased_swap=True,
        )
        return pid, it.get("category", "all"), res

    rows: Dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_one, it) for it in prompts]
        for fut in concurrent.futures.as_completed(futs):
            pid, cat, res = fut.result()
            rows[pid] = {
                "category": cat,
                "p_a": round(res.p_a_wins, 4),
                "p_tie": round(res.p_tie, 4),
                "p_b": round(res.p_b_wins, 4),
                "margin": round(res.margin, 4),
                "sub": res.sub_winners,
            }

    n = len(rows)
    wins = sum(1 for r in rows.values() if r["margin"] > 0.0)
    dec_w = sum(1 for r in rows.values() if r["margin"] > 0.15)
    dec_l = sum(1 for r in rows.values() if r["margin"] < -0.15)
    dec_t = n - dec_w - dec_l
    mean_margin = sum(r["margin"] for r in rows.values()) / max(n, 1)

    sub_summary: Dict[str, Dict[str, float]] = {}
    any_sub = next(iter(rows.values()))["sub"] if rows else {}
    for sk in any_sub:
        ms = [r["sub"][sk]["p_a"] - r["sub"][sk]["p_b"] for r in rows.values() if sk in r["sub"]]
        sw = sum(1 for m in ms if m > 0.0)
        sub_summary[sk] = {"wins": sw, "n": len(ms), "mean_margin": round(sum(ms) / max(len(ms), 1), 4)}

    ordered = sorted(rows.items(), key=lambda kv: kv[1]["margin"])
    summary = {
        "a": label_a,
        "b": label_b,
        "n": n,
        "wins_a": wins,
        "decisive": {"W": dec_w, "T": dec_t, "L": dec_l},
        "mean_margin": round(mean_margin, 4),
        "sub": sub_summary,
        "top_pos": [(k, v["margin"]) for k, v in ordered[-5:][::-1]],
        "top_neg": [(k, v["margin"]) for k, v in ordered[:5]],
        "per_item": rows,
    }
    print(
        f"  [H2H] {label_a} vs {label_b}: {wins}/{n} (dec {dec_w}W/{dec_t}T/{dec_l}L) "
        f"margin={mean_margin:+.4f}",
        flush=True,
    )
    return summary


def make_grid(
    rows_spec: Sequence[Tuple[str, Sequence[Tuple[str, Path]]]],
    out_path: Path,
    cell_w: int = 384,
    cell_h: int = 480,
) -> None:
    if not rows_spec:
        return
    n_rows = len(rows_spec)
    n_cols = len(rows_spec[0][1])
    pad = 8
    header_h = 28
    canvas_w = pad + n_cols * (cell_w + pad)
    canvas_h = pad + n_rows * (cell_h + header_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    for r_idx, (row_title, cols) in enumerate(rows_spec):
        y0 = pad + r_idx * (cell_h + header_h + pad)
        for c_idx, (col_title, img_p) in enumerate(cols):
            x0 = pad + c_idx * (cell_w + pad)
            label = f"{row_title} | {col_title}" if c_idx == 0 else col_title
            draw.text((x0 + 4, y0 + 6), label[:52], fill=(235, 238, 245))
            if img_p.exists():
                im = Image.open(img_p).convert("RGB")
                im.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
                ox = x0 + (cell_w - im.width) // 2
                oy = y0 + header_h + (cell_h - im.height) // 2
                canvas.paste(im, (ox, oy))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)
    print(f"  [Grid] Saved {out_path} ({canvas_w}x{canvas_h})", flush=True)


def set_blended_llm_adapter(
    pipe,
    la_base29: Dict[str, torch.Tensor],
    la_base2b: Dict[str, torch.Tensor],
    alpha_2b: float,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    blended: Dict[str, torch.Tensor] = {}
    for k, t29 in la_base29.items():
        t2b = la_base2b[k]
        blended[k] = ((1.0 - alpha_2b) * t29.float() + alpha_2b * t2b.float()).to(dtype=dtype)
    pipe.llm_adapter.load_state_dict(blended, strict=True)


def train_riemannion_300(
    args: argparse.Namespace,
    out_dir: Path,
    cache_dir: Path,
) -> Dict[str, Any]:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_steps = sorted({int(s.strip()) for s in args.save_steps.split(",") if s.strip()})
    max_step = max(save_steps)
    forensics_path = out_dir / "riem300_forensics.json"

    if all((ckpt_dir / f"step_{s:05d}.safetensors").exists() for s in save_steps) and forensics_path.exists():
        print(f"[Phase 1] All Riemannion checkpoints {save_steps} already exist — skipping training.", flush=True)
        return json.loads(forensics_path.read_text(encoding="utf-8"))

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")

    records = [json.loads(l) for l in Path(args.rollouts_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[Phase 1] Loaded {len(records):,} fresh on-policy DiffusionNFT rollouts from {args.rollouts_jsonl}", flush=True)

    pipe = load_anima_pipeline(
        model_id=args.model_id,
        comfy_ckpt=args.comfy_ckpt,
        dtype=torch.bfloat16,
        device="cpu",
    )
    cache_files = precache_nft_rollouts(pipe, records, cache_dir / "nft_latents")

    transformer = pipe.transformer
    del pipe.vae
    del pipe.text_encoder
    del pipe.llm_adapter
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    transformer.to(device=device, dtype=torch.bfloat16)
    try:
        transformer.enable_gradient_checkpointing(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        transformer.enable_gradient_checkpointing()

    modules = attach_riemann_lora(
        transformer,
        base_lr=args.lr,
        mlp_rank=args.mlp_rank,
        attn_rank=args.attn_rank,
        attn_lr_mult=args.attn_lr_mult,
        early_lr_mult=args.early_lr_mult,
        early_blocks=args.early_blocks,
        seed=args.seed,
    )
    optimizer = RiemannionOptimizer(
        modules,
        beta=args.beta,
        wd=args.wd,
        mlp_rank=args.mlp_rank,
    )

    total_optim_steps = max_step
    warmup_steps = max(10, int(0.08 * total_optim_steps))

    def lr_scale_fn(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = (step_idx - warmup_steps) / max(1, total_optim_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    global_step = 0
    micro_step = 0
    epoch = 0
    acc_loss = acc_pos = acc_neg = acc_kl = 0.0
    history: List[Dict[str, Any]] = []
    t_start = time.time()
    transformer.train()

    while global_step < total_optim_steps:
        epoch += 1
        batches = build_batches(cache_files, args.batch_size, seed=args.seed + epoch)
        print(f"\n=== Phase 1 Riemannion DiffusionNFT | Epoch {epoch} | step {global_step}/{total_optim_steps} ===", flush=True)
        for batch_paths in batches:
            if global_step >= total_optim_steps:
                break
            loaded = [torch.load(p, map_location="cpu", weights_only=True) for p in batch_paths]
            x_0 = torch.stack([d["x_0"] for d in loaded], dim=0).to(device=device, dtype=torch.float32)
            embeds = torch.stack([d["prompt_embeds"] for d in loaded], dim=0).to(device=device, dtype=torch.bfloat16)
            r = torch.tensor([d["nft_r"] for d in loaded], device=device, dtype=torch.float32)
            bw, bh = int(loaded[0]["width"]), int(loaded[0]["height"])
            bsz = x_0.shape[0]

            sigma = sample_flow_sigmas(bsz, device=device, shift=args.shift)
            sigma_view = sigma.view(bsz, 1, 1, 1, 1)
            eps = torch.randn_like(x_0)
            x_t = (1.0 - sigma_view) * x_0 + sigma_view * eps
            v_target = eps - x_0
            padding_mask = torch.zeros(1, 1, bh, bw, device=device, dtype=torch.bfloat16)

            with torch.no_grad(), disable_riemann(modules), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_old = transformer(
                    hidden_states=x_t.to(torch.bfloat16),
                    timestep=sigma.to(torch.bfloat16),
                    encoder_hidden_states=embeds,
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0].float()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_theta = transformer(
                    hidden_states=x_t.to(torch.bfloat16).requires_grad_(True),
                    timestep=sigma.to(torch.bfloat16),
                    encoder_hidden_states=embeds,
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0].float()

            b_nft = args.beta_nft
            v_pos = (1.0 - b_nft) * v_old + b_nft * v_theta
            v_neg = (1.0 + b_nft) * v_old - b_nft * v_theta
            mse_pos = (v_pos - v_target).pow(2).mean(dim=(1, 2, 3, 4))
            mse_neg = (v_neg - v_target).pow(2).mean(dim=(1, 2, 3, 4))
            nft_loss = (r * mse_pos + (1.0 - r) * mse_neg).mean()
            kl_reg = (v_theta - v_old).pow(2).mean()
            total_loss = nft_loss + args.kl_weight * kl_reg

            (total_loss / args.grad_accum).backward()
            acc_loss += float(total_loss.item())
            acc_pos += float(mse_pos.mean().item())
            acc_neg += float(mse_neg.mean().item())
            acc_kl += float(kl_reg.item())
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                lrs = lr_scale_fn(global_step)
                step_info = optimizer.step(lr_scale=lrs)
                optimizer.zero_grad()
                global_step += 1

                if global_step % 10 == 0 or global_step in save_steps:
                    denom = (10 if global_step % 10 == 0 else (global_step % 10)) * args.grad_accum
                    elapsed = time.time() - t_start
                    s_per_step = elapsed / global_step
                    row = {
                        "step": global_step,
                        "loss": round(acc_loss / max(denom, 1), 4),
                        "pos": round(acc_pos / max(denom, 1), 4),
                        "neg": round(acc_neg / max(denom, 1), 4),
                        "kl": round(acc_kl / max(denom, 1), 5),
                        "lr_scale": round(lrs, 4),
                        "gate_mean": round(step_info["gate_mean"], 4),
                        "skipped_nan": int(step_info["skipped_nan"]),
                        "s_per_step": round(s_per_step, 2),
                    }
                    if global_step % 50 == 0 or global_step in save_steps:
                        row.update(optimizer.current_stats())
                    history.append(row)
                    print(
                        f"step {global_step:4d}/{total_optim_steps} | loss={row['loss']:.4f} | "
                        f"kl={row['kl']:.5f} | gate={row['gate_mean']:.3f} | nan={row['skipped_nan']} | "
                        f"{s_per_step:.2f}s/step"
                        + (f" | rel_l2={row['rel_l2']:.6f} erank_mlp={row['erank_mlp']} top1={row['top1_mlp']}" if "rel_l2" in row else ""),
                        flush=True,
                    )
                    acc_loss = acc_pos = acc_neg = acc_kl = 0.0

                if global_step in save_steps:
                    save_p = ckpt_dir / f"step_{global_step:05d}.safetensors"
                    optimizer.save_factors(save_p)
                    print(f"  [Saved] {save_p}", flush=True)

    forensics = {
        "config": {
            "lr": args.lr,
            "attn_lr_mult": args.attn_lr_mult,
            "early_lr_mult": args.early_lr_mult,
            "beta": args.beta,
            "wd": args.wd,
            "mlp_rank": args.mlp_rank,
            "attn_rank": args.attn_rank,
            "beta_nft": args.beta_nft,
            "kl_weight": args.kl_weight,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "steps": total_optim_steps,
            "rollouts": len(records),
        },
        "final_stats": optimizer.current_stats(),
        "skipped_nan": optimizer.skipped_nan,
        "total_minutes": round((time.time() - t_start) / 60.0, 2),
        "history": history,
    }
    forensics_path.write_text(json.dumps(forensics, indent=2), encoding="utf-8")

    del optimizer, modules, transformer
    gc.collect()
    torch.cuda.empty_cache()
    return forensics


def main() -> None:
    parser = argparse.ArgumentParser(description="Anima-Gem-2.9B v3 Stage 3b: Riemannion 300 + Eval + Export")
    parser.add_argument("--comfy-ckpt", required=True, help="Path to local v3_base_g1_0.25.safetensors")
    parser.add_argument("--rollouts-jsonl", required=True, help="Path to fresh v3 nft_rollouts.jsonl")
    parser.add_argument("--out-dir", required=True, help="Drive output directory for v3 Stage 3b")
    parser.add_argument("--cache-dir", default="/content/_v3_cache", help="Fast local SSD cache dir")
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--v2-ckpt", default=None, help="Optional local v2.safetensors for NicheArtists-6 reference")
    parser.add_argument("--base2b-ckpt", default=None, help="Optional local Anima 2B Base safetensors for la2b ablation + 2B NicheArtists-6 reference")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--save-steps", default="100,200,300")
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--attn-lr-mult", type=float, default=0.50)
    parser.add_argument("--early-lr-mult", type=float, default=1.20)
    parser.add_argument("--early-blocks", type=int, default=13)
    parser.add_argument("--mlp-rank", type=int, default=32)
    parser.add_argument("--attn-rank", type=int, default=16)
    parser.add_argument("--beta", type=float, default=0.90)
    parser.add_argument("--wd", type=float, default=0.003)
    parser.add_argument("--beta-nft", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=0.06)
    parser.add_argument("--shift", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--eval-workers", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # ==================== PHASE 1: TRAIN RIEMANNION 300 ====================
    forensics = train_riemannion_300(args, out_dir, cache_dir)

    # ==================== PHASE 2: CHECKPOINT & SOUP SHOOTOUT ====================
    print("\n=== Phase 2: Checkpoint & Soup Shootout (Civ24 + Kn24 + Lizardon-4) ===", flush=True)
    civ24 = json.loads((ROOT / "eval/prompts_civitai_anima_24.json").read_text(encoding="utf-8"))
    kn24 = json.loads((ROOT / "eval/prompts_anima_knowledge.json").read_text(encoding="utf-8"))
    liz4 = json.loads((ROOT / "eval/prompts_lizardon_4.json").read_text(encoding="utf-8"))
    stress32 = json.loads((ROOT / "eval/prompts_stress_32.json").read_text(encoding="utf-8"))
    niche6 = json.loads((ROOT / "eval/prompts_niche_artists_6.json").read_text(encoding="utf-8"))

    eval_dir = out_dir / "eval_v3"
    img_root = eval_dir / "images"
    eval_dir.mkdir(parents=True, exist_ok=True)

    pipe = load_anima_pipeline(
        model_id=args.model_id,
        comfy_ckpt=args.comfy_ckpt,
        dtype=torch.bfloat16,
        device="cuda",
    )
    base_tf_cpu = {k: v.detach().cpu().clone() for k, v in pipe.transformer.state_dict().items()}
    v3_default_la_cpu = {k: v.detach().cpu().clone() for k, v in pipe.llm_adapter.state_dict().items()}

    ckpt_dir = out_dir / "checkpoints"
    arm_recipes: Dict[str, Optional[List[Tuple[Path, float]]]] = {
        "base_g1_0.25": None,
        "riem_100": [(ckpt_dir / "step_00100.safetensors", 1.0)],
        "riem_200": [(ckpt_dir / "step_00200.safetensors", 1.0)],
        "riem_300": [(ckpt_dir / "step_00300.safetensors", 1.0)],
        "riem_soup50": [
            (ckpt_dir / "step_00200.safetensors", 0.5),
            (ckpt_dir / "step_00300.safetensors", 0.5),
        ],
    }

    bs = _gpu_gen_batch_size()
    arm_rel_l2: Dict[str, float] = {}
    for arm_name, recipe in arm_recipes.items():
        deltas = load_riemann_deltas(recipe) if recipe is not None else None
        rel_l2 = apply_deltas_to_transformer(pipe.transformer, base_tf_cpu, deltas, dtype=torch.bfloat16)
        arm_rel_l2[arm_name] = round(rel_l2, 6)
        print(f"\n[Gen Phase 2] arm={arm_name} | rel_l2={rel_l2:.6f}", flush=True)
        generate_split(pipe, civ24, img_root / arm_name / "civ24", bs, f"{arm_name}/civ24")
        generate_split(pipe, kn24, img_root / arm_name / "kn24", bs, f"{arm_name}/kn24")
        generate_split(pipe, liz4, img_root / arm_name / "liz4", bs, f"{arm_name}/liz4")
        del deltas

    engine = DecisionRewardEngine(cache_path=Path("/tmp/v3_eval_cache.sqlite"))
    pointwise_p2: Dict[str, Any] = {}
    h2h_p2: Dict[str, Any] = {}
    for arm_name in arm_recipes:
        s_civ = score_split(engine, civ24, img_root / arm_name / "civ24", workers=args.eval_workers)
        s_kn = score_split(engine, kn24, img_root / arm_name / "kn24", workers=args.eval_workers)
        m48 = round(0.5 * (s_civ["mean_composite"] + s_kn["mean_composite"]), 4)
        pointwise_p2[arm_name] = {
            "rel_l2": arm_rel_l2[arm_name],
            "mean_48": m48,
            "civ24": s_civ,
            "kn24": s_kn,
        }
        print(
            f"  [Pointwise] {arm_name:14s} | M48={m48:.4f} | Civ24={s_civ['mean_composite']:.4f} "
            f"| Kn24={s_kn['mean_composite']:.4f} | 25d={0.5*(s_civ['defects']['is_25d_or_3d_plastic']+s_kn['defects']['is_25d_or_3d_plastic']):.3f}",
            flush=True,
        )

    for arm_name in ["riem_100", "riem_200", "riem_300", "riem_soup50"]:
        h_civ = run_h2h(engine, civ24, img_root / arm_name / "civ24", img_root / "base_g1_0.25" / "civ24", arm_name, "base_g1_0.25", args.eval_workers)
        h_kn = run_h2h(engine, kn24, img_root / arm_name / "kn24", img_root / "base_g1_0.25" / "kn24", arm_name, "base_g1_0.25", args.eval_workers)
        h2h_p2[arm_name] = {
            "civ24": h_civ,
            "kn24": h_kn,
            "mean_margin_48": round(0.5 * (h_civ["mean_margin"] + h_kn["mean_margin"]), 4),
            "wins_48": h_civ["wins_a"] + h_kn["wins_a"],
        }

    # Select best v3 candidate by combined M48 + 0.5 * H2H margin vs base_g1_0.25
    candidates = ["riem_100", "riem_200", "riem_300", "riem_soup50"]
    best_arm = max(
        candidates,
        key=lambda a: pointwise_p2[a]["mean_48"] + 0.5 * h2h_p2[a]["mean_margin_48"],
    )
    print(
        f"\n[Winner Phase 2] best_arm={best_arm} | M48={pointwise_p2[best_arm]['mean_48']:.4f} "
        f"| H2H_48 vs base_g1_0.25: {h2h_p2[best_arm]['wins_48']}/48 ({h2h_p2[best_arm]['mean_margin_48']:+.4f})",
        flush=True,
    )

    # Lizardon-4 comparison grid across all Phase 2 arms
    make_grid(
        [
            (
                it["id"],
                [(a, img_root / a / "liz4" / f"{it['id']}.png") for a in arm_recipes],
            )
            for it in liz4
        ],
        eval_dir / "lizardon_v3.jpg",
    )

    # ==================== PHASE 3: STRESS-32 + NICHE ARTISTS (@g_yuusuke) la2b ABLATION ====================
    print(f"\n=== Phase 3: Unseen Stress-32 + NicheArtists-6 (@g_yuusuke etc.) la2b Ablation ===", flush=True)
    # 3a) Stress-32 for base_g1_0.25 and best_arm
    apply_deltas_to_transformer(pipe.transformer, base_tf_cpu, None, dtype=torch.bfloat16)
    pipe.llm_adapter.load_state_dict(v3_default_la_cpu, strict=True)
    generate_split(pipe, stress32, img_root / "base_g1_0.25" / "stress32", bs, "base_g1_0.25/stress32")

    best_deltas = load_riemann_deltas(arm_recipes[best_arm])
    apply_deltas_to_transformer(pipe.transformer, base_tf_cpu, best_deltas, dtype=torch.bfloat16)
    pipe.llm_adapter.load_state_dict(v3_default_la_cpu, strict=True)
    generate_split(pipe, stress32, img_root / best_arm / "stress32", bs, f"{best_arm}/stress32")
    generate_split(pipe, niche6, img_root / "v3_la0.75" / "niche6", bs, "v3_la0.75/niche6")

    s32_base = score_split(engine, stress32, img_root / "base_g1_0.25" / "stress32", workers=args.eval_workers)
    s32_best = score_split(engine, stress32, img_root / best_arm / "stress32", workers=args.eval_workers)
    h32_best = run_h2h(
        engine,
        stress32,
        img_root / best_arm / "stress32",
        img_root / "base_g1_0.25" / "stress32",
        best_arm,
        "base_g1_0.25",
        args.eval_workers,
    )
    print(
        f"  [Stress-32] base_g1_0.25={s32_base['mean_composite']:.4f} -> {best_arm}={s32_best['mean_composite']:.4f} "
        f"({s32_best['mean_composite'] - s32_base['mean_composite']:+.4f}) | H2H={h32_best['wins_a']}/32 ({h32_best['mean_margin']:+.4f})",
        flush=True,
    )

    # Top-8 Stress-32 diffs grid
    s32_sorted = sorted(h32_best["per_item"].items(), key=lambda kv: abs(kv[1]["margin"]), reverse=True)[:8]
    make_grid(
        [
            (
                f"{pid} ({info['margin']:+.2f})",
                [
                    ("base_g1_0.25", img_root / "base_g1_0.25" / "stress32" / f"{pid}.png"),
                    (best_arm, img_root / best_arm / "stress32" / f"{pid}.png"),
                ],
            )
            for pid, info in s32_sorted
        ],
        eval_dir / "stress32_v3_top_diffs.jpg",
    )

    # 3b) NicheArtists-6 + la2b ablation (0.25 vs 0.50 vs 1.00) + v2 + Anima 2B Base
    niche_cols: List[Tuple[str, str]] = []
    la2b_ablation: Dict[str, Any] = {}

    if args.v2_ckpt and Path(args.v2_ckpt).exists():
        v2_sd = load_file(args.v2_ckpt, device="cpu")
        v2_tf, v2_la, _ = convert_comfyui_state_dict_to_diffusers(v2_sd, dtype=torch.bfloat16, expected_layers=40)
        pipe.transformer.load_state_dict(v2_tf, strict=True)
        pipe.llm_adapter.load_state_dict(v2_la, strict=True)
        generate_split(pipe, niche6, img_root / "v2" / "niche6", bs, "v2/niche6")
        niche_cols.append(("v2", "v2"))
        del v2_sd, v2_tf, v2_la

    # Restore best_arm transformer (default v2 llm_adapter = 0.75 * 2B + 0.25 * 2.9B)
    apply_deltas_to_transformer(pipe.transformer, base_tf_cpu, best_deltas, dtype=torch.bfloat16)
    niche_cols.append(("v3_la0.75", "v3_la0.75"))

    if args.base2b_ckpt and Path(args.base2b_ckpt).exists():
        diff_dir = Path(snapshot_download(args.model_id))
        cand = sorted((diff_dir / "llm_adapter").glob("*.safetensors")) or sorted((diff_dir / "llm_adapter").glob("*.bin"))
        assert cand, f"No llm_adapter weights found in {diff_dir / 'llm_adapter'}"
        raw_la29 = load_file(str(cand[0]), device="cpu") if cand[0].suffix == ".safetensors" else torch.load(cand[0], map_location="cpu", weights_only=True)
        la29_sd = {k[len("llm_adapter."):] if k.startswith("llm_adapter.") else k: v for k, v in raw_la29.items()}
        del raw_la29

        b2b_raw = load_file(args.base2b_ckpt, device="cpu")
        b2b_tf, la2b_sd, _ = convert_comfyui_state_dict_to_diffusers(b2b_raw, dtype=torch.bfloat16, expected_layers=28)
        del b2b_raw
        assert set(la29_sd.keys()) == set(la2b_sd.keys()), "llm_adapter key mismatch between 2.9B and 2B!"

        for alpha, tag in [(1.00, "v3_la1.00"), (0.00, "v3_la0.00")]:
            set_blended_llm_adapter(pipe, la29_sd, la2b_sd, alpha_2b=alpha, dtype=torch.bfloat16)
            generate_split(pipe, niche6, img_root / tag / "niche6", bs, f"{tag}/niche6")
            niche_cols.append((tag, tag))
            if alpha == 1.00:
                generate_split(pipe, kn24, img_root / tag / "kn24", bs, f"{tag}/kn24")
                la2b_ablation["v3_la1.00_kn24"] = score_split(engine, kn24, img_root / tag / "kn24", workers=args.eval_workers)
                la2b_ablation["v3_la1.00_vs_0.75_kn24_h2h"] = run_h2h(
                    engine, kn24, img_root / tag / "kn24", img_root / best_arm / "kn24",
                    "v3_la1.00", f"{best_arm}(la0.75)", args.eval_workers,
                )

        # Render native 28-layer Anima 2B Base on NicheArtists-6 as reference column #1!
        print("\n[Gen Niche-6] Loading native 28-layer Anima 2B Base for reference...", flush=True)
        cfg2b = dict(pipe.transformer.config)
        cfg2b["num_layers"] = 28
        tf2b = CosmosTransformer3DModel.from_config(cfg2b).to(dtype=torch.bfloat16)
        tf2b.load_state_dict(b2b_tf, strict=True)
        old_tf = pipe.transformer
        old_tf.to("cpu")
        torch.cuda.empty_cache()
        pipe.transformer = tf2b.to("cuda")
        pipe.llm_adapter.load_state_dict(la2b_sd, strict=True)
        generate_split(pipe, niche6, img_root / "anima_2b_base" / "niche6", bs, "anima_2b_base/niche6")
        niche_cols.insert(0, ("anima_2b_base", "anima_2b_base"))
        pipe.transformer = old_tf.to("cuda")
        del tf2b, b2b_tf, la2b_sd, la29_sd
        gc.collect()
        torch.cuda.empty_cache()

    niche_scores: Dict[str, Any] = {}
    for col_title, col_dir in niche_cols:
        niche_scores[col_title] = score_split(engine, niche6, img_root / col_dir / "niche6", workers=args.eval_workers)
    make_grid(
        [
            (
                f"{it['id']} {it['artist']}",
                [(col_title, img_root / col_dir / "niche6" / f"{it['id']}.png") for col_title, col_dir in niche_cols],
            )
            for it in niche6
        ],
        eval_dir / "niche_artists_v3.jpg",
    )

    # ==================== PHASE 4: EXPORT VERIFIED 928-KEY COMFYUI CANDIDATE ====================
    print(f"\n=== Phase 4: Exporting Verified 928-Key ComfyUI Candidate ({best_arm}) ===", flush=True)
    export_dir = out_dir / "export_v3"
    export_dir.mkdir(parents=True, exist_ok=True)
    export_path = export_dir / f"Anima-Gem-2.9B-v3-{best_arm}.safetensors"

    merged_tf_cpu: Dict[str, torch.Tensor] = {}
    for k, base_t in base_tf_cpu.items():
        if k in best_deltas:
            merged_tf_cpu[k] = (base_t.float() + best_deltas[k].float()).to(torch.bfloat16)
        else:
            merged_tf_cpu[k] = base_t.to(torch.bfloat16)
    comfy_sd = convert_state_dicts_to_comfyui(merged_tf_cpu, v3_default_la_cpu, dtype=torch.bfloat16)
    assert len(comfy_sd) == 928, f"Expected 928 ComfyUI keys, got {len(comfy_sd)}"
    bad = [k for k, v in comfy_sd.items() if not torch.isfinite(v.float()).all()]
    assert not bad, f"Non-finite tensors in export: {bad[:5]}"
    local_export = cache_dir / export_path.name
    save_file(comfy_sd, str(local_export), metadata={"format": "pt"})
    shutil.copy2(local_export, export_path)
    print(f"  [Export] Saved verified 928-key ComfyUI checkpoint -> {export_path} ({export_path.stat().st_size / 1e9:.2f} GB)", flush=True)

    summary = {
        "best_arm": best_arm,
        "export_path": str(export_path),
        "forensics": forensics,
        "phase2_pointwise": pointwise_p2,
        "phase2_h2h_vs_base_g1_0.25": h2h_p2,
        "phase3_stress32": {
            "base_g1_0.25": s32_base,
            "best_arm": s32_best,
            "h2h": h32_best,
        },
        "phase3_niche_artists_6": niche_scores,
        "phase3_la2b_ablation": la2b_ablation,
    }
    (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    engine.close()

    print("\n================ v3 STAGE 3b COMPLETE ================", flush=True)
    print(f"Winner: {best_arm} (rel_l2={arm_rel_l2[best_arm]})", flush=True)
    print(f"  Civ24+Kn24 M48 : base={pointwise_p2['base_g1_0.25']['mean_48']:.4f} -> {best_arm}={pointwise_p2[best_arm]['mean_48']:.4f} | H2H={h2h_p2[best_arm]['wins_48']}/48 ({h2h_p2[best_arm]['mean_margin_48']:+.4f})", flush=True)
    print(f"  Stress-32      : base={s32_base['mean_composite']:.4f} -> {best_arm}={s32_best['mean_composite']:.4f} | H2H={h32_best['wins_a']}/32 ({h32_best['mean_margin']:+.4f})", flush=True)
    print(f"  NicheArtists-6 : " + " | ".join(f"{k}={v['mean_composite']:.4f}" for k, v in niche_scores.items()), flush=True)
    if "v3_la1.00_kn24" in la2b_ablation:
        print(f"  Kn24 la2b 1.00 : {la2b_ablation['v3_la1.00_kn24']['mean_composite']:.4f} (H2H vs la0.75: {la2b_ablation['v3_la1.00_vs_0.75_kn24_h2h']['wins_a']}/24, {la2b_ablation['v3_la1.00_vs_0.75_kn24_h2h']['mean_margin']:+.4f})", flush=True)
    print(f"  Exported 928k  : {export_path}", flush=True)


if __name__ == "__main__":
    main()
