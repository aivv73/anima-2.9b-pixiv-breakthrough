"""Stage 2: Margin-Weighted Iterative Flow-DPO for Anima-2.9B powered by Gemini Decision-2.

Key design points:
  1. Zero extra VRAM for reference model: merges Stage 1 into base weights, attaches a fresh
     40-layer PEFT DoRA/LoRA adapter, and computes exact v_ref via `transformer.disable_adapter()`.
  2. Exact Anima CONST Flow-Matching DPO loss with shared (sigma, eps) across winner & loser:
       diff = -0.5 * beta * ((L_w - L_ref_w) - (L_l - L_ref_l))
       loss = -w_pair * logsigmoid(diff) + lambda_sft * L_w
  3. Calibrated `pair_weight` from Gemini Decision-2 prioritizes clear Pixiv 2D / clean-hands wins
     while SFT anchor preserves razor-sharp 2D anime linework.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.common_anima import (
    attach_40layer_dora,
    encode_image_to_normalized_latent,
    load_anima_pipeline,
    sample_flow_sigmas,
    save_anima_checkpoint,
)


@torch.no_grad()
def precache_dpo_pairs(
    pipe,
    pairs: List[Dict[str, Any]],
    cache_dir: Path,
) -> List[Path]:
    """Pre-encode (winner, loser) Wan VAE latents and AnimaLLMAdapter prompt embeddings."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    pipe.vae.to(device)
    pipe.text_encoder.to(device)
    pipe.llm_adapter.to(device)
    pipe.transformer.to("cpu")
    torch.cuda.empty_cache()

    cached: List[Path] = []
    for idx, p in enumerate(pairs, 1):
        wp = Path(p["winner_path"])
        lp = Path(p["loser_path"])
        if not wp.exists() or not lp.exists():
            continue

        key = hashlib.sha1(f"{wp}:{lp}:{p['prompt']}".encode("utf-8")).hexdigest()[:16]
        out_pt = cache_dir / f"pair_{key}.pt"
        if out_pt.exists():
            cached.append(out_pt)
            continue

        w = int(p.get("width", 896))
        h = int(p.get("height", 1152))
        with Image.open(wp) as im_w:
            x0_w = encode_image_to_normalized_latent(pipe.vae, im_w, w, h, device=device)
        with Image.open(lp) as im_l:
            x0_l = encode_image_to_normalized_latent(pipe.vae, im_l, w, h, device=device)

        prompt_embeds = pipe._encode_prompt(
            p["prompt"], device=device, dtype=torch.bfloat16, max_sequence_length=512
        )

        torch.save(
            {
                "x0_w": x0_w.squeeze(0).to(torch.bfloat16).cpu(),
                "x0_l": x0_l.squeeze(0).to(torch.bfloat16).cpu(),
                "prompt_embeds": prompt_embeds.squeeze(0).cpu(),  # [512, 1024]
                "width": w,
                "height": h,
                "pair_weight": float(p.get("pair_weight", 1.0)),
            },
            out_pt,
        )
        cached.append(out_pt)
        if idx % 50 == 0 or idx == len(pairs):
            print(f"[DPO Pre-cache] {idx}/{len(pairs)} pairs cached")

    return cached


def build_pair_batches(cache_files: List[Path], batch_size: int, seed: int) -> List[List[Path]]:
    by_bucket: Dict[Tuple[int, int], List[Path]] = defaultdict(list)
    for f in cache_files:
        d = torch.load(f, map_location="cpu", weights_only=True)
        by_bucket[(int(d["width"]), int(d["height"]))].append(f)

    rng = random.Random(seed)
    batches: List[List[Path]] = []
    for files in by_bucket.values():
        rng.shuffle(files)
        for i in range(0, len(files), batch_size):
            chunk = files[i : i + batch_size]
            if len(chunk) == batch_size:
                batches.append(chunk)
    rng.shuffle(batches)
    return batches


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Margin-Weighted Iterative Flow-DPO for Anima-2.9B.")
    parser.add_argument("--pairs", required=True, help="Path to dpo_pairs.jsonl")
    parser.add_argument("--out-dir", required=True, help="Output checkpoint directory (e.g. on Drive)")
    parser.add_argument("--cache-dir", required=True, help="Pre-cached DPO pair latents directory")
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--stage1-ckpt", default=None, help="Stage 1 harmonized checkpoint (becomes frozen ref!)")
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--no-dora", action="store_true")
    parser.add_argument("--beta-dpo", type=float, default=2500.0)
    parser.add_argument("--sft-anchor", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--shift", type=float, default=3.0)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = [json.loads(l) for l in Path(args.pairs).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(pairs):,} Flow-DPO pairs.")

    # Merge Stage 1 checkpoint into base weights so disable_adapter() == exact Stage 1 reference!
    pipe = load_anima_pipeline(
        model_id=args.model_id,
        lora_path=args.stage1_ckpt,
        merge_lora=bool(args.stage1_ckpt),
        dtype=torch.bfloat16,
        device="cpu",
    )
    cache_files = precache_dpo_pairs(pipe, pairs, Path(args.cache_dir))
    print(f"Ready with {len(cache_files):,} pre-cached DPO pairs.")

    transformer = pipe.transformer
    del pipe.vae
    del pipe.text_encoder
    del pipe.llm_adapter
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    transformer.to(device=device, dtype=torch.bfloat16)
    transformer.enable_gradient_checkpointing()
    transformer = attach_40layer_dora(
        transformer,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        use_dora=not args.no_dora,
    )

    trainable_params = [p for p in transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01)

    sample_batches = build_pair_batches(cache_files, args.batch_size, seed=args.seed)
    total_optim_steps = max(1, (len(sample_batches) * args.epochs) // args.grad_accum)
    warmup_steps = max(10, int(0.08 * total_optim_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_optim_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    global_step = 0
    micro_step = 0
    acc_loss = 0.0
    acc_pref_acc = 0.0
    acc_margin = 0.0
    t_start = time.time()

    transformer.train()

    for epoch in range(1, args.epochs + 1):
        batches = build_pair_batches(cache_files, args.batch_size, seed=args.seed + epoch)
        print(f"\n=== Stage 2 Flow-DPO | Epoch {epoch}/{args.epochs} | {len(batches)} micro-batches ===")

        for batch_paths in batches:
            loaded = [torch.load(p, map_location="cpu", weights_only=True) for p in batch_paths]
            x0_w = torch.stack([d["x0_w"] for d in loaded], dim=0).to(device=device, dtype=torch.float32)
            x0_l = torch.stack([d["x0_l"] for d in loaded], dim=0).to(device=device, dtype=torch.float32)
            embeds = torch.stack([d["prompt_embeds"] for d in loaded], dim=0).to(device=device, dtype=torch.bfloat16)
            weights = torch.tensor([d["pair_weight"] for d in loaded], device=device, dtype=torch.float32)
            bw, bh = int(loaded[0]["width"]), int(loaded[0]["height"])
            bsz = x0_w.shape[0]

            # Shared noise & timestep across winner and loser (variance-reduced Flow-DPO)
            sigma = sample_flow_sigmas(bsz, device=device, shift=args.shift)
            sigma_view = sigma.view(bsz, 1, 1, 1, 1)
            eps = torch.randn_like(x0_w)

            xt_w = (1.0 - sigma_view) * x0_w + sigma_view * eps
            xt_l = (1.0 - sigma_view) * x0_l + sigma_view * eps
            vt_w = eps - x0_w
            vt_l = eps - x0_l

            xt_cat = torch.cat([xt_w, xt_l], dim=0).to(torch.bfloat16)
            sigma_cat = torch.cat([sigma, sigma], dim=0).to(torch.bfloat16)
            embeds_cat = torch.cat([embeds, embeds], dim=0)
            padding_mask = torch.zeros(1, 1, bh, bw, device=device, dtype=torch.bfloat16)

            # 1) Policy forward pass (with adapter active)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pol = transformer(
                    hidden_states=xt_cat,
                    timestep=sigma_cat,
                    encoder_hidden_states=embeds_cat,
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0].float()
            v_pol_w, v_pol_l = v_pol.chunk(2, dim=0)
            loss_pol_w = (v_pol_w - vt_w).pow(2).mean(dim=(1, 2, 3, 4))
            loss_pol_l = (v_pol_l - vt_l).pow(2).mean(dim=(1, 2, 3, 4))

            # 2) Frozen reference forward pass (adapter disabled -> ZERO extra VRAM!)
            with torch.no_grad(), transformer.disable_adapter(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_ref = transformer(
                    hidden_states=xt_cat,
                    timestep=sigma_cat,
                    encoder_hidden_states=embeds_cat,
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0].float()
            v_ref_w, v_ref_l = v_ref.chunk(2, dim=0)
            loss_ref_w = (v_ref_w - vt_w).pow(2).mean(dim=(1, 2, 3, 4))
            loss_ref_l = (v_ref_l - vt_l).pow(2).mean(dim=(1, 2, 3, 4))

            # Flow-DPO implicit reward margin
            model_diff = loss_pol_w - loss_pol_l
            ref_diff = loss_ref_w - loss_ref_l
            inside_term = -0.5 * args.beta_dpo * (model_diff - ref_diff)
            dpo_loss = (-F.logsigmoid(inside_term) * weights).mean()
            sft_anchor_loss = loss_pol_w.mean()
            total_loss = dpo_loss + args.sft_anchor * sft_anchor_loss

            (total_loss / args.grad_accum).backward()

            acc_loss += float(total_loss.item())
            acc_pref_acc += float((inside_term > 0).float().mean().item())
            acc_margin += float(inside_term.mean().item())
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 5 == 0:
                    denom = 5 * args.grad_accum
                    print(
                        f"step {global_step:4d}/{total_optim_steps} | loss={acc_loss/denom:.4f} | "
                        f"implicit_acc={acc_pref_acc/denom:.1%} | margin={acc_margin/denom:+.3f} | "
                        f"lr={scheduler.get_last_lr()[0]:.2e} | {(time.time()-t_start)/60:.1f}m"
                    )
                    acc_loss = acc_pref_acc = acc_margin = 0.0

                if global_step % args.save_every == 0:
                    ckpt_dir = out_dir / f"step_{global_step:05d}"
                    save_anima_checkpoint(
                        ckpt_dir,
                        transformer,
                        meta={"stage": "stage2_flow_dpo", "step": global_step, "beta_dpo": args.beta_dpo},
                    )
                    print(f"Saved Flow-DPO checkpoint: {ckpt_dir}")

    final_dir = out_dir / "final"
    save_anima_checkpoint(
        final_dir,
        transformer,
        meta={"stage": "stage2_flow_dpo", "step": global_step, "beta_dpo": args.beta_dpo},
    )
    print(f"Stage 2 Flow-DPO complete! Final checkpoint: {final_dir}")


if __name__ == "__main__":
    main()
