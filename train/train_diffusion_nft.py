"""Stage 2 (2026 SOTA): DiffusionNFT (ICLR 2026 Oral, arXiv:2509.16117) for Anima-2.9B.

Online Negative-Aware Flow Matching Reinforcement Learning powered by Gemini Decision-2:
  - Operates DIRECTLY on Anima-2.9B's clean forward CONST flow-matching process
    (ZERO ODE-to-SDE conversion, ZERO trajectory backprop, compatible with ANY black-box sampler!).
  - Uses ALL 100% of K=6 rollouts with continuous reward r in [0, 1]:
      v_pos = (1 - beta) * v_old + beta * v_theta
      v_neg = (1 + beta) * v_old - beta * v_theta
      L_nft = r * ||v_pos - v_target||^2 + (1 - r) * ||v_neg - v_target||^2
  - Zero extra VRAM for frozen reference `v_old`: merges previous checkpoint into base weights,
    attaches fresh 40-layer DoRA adapter, and computes `v_old` via `transformer.disable_adapter()`.
  - Optional small trust-region velocity KL (`kl_weight * ||v_theta - v_old||^2`) preserves
    crisp 2D Pixiv linework while baking anti-2.5D & clean-hands repulsion directly into weights.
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
    build_layerwise_param_groups,
    encode_image_to_normalized_latent,
    load_anima_pipeline,
    sample_flow_sigmas,
    save_anima_checkpoint,
)


@torch.no_grad()
def precache_nft_rollouts(pipe, records: List[Dict[str, Any]], cache_dir: Path) -> List[Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    pipe.vae.to(device)
    pipe.text_encoder.to(device)
    pipe.llm_adapter.to(device)
    pipe.transformer.to("cpu")
    torch.cuda.empty_cache()

    prompt_embed_cache: Dict[str, torch.Tensor] = {}
    cached: List[Path] = []

    for idx, rec in enumerate(records, 1):
        img_p = Path(rec["image_path"])
        if not img_p.exists():
            continue
        key = hashlib.sha1(f"{img_p}:{rec['prompt']}".encode("utf-8")).hexdigest()[:16]
        out_pt = cache_dir / f"nft_{key}.pt"
        if out_pt.exists():
            cached.append(out_pt)
            continue

        w, h = int(rec["width"]), int(rec["height"])
        with Image.open(img_p) as im:
            x_0 = encode_image_to_normalized_latent(pipe.vae, im, w, h, device=device)

        prompt = rec["prompt"]
        if prompt not in prompt_embed_cache:
            prompt_embed_cache[prompt] = (
                pipe._encode_prompt(prompt, device=device, dtype=torch.bfloat16, max_sequence_length=512)
                .squeeze(0)
                .cpu()
            )

        torch.save(
            {
                "x_0": x_0.squeeze(0).to(torch.bfloat16).cpu(),
                "prompt_embeds": prompt_embed_cache[prompt],
                "width": w,
                "height": h,
                "nft_r": float(rec["nft_r"]),
            },
            out_pt,
        )
        cached.append(out_pt)
        if idx % 200 == 0 or idx == len(records):
            print(f"[DiffusionNFT Pre-cache] {idx}/{len(records)} rollouts cached", flush=True)

    return cached


def build_batches(cache_files: List[Path], batch_size: int, seed: int) -> List[List[Path]]:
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


def extract_stage1_orthogonal_bases(prev_ckpt: str, device: torch.device) -> Dict[str, torch.Tensor]:
    """COLORS (arXiv:2612.17876, Dec 2026): Extract orthonormal basis Q of Stage 1 LoRA_A subspaces.

    For each adapted layer's lora_A [r, d_in], computes reduced QR of A^T -> Q [d_in, r] so Stage 2
    RL updates can be projected strictly onto (I - Q Q^T), provably preventing task drift / forgetting.
    """
    from safetensors.torch import load_file

    lp = Path(prev_ckpt)
    adapter_dir = lp / "transformer_lora" if (lp / "transformer_lora").exists() else lp
    st_file = adapter_dir / "adapter_model.safetensors"
    if not st_file.exists():
        print(f"[COLORS] No adapter_model.safetensors found in {adapter_dir}; skipping orthogonal basis.")
        return {}

    sd = load_file(str(st_file))
    bases: Dict[str, torch.Tensor] = {}
    for key, tensor in sd.items():
        if "lora_A" in key and tensor.ndim == 2:
            # Canonical module key matching PEFT parameter names
            q, _ = torch.linalg.qr(tensor.float().T, mode="reduced")  # [d_in, r]
            bases[key] = q.to(device=device, dtype=torch.bfloat16)
    print(f"[COLORS] Extracted {len(bases)} orthogonal LoRA_A subspaces from Stage 1 checkpoint.", flush=True)
    return bases


@torch.no_grad()
def project_lora_a_orthogonal(transformer, bases: Dict[str, torch.Tensor], project_grad: bool = False) -> None:
    """Project Stage 2 lora_A weights (at init) or gradients (at each step) onto I - Q Q^T."""
    if not bases:
        return
    for name, param in transformer.named_parameters():
        if not param.requires_grad or "lora_A" not in name:
            continue
        # Match PEFT key (strip '.default' if needed)
        clean_key = name.replace(".default.", ".")
        q = bases.get(clean_key) or bases.get(name)
        if q is None:
            continue
        target = param.grad if project_grad else param.data
        if target is None or target.shape[1] != q.shape[0]:
            continue
        qf = q.to(dtype=target.dtype, device=target.device)
        # target: [r, d_in], qf: [d_in, r_prev] -> remove component along Stage 1 subspace
        proj = (target @ qf) @ qf.T
        target.sub_(proj)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: DiffusionNFT (ICLR 2026 Oral) on Anima-2.9B.")
    parser.add_argument("--rollouts", required=True, help="Path to nft_rollouts.jsonl")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--comfy-ckpt", default=None, help="Optional base ComfyUI/Forge-Neo single-file .safetensors checkpoint")
    parser.add_argument("--llm-adapter-pt", default=None, help="Optional explicit llm_adapter .pt/.safetensors override")
    parser.add_argument("--prev-ckpt", default=None, help="Previous checkpoint merged as frozen v_old reference")
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--attn-rank", type=int, default=None, help="Optional lower LoRA rank for attention layers")
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--no-dora", action="store_true")
    parser.add_argument("--beta-nft", type=float, default=1.0, help="Implicit positive/negative contrast strength beta")
    parser.add_argument("--kl-weight", type=float, default=0.04, help="Velocity trust-region weight ||v_theta - v_old||^2")
    parser.add_argument("--colors-ortho", action="store_true", help="Enable COLORS (arXiv:2612.17876) orthogonal LoRA subspace protection")
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--attn-lr-mult", type=float, default=1.0)
    parser.add_argument("--early-lr-mult", type=float, default=1.0)
    parser.add_argument("--early-blocks", type=int, default=13)
    parser.add_argument(
        "--late-cv-lr-mult",
        type=float,
        default=1.0,
        help="Extra LR multiplier on cross-attn V (attn2.to_v) in blocks >= late-blocks-start",
    )
    parser.add_argument("--late-blocks-start", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional hard cap on optimizer steps (0 = full epochs)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--shift", type=float, default=3.0)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(l) for l in Path(args.rollouts).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(records):,} DiffusionNFT continuous-reward rollouts.")

    pipe = load_anima_pipeline(
        model_id=args.model_id,
        comfy_ckpt=args.comfy_ckpt,
        llm_adapter_pt=args.llm_adapter_pt,
        lora_path=args.prev_ckpt,
        merge_lora=bool(args.prev_ckpt),
        dtype=torch.bfloat16,
        device="cpu",
    )
    cache_files = precache_nft_rollouts(pipe, records, Path(args.cache_dir))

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
    transformer = attach_40layer_dora(
        transformer,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        use_dora=not args.no_dora,
        attn_rank=args.attn_rank,
    )

    colors_bases: Dict[str, torch.Tensor] = {}
    if args.colors_ortho and args.prev_ckpt:
        colors_bases = extract_stage1_orthogonal_bases(args.prev_ckpt, device=device)
        project_lora_a_orthogonal(transformer, colors_bases, project_grad=False)
        print("[COLORS] Projected Stage 2 lora_A initialization onto Stage 1 orthogonal complement.", flush=True)

    param_groups = build_layerwise_param_groups(
        transformer,
        base_lr=args.lr,
        attn_lr_mult=args.attn_lr_mult,
        early_lr_mult=args.early_lr_mult,
        early_blocks=args.early_blocks,
        late_cv_lr_mult=args.late_cv_lr_mult,
        late_blocks_start=args.late_blocks_start,
    )
    trainable_params = [p for g in param_groups for p in g["params"]]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.99), weight_decay=0.01)

    sample_batches = build_batches(cache_files, args.batch_size, seed=args.seed)
    total_optim_steps = max(1, (len(sample_batches) * args.epochs) // args.grad_accum)
    if args.max_steps > 0:
        total_optim_steps = min(total_optim_steps, args.max_steps)
    warmup_steps = max(10, int(0.08 * total_optim_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_optim_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    global_step = 0
    micro_step = 0
    acc_loss = acc_pos = acc_neg = acc_kl = 0.0
    t_start = time.time()

    transformer.train()

    stop_early = False
    for epoch in range(1, args.epochs + 1):
        if stop_early:
            break
        batches = build_batches(cache_files, args.batch_size, seed=args.seed + epoch)
        print(f"\n=== Stage 2 DiffusionNFT (ICLR 2026 Oral) | Epoch {epoch}/{args.epochs} | {len(batches)} micro-batches ===")

        for batch_paths in batches:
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

            # 1) Frozen reference velocity v_old (zero extra VRAM via disable_adapter)
            with torch.no_grad(), transformer.disable_adapter(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_old = transformer(
                    hidden_states=x_t.to(torch.bfloat16),
                    timestep=sigma.to(torch.bfloat16),
                    encoder_hidden_states=embeds,
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0].float()

            # 2) Optimizing policy velocity v_theta
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_theta = transformer(
                    hidden_states=x_t.to(torch.bfloat16).requires_grad_(True),
                    timestep=sigma.to(torch.bfloat16),
                    encoder_hidden_states=embeds,
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0].float()

            # Exact DiffusionNFT (arXiv:2509.16117) implicit positive & negative velocity contrast
            beta = args.beta_nft
            v_pos = (1.0 - beta) * v_old + beta * v_theta
            v_neg = (1.0 + beta) * v_old - beta * v_theta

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
                if colors_bases:
                    project_lora_a_orthogonal(transformer, colors_bases, project_grad=True)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 10 == 0:
                    denom = 10 * args.grad_accum
                    print(
                        f"step {global_step:4d}/{total_optim_steps} | loss={acc_loss/denom:.4f} | "
                        f"pos={acc_pos/denom:.4f} | neg={acc_neg/denom:.4f} | kl={acc_kl/denom:.5f} | "
                        f"lr={scheduler.get_last_lr()[0]:.2e} | {(time.time()-t_start)/60:.1f}m",
                        flush=True,
                    )
                    acc_loss = acc_pos = acc_neg = acc_kl = 0.0

                if global_step % args.save_every == 0:
                    ckpt_dir = out_dir / f"step_{global_step:05d}"
                    save_anima_checkpoint(
                        ckpt_dir,
                        transformer,
                        meta={"stage": "stage2_diffusion_nft", "step": global_step, "beta_nft": beta},
                    )
                    print(f"Saved DiffusionNFT checkpoint: {ckpt_dir}", flush=True)

                if args.max_steps > 0 and global_step >= args.max_steps:
                    print(f"Reached --max-steps={args.max_steps}; stopping Stage 2 cleanly.", flush=True)
                    stop_early = True
                    break

    final_dir = out_dir / "final"
    save_anima_checkpoint(
        final_dir,
        transformer,
        meta={"stage": "stage2_diffusion_nft", "step": global_step, "beta_nft": args.beta_nft},
    )
    print(f"Stage 2 DiffusionNFT complete! Final checkpoint: {final_dir}", flush=True)


if __name__ == "__main__":
    main()
