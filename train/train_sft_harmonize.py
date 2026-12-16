"""Stage 1: Joint 40-Layer Harmonization SFT for Anima-2.9B on Golden Pixiv 2D Dataset.

Fixes Preview v1's core bottleneck (28 frozen base layers + 12 newly trained layers) by
jointly training high-rank DoRA/LoRA across ALL 40 CosmosTransformer3DModel blocks plus
low-LR AnimaLLMAdapter harmonization using exact CONST flow-matching velocity loss.

Phase 1: Pre-caches Wan VAE latents + Qwen3-0.6B hidden states + T5 token IDs to disk,
         then unloads VAE and Qwen3 from VRAM so 80GB A100/H100 trains fast at 1024px.
Phase 2: Bucketed bf16 training with gradient checkpointing, 10% CFG caption dropout,
         and periodic checkpoints to Google Drive.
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
    choose_aspect_bucket,
    encode_image_to_normalized_latent,
    load_anima_pipeline,
    sample_flow_sigmas,
    save_anima_checkpoint,
)


@torch.no_grad()
def precache_dataset(
    pipe,
    records: List[Dict[str, Any]],
    cache_dir: Path,
    max_sequence_length: int = 512,
) -> List[Path]:
    """Pre-encode images via Wan VAE and captions via Qwen3 + T5 tokenizer."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    cached_files: List[Path] = []

    pipe.vae.to(device)
    pipe.text_encoder.to(device)
    pipe.transformer.to("cpu")
    torch.cuda.empty_cache()

    for idx, rec in enumerate(records, 1):
        img_path = Path(rec["image_path"])
        caption = str(rec.get("caption", "")).strip()
        if not img_path.exists() or not caption:
            continue

        key = hashlib.sha1(f"{img_path}:{caption}".encode("utf-8")).hexdigest()[:16]
        out_pt = cache_dir / f"{key}.pt"
        if out_pt.exists():
            cached_files.append(out_pt)
            continue

        with Image.open(img_path) as im:
            bw, bh = choose_aspect_bucket(im.width, im.height)
            x_0 = encode_image_to_normalized_latent(pipe.vae, im, bw, bh, device=device)

        qwen_in = pipe.tokenizer(
            [caption],
            padding=True,
            truncation=True,
            max_length=max_sequence_length,
            return_tensors="pt",
        )
        qwen_hidden = pipe.text_encoder(
            input_ids=qwen_in.input_ids.to(device),
            attention_mask=qwen_in.attention_mask.to(device),
        ).last_hidden_state.to(dtype=torch.bfloat16).cpu()

        t5_in = pipe.t5_tokenizer(
            [caption],
            padding=True,
            truncation=True,
            max_length=max_sequence_length,
            return_tensors="pt",
        )
        t5_ids = t5_in.input_ids.cpu()

        torch.save(
            {
                "x_0": x_0.squeeze(0).to(torch.bfloat16).cpu(),  # [16, 1, H//8, W//8]
                "width": bw,
                "height": bh,
                "qwen_hidden": qwen_hidden.squeeze(0),           # [L_q, 1024]
                "t5_ids": t5_ids.squeeze(0),                     # [L_t]
            },
            out_pt,
        )
        cached_files.append(out_pt)
        if idx % 100 == 0 or idx == len(records):
            print(f"[Pre-cache] {idx}/{len(records)} cached")

    return cached_files


def run_llm_adapter_single(llm_adapter, qwen_hidden: torch.Tensor, t5_ids: torch.Tensor, target_len: int = 512) -> torch.Tensor:
    """Run AnimaLLMAdapter on a single cached sample and pad/truncate to 512 tokens."""
    adapted = llm_adapter(
        source_hidden_states=qwen_hidden.unsqueeze(0),
        target_input_ids=t5_ids.unsqueeze(0),
    )  # [1, L, 1024]
    seq_len = adapted.shape[1]
    if seq_len < target_len:
        pad = torch.zeros(
            1, target_len - seq_len, adapted.shape[2], device=adapted.device, dtype=adapted.dtype
        )
        adapted = torch.cat([adapted, pad], dim=1)
    else:
        adapted = adapted[:, :target_len, :]
    return adapted


def build_bucketed_batches(cache_files: List[Path], batch_size: int, seed: int) -> List[List[Path]]:
    """Group cached samples by (width, height) so every batch has uniform latent shape."""
    by_bucket: Dict[Tuple[int, int], List[Path]] = defaultdict(list)
    for f in cache_files:
        meta = torch.load(f, map_location="cpu", weights_only=True)
        by_bucket[(int(meta["width"]), int(meta["height"]))].append(f)

    rng = random.Random(seed)
    batches: List[List[Path]] = []
    for bucket_files in by_bucket.values():
        rng.shuffle(bucket_files)
        for i in range(0, len(bucket_files), batch_size):
            chunk = bucket_files[i : i + batch_size]
            if len(chunk) == batch_size:
                batches.append(chunk)
    rng.shuffle(batches)
    return batches


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Anima-2.9B 40-Layer Harmonization SFT.")
    parser.add_argument("--manifest", required=True, help="Captioned golden JSONL manifest")
    parser.add_argument("--out-dir", required=True, help="Checkpoint output directory (e.g. on Google Drive)")
    parser.add_argument("--cache-dir", required=True, help="Disk cache dir for Wan latents + Qwen3 states")
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--no-dora", action="store_true")
    parser.add_argument("--freeze-llm-adapter", action="store_true")
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--llm-adapter-lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--cfg-drop-prob", type=float, default=0.10)
    parser.add_argument("--shift", type=float, default=3.0)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(l) for l in Path(args.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(records):,} captioned golden records.")

    pipe = load_anima_pipeline(model_id=args.model_id, dtype=torch.bfloat16, device="cpu")
    cache_files = precache_dataset(pipe, records, Path(args.cache_dir))
    print(f"Ready with {len(cache_files):,} pre-cached training items.")

    # Free VAE and Qwen3-0.6B from memory completely!
    del pipe.vae
    del pipe.text_encoder
    transformer = pipe.transformer
    llm_adapter = pipe.llm_adapter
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

    llm_adapter.to(device=device, dtype=torch.bfloat16)
    param_groups = [{"params": [p for p in transformer.parameters() if p.requires_grad], "lr": args.lr}]
    if not args.freeze_llm_adapter:
        llm_adapter.requires_grad_(True)
        param_groups.append({"params": list(llm_adapter.parameters()), "lr": args.llm_adapter_lr})
    else:
        llm_adapter.requires_grad_(False)

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.99), weight_decay=0.01)

    sample_batches = build_bucketed_batches(cache_files, args.batch_size, seed=args.seed)
    total_optim_steps = max(1, (len(sample_batches) * args.epochs) // args.grad_accum)
    warmup_steps = max(20, int(0.05 * total_optim_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_optim_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    global_step = 0
    micro_step = 0
    running_loss = 0.0
    t_start = time.time()

    transformer.train()
    if not args.freeze_llm_adapter:
        llm_adapter.train()

    for epoch in range(1, args.epochs + 1):
        batches = build_bucketed_batches(cache_files, args.batch_size, seed=args.seed + epoch)
        print(f"\n=== Stage 1 SFT Harmonization | Epoch {epoch}/{args.epochs} | {len(batches)} micro-batches ===")

        for batch_paths in batches:
            loaded = [torch.load(p, map_location="cpu", weights_only=True) for p in batch_paths]
            x_0 = torch.stack([x["x_0"] for x in loaded], dim=0).to(device=device, dtype=torch.float32)
            bw, bh = int(loaded[0]["width"]), int(loaded[0]["height"])
            bsz = x_0.shape[0]

            # Build conditioning embeddings with 10% unconditional dropout for strong CFG
            cond_list = []
            for item in loaded:
                if random.random() < args.cfg_drop_prob:
                    cond_list.append(torch.zeros(1, 512, 1024, device=device, dtype=torch.bfloat16))
                else:
                    qh = item["qwen_hidden"].to(device=device, dtype=torch.bfloat16)
                    t5 = item["t5_ids"].to(device=device)
                    cond_list.append(run_llm_adapter_single(llm_adapter, qh, t5))
            prompt_embeds = torch.cat(cond_list, dim=0)

            # Exact Anima CONST Flow-Matching objective:
            # x_t = (1 - sigma) * x_0 + sigma * eps, velocity target = eps - x_0
            sigma = sample_flow_sigmas(bsz, device=device, shift=args.shift)
            sigma_view = sigma.view(bsz, 1, 1, 1, 1)
            eps = torch.randn_like(x_0)
            x_t = (1.0 - sigma_view) * x_0 + sigma_view * eps
            v_target = eps - x_0

            padding_mask = torch.zeros(1, 1, bh, bw, device=device, dtype=torch.bfloat16)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = transformer(
                    hidden_states=x_t.to(torch.bfloat16),
                    timestep=sigma.to(torch.bfloat16),
                    encoder_hidden_states=prompt_embeds,
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0].float()
                loss = F.mse_loss(v_pred, v_target)
                scaled_loss = loss / args.grad_accum

            scaled_loss.backward()
            running_loss += float(loss.item())
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for g in param_groups for p in g["params"]], max_norm=1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 10 == 0:
                    avg_l = running_loss / (10 * args.grad_accum)
                    running_loss = 0.0
                    elapsed = (time.time() - t_start) / 60.0
                    print(
                        f"step {global_step:4d}/{total_optim_steps} | loss={avg_l:.4f} | "
                        f"lr={scheduler.get_last_lr()[0]:.2e} | elapsed={elapsed:.1f}m"
                    )

                if global_step % args.save_every == 0:
                    ckpt_dir = out_dir / f"step_{global_step:05d}"
                    save_anima_checkpoint(
                        ckpt_dir,
                        transformer,
                        llm_adapter=None if args.freeze_llm_adapter else llm_adapter,
                        meta={"stage": "stage1_sft", "step": global_step, "epoch": epoch},
                    )
                    print(f"Saved checkpoint: {ckpt_dir}")

    final_dir = out_dir / "final"
    save_anima_checkpoint(
        final_dir,
        transformer,
        llm_adapter=None if args.freeze_llm_adapter else llm_adapter,
        meta={"stage": "stage1_sft", "step": global_step, "epochs": args.epochs},
    )
    print(f"Stage 1 Harmonization SFT complete! Final checkpoint: {final_dir}")


if __name__ == "__main__":
    main()
