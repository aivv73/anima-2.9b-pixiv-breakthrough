"""Stage 1: Joint 40-Layer Harmonization SFT + SPARE (Aug 2026) for Anima-2.9B.

Breakthrough upgrades:
  1. Unfreezes/harmonizes ALL 40 CosmosTransformer3DModel blocks via high-rank DoRA + low-LR
     AnimaLLMAdapter (eliminating Preview v1's 28-frozen / 12-new layer seam).
  2. SPARE (Structural Parameter-Free Affinity Regularization for Flow Matching, Aug 2026):
     Aligns intermediate transformer token affinities (block 16/40) with clean Wan-VAE latent
     token affinities via KL divergence across intra- and cross-image tokens.
     ZERO external encoder (no ImageNet/DINOv2 2.5D bias!), ZERO extra parameters!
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
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.common_anima import (
    attach_40layer_dora,
    build_layerwise_param_groups,
    choose_aspect_bucket,
    encode_image_to_normalized_latent,
    load_anima_pipeline,
    load_llm_adapter_pt,
    sample_flow_sigmas,
    save_anima_checkpoint,
)


def patchify_wan_latent_tokens(x_0: torch.Tensor) -> torch.Tensor:
    """Patchify normalized Wan latent [B, C=16, T=1, H_l, W_l] with patch_size=(1, 2, 2) -> [B, P, 64]."""
    bsz, c, t, h, w = x_0.shape
    # Ensure divisible by 2
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    x = x_0[:, :, :, :h2, :w2]
    x = x.reshape(bsz, c, t, h2 // 2, 2, w2 // 2, 2)
    x = x.permute(0, 2, 3, 5, 1, 4, 6).reshape(bsz, t * (h2 // 2) * (w2 // 2), c * 4)
    return x


def compute_spare_loss(
    h_mid: torch.Tensor,
    x_0_clean: torch.Tensor,
    tau: float = 0.1,
    max_tokens: int = 256,
) -> torch.Tensor:
    """SPARE (Aug 2026): KL divergence between clean-latent & intermediate-layer token affinities.

    Computes both intra-image and cross-image affinities over subsampled batch tokens.
    """
    z_tok = patchify_wan_latent_tokens(x_0_clean.detach().float())  # [B, P, 64]
    h_tok = h_mid.float()                                           # [B, P', D]

    p_common = min(z_tok.shape[1], h_tok.shape[1])
    z_flat = z_tok[:, :p_common, :].reshape(-1, z_tok.shape[-1])
    h_flat = h_tok[:, :p_common, :].reshape(-1, h_tok.shape[-1])

    total_n = z_flat.shape[0]
    if total_n > max_tokens:
        perm = torch.randperm(total_n, device=h_flat.device)[:max_tokens]
        z_flat = z_flat[perm]
        h_flat = h_flat[perm]

    z_norm = F.normalize(z_flat, dim=-1)
    h_norm = F.normalize(h_flat, dim=-1)

    # Pairwise cosine affinity matrices (intra + cross-image in batch)
    t_aff = (z_norm @ z_norm.T) / tau
    s_aff = (h_norm @ h_norm.T) / tau

    # Mask self-diagonal so attention focuses on structural relations between distinct tokens
    eye = torch.eye(t_aff.shape[0], device=t_aff.device, dtype=torch.bool)
    t_aff = t_aff.masked_fill(eye, -1e9)
    s_aff = s_aff.masked_fill(eye, -1e9)

    p_target = F.softmax(t_aff, dim=-1).detach()
    log_p_student = F.log_softmax(s_aff, dim=-1)
    return F.kl_div(log_p_student, p_target, reduction="batchmean")


def register_spare_hook(transformer, layer_idx: int) -> Tuple[List[torch.Tensor], Any]:
    """Attach a forward hook onto CosmosTransformer3DModel block `layer_idx` (works through PEFT wrapper)."""
    base = transformer.base_model.model if hasattr(transformer, "base_model") else transformer
    blocks = getattr(base, "transformer_blocks", None) or getattr(base, "blocks", None)
    if blocks is None or layer_idx >= len(blocks):
        raise ValueError(f"Could not find transformer block {layer_idx} for SPARE hook.")

    captured: List[torch.Tensor] = []

    def _hook(_module, _inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        captured.clear()
        captured.append(hidden)

    handle = blocks[layer_idx].register_forward_hook(_hook)
    return captured, handle


def _apply_caption_dropout(caption: str, rng: random.Random, nl_only_prob: float, tag_only_prob: float) -> str:
    if (nl_only_prob <= 0.0 and tag_only_prob <= 0.0) or ". " not in caption:
        return caption
    tags_part, nl_part = caption.split(". ", 1)
    tags_part = tags_part.strip()
    nl_part = nl_part.strip()
    if len(nl_part) < 40 or len(tags_part) < 10:
        return caption
    u = rng.random()
    if u < nl_only_prob:
        return nl_part
    if u < nl_only_prob + tag_only_prob:
        return tags_part
    return caption


@torch.no_grad()
def precache_dataset(
    pipe,
    records: List[Dict[str, Any]],
    cache_dir: Path,
    max_sequence_length: int = 512,
    image_root: Optional[Path] = None,
    hires_frac: float = 0.0,
    nl_only_prob: float = 0.0,
    tag_only_prob: float = 0.0,
    val_ids: Optional[set] = None,
    seed: int = 42,
) -> List[Tuple[Path, bool]]:
    """Pre-encode images via Wan VAE and captions via Qwen3 + T5 tokenizer.

    Returns list of `(pt_path, is_val)` pairs. Validation items keep full hybrid captions and 1024px buckets.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    cached_files: List[Tuple[Path, bool]] = []
    val_ids = val_ids or set()
    rng = random.Random(seed)
    n_hires = 0
    n_nl = 0
    n_tag = 0

    pipe.vae.to(device)
    pipe.text_encoder.to(device)
    pipe.transformer.to("cpu")
    torch.cuda.empty_cache()

    for idx, rec in enumerate(records, 1):
        raw_path = Path(rec["image_path"])
        if not raw_path.exists() and image_root is not None:
            raw_path = image_root / raw_path.name
        raw_caption = str(rec.get("caption", "")).strip()
        if not raw_path.exists() or not raw_caption:
            continue

        rid = str(rec.get("id", raw_path.name))
        is_val = rid in val_ids
        if is_val:
            caption = raw_caption
            want_hires = False
        else:
            caption = _apply_caption_dropout(raw_caption, rng, nl_only_prob, tag_only_prob)
            if caption != raw_caption:
                if ". " not in raw_caption or caption == raw_caption.split(". ", 1)[1].strip():
                    n_nl += 1
                else:
                    n_tag += 1
            want_hires = hires_frac > 0.0 and rng.random() < hires_frac

        with Image.open(raw_path) as im:
            use_hires = want_hires and max(im.width, im.height) >= 1350
            bw, bh = choose_aspect_bucket(im.width, im.height, hires=use_hires)
            if use_hires:
                n_hires += 1

            key_str = f"{raw_path.name}:{caption}:{bw}x{bh}" if (hires_frac > 0.0) else f"{raw_path.name}:{caption}"
            key = hashlib.sha1(key_str.encode("utf-8")).hexdigest()[:16]
            out_pt = cache_dir / f"{key}.pt"
            if out_pt.exists():
                cached_files.append((out_pt, is_val))
                continue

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
                "x_0": x_0.squeeze(0).to(torch.bfloat16).cpu(),
                "width": bw,
                "height": bh,
                "qwen_hidden": qwen_hidden.squeeze(0),
                "t5_ids": t5_ids.squeeze(0),
            },
            out_pt,
        )
        cached_files.append((out_pt, is_val))
        if idx % 100 == 0 or idx == len(records):
            print(f"[Pre-cache] {idx}/{len(records)} cached", flush=True)

    if hires_frac > 0.0 or nl_only_prob > 0.0 or tag_only_prob > 0.0:
        print(
            f"[Pre-cache] Augmentations applied (train only): hires={n_hires}, nl_only={n_nl}, tag_only={n_tag}",
            flush=True,
        )
    return cached_files


def run_llm_adapter_single(
    llm_adapter, qwen_hidden: torch.Tensor, t5_ids: torch.Tensor, target_len: int = 512
) -> torch.Tensor:
    adapted = llm_adapter(
        source_hidden_states=qwen_hidden.unsqueeze(0),
        target_input_ids=t5_ids.unsqueeze(0),
    )
    seq_len = adapted.shape[1]
    if seq_len < target_len:
        pad = torch.zeros(1, target_len - seq_len, adapted.shape[2], device=adapted.device, dtype=adapted.dtype)
        adapted = torch.cat([adapted, pad], dim=1)
    else:
        adapted = adapted[:, :target_len, :]
    return adapted


def build_bucketed_batches(
    cache_files: List[Path],
    batch_size: int,
    seed: int,
    hires_batch_size: Optional[int] = None,
) -> List[List[Path]]:
    by_bucket: Dict[Tuple[int, int], List[Path]] = defaultdict(list)
    for f in cache_files:
        meta = torch.load(f, map_location="cpu", weights_only=True)
        by_bucket[(int(meta["width"]), int(meta["height"]))].append(f)

    rng = random.Random(seed)
    batches: List[List[Path]] = []
    hb = hires_batch_size if hires_batch_size is not None else max(1, batch_size // 2)
    for (bw, bh), bucket_files in by_bucket.items():
        rng.shuffle(bucket_files)
        eff_bs = hb if (bw * bh > 1024 * 1024) else batch_size
        for i in range(0, len(bucket_files), eff_bs):
            chunk = bucket_files[i : i + eff_bs]
            if len(chunk) == eff_bs:
                batches.append(chunk)
    rng.shuffle(batches)
    return batches


def build_border_weight_map(
    h_l: int,
    w_l: int,
    border_weight: float,
    margin_frac: float = 0.04,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Down-weight outer border & corner latent pixels to suppress residual frames/signatures."""
    mask = torch.ones((1, 1, 1, h_l, w_l), dtype=torch.float32, device=device)
    if border_weight >= 1.0:
        return mask
    mh = max(1, int(round(h_l * margin_frac)))
    mw = max(1, int(round(w_l * margin_frac)))
    mask[:, :, :, :mh, :] = border_weight
    mask[:, :, :, -mh:, :] = border_weight
    mask[:, :, :, :, :mw] = border_weight
    mask[:, :, :, :, -mw:] = border_weight
    # Extra down-weight on the 4 signature corners (8% x 8%)
    ch = max(2, int(round(h_l * 0.08)))
    cw = max(2, int(round(w_l * 0.08)))
    corner_w = border_weight * 0.5
    mask[:, :, :, :ch, :cw] = torch.minimum(mask[:, :, :, :ch, :cw], torch.tensor(corner_w, device=device))
    mask[:, :, :, :ch, -cw:] = torch.minimum(mask[:, :, :, :ch, -cw:], torch.tensor(corner_w, device=device))
    mask[:, :, :, -ch:, :cw] = torch.minimum(mask[:, :, :, -ch:, :cw], torch.tensor(corner_w, device=device))
    mask[:, :, :, -ch:, -cw:] = torch.minimum(mask[:, :, :, -ch:, -cw:], torch.tensor(corner_w, device=device))
    return mask / mask.mean()


@torch.no_grad()
def evaluate_deterministic_val_loss(
    transformer,
    llm_adapter,
    val_files: List[Path],
    device: torch.device,
    shift: float = 3.0,
) -> float:
    """spacepxl-style deterministic validation loss across fixed timesteps & fixed noise seeds.

    Eliminates noisy diffusion loss curves so LR/overfitting decisions are exact.
    """
    transformer.eval()
    llm_adapter.eval()
    fixed_sigmas = [0.15, 0.35, 0.55, 0.75, 0.90]
    losses: List[float] = []
    gen = torch.Generator(device=device).manual_seed(99991)

    for idx, vf in enumerate(val_files):
        item = torch.load(vf, map_location="cpu", weights_only=True)
        x_0 = item["x_0"].unsqueeze(0).to(device=device, dtype=torch.float32)
        bw, bh = int(item["width"]), int(item["height"])
        qh = item["qwen_hidden"].to(device=device, dtype=torch.bfloat16)
        t5 = item["t5_ids"].to(device=device)
        embeds = run_llm_adapter_single(llm_adapter, qh, t5)
        padding_mask = torch.zeros(1, 1, bh, bw, device=device, dtype=torch.bfloat16)

        # Deterministic shifted sigma + deterministic noise per val image
        u = fixed_sigmas[idx % len(fixed_sigmas)]
        sigma_val = (shift * u) / (1.0 + (shift - 1.0) * u)
        sigma = torch.tensor([sigma_val], device=device, dtype=torch.float32)
        eps = torch.randn(x_0.shape, generator=gen, device=device, dtype=torch.float32)
        x_t = (1.0 - sigma_val) * x_0 + sigma_val * eps
        v_target = eps - x_0

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred = transformer(
                hidden_states=x_t.to(torch.bfloat16),
                timestep=sigma.to(torch.bfloat16),
                encoder_hidden_states=embeds,
                padding_mask=padding_mask,
                return_dict=False,
            )[0].float()
            losses.append(float(F.mse_loss(v_pred, v_target).item()))

    transformer.train()
    return sum(losses) / max(len(losses), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Anima-2.9B 40-Layer Harmonization SFT + SPARE.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--image-root", default=None, help="Fallback dir containing golden WebP files (e.g. HF snapshot)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--comfy-ckpt", default=None, help="Optional base ComfyUI/Forge-Neo single-file .safetensors checkpoint")
    parser.add_argument("--llm-adapter-pt", default=None, help="Optional explicit llm_adapter .pt/.safetensors override (e.g. la2b_0.75_adapter.pt)")
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--attn-rank", type=int, default=None, help="Optional lower LoRA rank for attention (to_q/k/v/out.0); MLP keeps --lora-rank")
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--no-dora", action="store_true")
    parser.add_argument("--freeze-llm-adapter", action="store_true")
    parser.add_argument("--lr", type=float, default=5e-5, help="5e-5 recommended for large curated Anima datasets")
    parser.add_argument("--attn-lr-mult", type=float, default=1.0, help="LR multiplier for attention layers (e.g. 0.35 to protect @artist)")
    parser.add_argument("--early-lr-mult", type=float, default=1.0, help="LR multiplier for early blocks 0..early_blocks-1 (e.g. 1.3)")
    parser.add_argument("--early-blocks", type=int, default=13)
    parser.add_argument("--llm-adapter-lr", type=float, default=1e-5)
    parser.add_argument("--val-size", type=int, default=64, help="Held-out samples for spacepxl deterministic val loss")
    parser.add_argument("--val-every", type=int, default=100, help="Evaluate deterministic val loss every N optim steps")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hires-batch-size", type=int, default=None, help="Optional micro-batch size for >1MP buckets (default batch_size//2)")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional hard cap on optimizer steps (0 = full epochs)")
    parser.add_argument("--hires-frac", type=float, default=0.0, help="Fraction of >=1350px train images encoded in 1280px-area buckets")
    parser.add_argument("--nl-only-prob", type=float, default=0.0, help="Prob of keeping only NL suffix (after '. ') for hybrid train captions")
    parser.add_argument("--tag-only-prob", type=float, default=0.0, help="Prob of keeping only tag prefix (before '. ') for hybrid train captions")
    parser.add_argument("--border-mask-weight", type=float, default=1.0, help="Down-weight outer 4%% latent border & 8%% corners in FM MSE (1.0 disables)")
    parser.add_argument("--cfg-drop-prob", type=float, default=0.10)
    parser.add_argument("--shift", type=float, default=3.0)
    parser.add_argument("--spare-weight", type=float, default=0.05, help="SPARE affinity KL weight (0 disables)")
    parser.add_argument("--spare-layer", type=int, default=16, help="Mid-depth block index (out of 40) for SPARE")
    parser.add_argument("--spare-temp", type=float, default=0.10, help="Softmax temperature for SPARE")
    parser.add_argument("--spare-stop-frac", type=float, default=0.75, help="HASTE-style early-stop fraction for SPARE")
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--resume-from", default=None, help="Optional checkpoint dir (e.g. step_00200) to resume LoRA/DoRA + llm_adapter")
    parser.add_argument("--skip-micro-batches", type=int, default=0, help="Skip first N micro-batches of epoch 1 when resuming mid-epoch")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(l) for l in Path(args.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(records):,} captioned golden 2025-2026 records.")

    # Choose deterministic held-out val IDs BEFORE caching so val stays pure hybrid @ 1024px
    rec_ids = [str(r.get("id", Path(r["image_path"]).name)) for r in records]
    rng_split = random.Random(args.seed)
    shuffled_ids = list(rec_ids)
    rng_split.shuffle(shuffled_ids)
    val_n = min(args.val_size, max(0, len(shuffled_ids) // 10))
    val_ids = set(shuffled_ids[:val_n])

    pipe = load_anima_pipeline(
        model_id=args.model_id,
        comfy_ckpt=args.comfy_ckpt,
        llm_adapter_pt=args.llm_adapter_pt,
        dtype=torch.bfloat16,
        device="cpu",
    )
    tagged_files = precache_dataset(
        pipe,
        records,
        Path(args.cache_dir),
        image_root=Path(args.image_root) if args.image_root else None,
        hires_frac=args.hires_frac,
        nl_only_prob=args.nl_only_prob,
        tag_only_prob=args.tag_only_prob,
        val_ids=val_ids,
        seed=args.seed,
    )
    val_files = [p for p, is_v in tagged_files if is_v]
    train_files = [p for p, is_v in tagged_files if not is_v]
    print(f"Ready: {len(tagged_files):,} pre-cached | {len(train_files):,} train | {len(val_files):,} deterministic validation samples.")

    del pipe.vae
    del pipe.text_encoder
    transformer = pipe.transformer
    llm_adapter = pipe.llm_adapter
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    transformer.to(device=device, dtype=torch.bfloat16)
    try:
        transformer.enable_gradient_checkpointing(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        transformer.enable_gradient_checkpointing()
    if args.resume_from:
        from peft import PeftModel

        resume_dir = Path(args.resume_from)
        adapter_dir = resume_dir / "transformer_lora" if (resume_dir / "transformer_lora").exists() else resume_dir
        transformer = PeftModel.from_pretrained(transformer, str(adapter_dir), is_trainable=True)
        transformer.print_trainable_parameters()
        n_trainable = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
        if n_trainable == 0:
            raise RuntimeError(f"Resumed PEFT adapter from {adapter_dir} has 0 trainable parameters!")
        print(f"Resumed trainable transformer adapter from {adapter_dir}", flush=True)
    else:
        transformer = attach_40layer_dora(
            transformer,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            use_dora=not args.no_dora,
            attn_rank=args.attn_rank,
        )

    spare_captured: List[torch.Tensor] = []
    spare_handle = None
    if args.spare_weight > 0.0:
        spare_captured, spare_handle = register_spare_hook(transformer, args.spare_layer)
        print(f"SPARE enabled on block {args.spare_layer}/40 (weight={args.spare_weight}, stop_frac={args.spare_stop_frac})")

    llm_adapter.to(device=device, dtype=torch.bfloat16)
    if args.resume_from and not args.llm_adapter_pt:
        llm_ckpt = Path(args.resume_from) / "llm_adapter.pt"
        if llm_ckpt.exists():
            load_llm_adapter_pt(llm_adapter, llm_ckpt, dtype=torch.bfloat16)
    param_groups = build_layerwise_param_groups(
        transformer,
        base_lr=args.lr,
        attn_lr_mult=args.attn_lr_mult,
        early_lr_mult=args.early_lr_mult,
        early_blocks=args.early_blocks,
    )
    if not args.freeze_llm_adapter:
        llm_adapter.requires_grad_(True)
        param_groups.append({"params": list(llm_adapter.parameters()), "lr": args.llm_adapter_lr})
    else:
        llm_adapter.requires_grad_(False)

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.99), weight_decay=0.01)

    sample_batches = build_bucketed_batches(
        train_files, args.batch_size, seed=args.seed, hires_batch_size=args.hires_batch_size
    )
    total_micro = max(1, len(sample_batches) * args.epochs - args.skip_micro_batches)
    total_optim_steps = max(1, total_micro // args.grad_accum)
    if args.max_steps > 0:
        total_optim_steps = min(total_optim_steps, args.max_steps)
    warmup_steps = min(max(10, int(0.05 * total_optim_steps)), max(1, total_optim_steps // 4))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_optim_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    step_offset = 0
    if args.resume_from:
        meta_file = Path(args.resume_from) / "train_meta.json"
        if meta_file.exists():
            try:
                step_offset = int(json.loads(meta_file.read_text(encoding="utf-8")).get("step", 0))
            except Exception:
                step_offset = 0

    global_step = 0
    micro_step = 0
    acc_fm = 0.0
    acc_spare = 0.0
    t_start = time.time()

    transformer.train()
    if not args.freeze_llm_adapter:
        llm_adapter.train()

    if val_files:
        base_val = evaluate_deterministic_val_loss(transformer, llm_adapter, val_files, device, shift=args.shift)
        print(f"[DetVal] Step 0 baseline deterministic val loss = {base_val:.5f}", flush=True)
        if not args.freeze_llm_adapter:
            llm_adapter.train()

    border_mask_cache: Dict[Tuple[int, int], torch.Tensor] = {}
    stop_early = False
    for epoch in range(1, args.epochs + 1):
        if stop_early:
            break
        batches = build_bucketed_batches(
            train_files, args.batch_size, seed=args.seed + epoch, hires_batch_size=args.hires_batch_size
        )
        if epoch == 1 and args.skip_micro_batches > 0:
            skipped = min(args.skip_micro_batches, len(batches))
            batches = batches[skipped:]
            print(f"Skipped first {skipped} micro-batches of Epoch 1 (resuming unseen remainder).", flush=True)
        print(f"\n=== Stage 1 Harmonization SFT + SPARE | Epoch {epoch}/{args.epochs} | {len(batches)} micro-batches ===")

        for batch_paths in batches:
            loaded = [torch.load(p, map_location="cpu", weights_only=True) for p in batch_paths]
            x_0 = torch.stack([x["x_0"] for x in loaded], dim=0).to(device=device, dtype=torch.float32)
            bw, bh = int(loaded[0]["width"]), int(loaded[0]["height"])
            bsz = x_0.shape[0]

            cond_list = []
            for item in loaded:
                if random.random() < args.cfg_drop_prob:
                    cond_list.append(torch.zeros(1, 512, 1024, device=device, dtype=torch.bfloat16))
                else:
                    qh = item["qwen_hidden"].to(device=device, dtype=torch.bfloat16)
                    t5 = item["t5_ids"].to(device=device)
                    cond_list.append(run_llm_adapter_single(llm_adapter, qh, t5))
            prompt_embeds = torch.cat(cond_list, dim=0)

            sigma = sample_flow_sigmas(bsz, device=device, shift=args.shift)
            sigma_view = sigma.view(bsz, 1, 1, 1, 1)
            eps = torch.randn_like(x_0)
            x_t = (1.0 - sigma_view) * x_0 + sigma_view * eps
            v_target = eps - x_0
            padding_mask = torch.zeros(1, 1, bh, bw, device=device, dtype=torch.bfloat16)

            spare_active = (
                args.spare_weight > 0.0
                and (global_step / max(total_optim_steps, 1)) < args.spare_stop_frac
            )
            spare_captured.clear()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = transformer(
                    hidden_states=x_t.to(torch.bfloat16).requires_grad_(True),
                    timestep=sigma.to(torch.bfloat16),
                    encoder_hidden_states=prompt_embeds,
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0].float()
                if args.border_mask_weight < 1.0:
                    hw = (v_pred.shape[-2], v_pred.shape[-1])
                    if hw not in border_mask_cache:
                        border_mask_cache[hw] = build_border_weight_map(
                            hw[0], hw[1], args.border_mask_weight, device=device
                        )
                    fm_loss = ((v_pred - v_target).pow(2) * border_mask_cache[hw]).mean()
                else:
                    fm_loss = F.mse_loss(v_pred, v_target)

                spare_loss = torch.zeros((), device=device)
                if spare_active and spare_captured:
                    spare_loss = compute_spare_loss(
                        spare_captured[0], x_0, tau=args.spare_temp, max_tokens=256
                    )

                total_loss = fm_loss + args.spare_weight * spare_loss

            (total_loss / args.grad_accum).backward()
            acc_fm += float(fm_loss.item())
            acc_spare += float(spare_loss.item())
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
                    denom = 10 * args.grad_accum
                    elapsed = (time.time() - t_start) / 60.0
                    print(
                        f"step {global_step:4d}/{total_optim_steps} | fm_loss={acc_fm/denom:.4f} | "
                        f"spare={acc_spare/denom:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}m",
                        flush=True,
                    )
                    acc_fm = acc_spare = 0.0

                if val_files and global_step % args.val_every == 0:
                    val_loss = evaluate_deterministic_val_loss(
                        transformer, llm_adapter, val_files, device, shift=args.shift
                    )
                    if not args.freeze_llm_adapter:
                        llm_adapter.train()
                    print(f"[DetVal] Step {global_step:4d} deterministic val loss = {val_loss:.5f}", flush=True)

                if global_step % args.save_every == 0:
                    abs_step = step_offset + global_step
                    ckpt_dir = out_dir / f"step_{abs_step:05d}"
                    save_anima_checkpoint(
                        ckpt_dir,
                        transformer,
                        llm_adapter=None if args.freeze_llm_adapter else llm_adapter,
                        meta={"stage": "stage1_sft_spare", "step": abs_step, "epoch": epoch},
                    )
                    print(f"Saved checkpoint: {ckpt_dir}", flush=True)

                if args.max_steps > 0 and global_step >= args.max_steps:
                    print(f"Reached --max-steps={args.max_steps}; stopping Stage 1 cleanly.", flush=True)
                    stop_early = True
                    break

    if spare_handle is not None:
        spare_handle.remove()

    if val_files and (global_step == 0 or global_step % args.val_every != 0):
        val_loss = evaluate_deterministic_val_loss(
            transformer, llm_adapter, val_files, device, shift=args.shift
        )
        print(f"[DetVal] Final Step {global_step:4d} deterministic val loss = {val_loss:.5f}", flush=True)

    final_dir = out_dir / "final"
    save_anima_checkpoint(
        final_dir,
        transformer,
        llm_adapter=None if args.freeze_llm_adapter else llm_adapter,
        meta={"stage": "stage1_sft_spare", "step": step_offset + global_step, "epochs": args.epochs},
    )
    print(f"Stage 1 Harmonization SFT + SPARE complete! Final checkpoint: {final_dir}", flush=True)


if __name__ == "__main__":
    main()
