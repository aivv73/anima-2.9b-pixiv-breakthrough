"""Train a native 40-layer 4-to-8-step (CFG 1.0) Turbo LoRA for `Anima-Gem-2.9B v3`
using a 2-stage on-policy pipeline on ONE frozen base model in VRAM:

  Stage 1 — Fast On-Policy Reflow + CFG-Distill Warmup:
    - Generate `N` (default 480) on-policy `(eps, x_0)` latent pairs from `Anima-Gem-2.9B v3`
      (`28 steps`, `CFG 4.5`, `euler`, `shift=3.0`) across 3 1MP aspect buckets.
    - Warm up `student` LoRA (`rank=64, alpha=64`, all 40 blocks, Attention + MLP) on
      straight trajectories `x_t = (1 - t) * x_0 + t * eps` at `CFG = 1.0`.

  Stage 2 — Data-Free DMD2 (Distribution Matching Distillation) + Reflow Anchor + EMA:
    - Multi-step Euler backward simulation matching ComfyUI `KSampler(euler, simple)` (`shift=3.0`).
    - All 3 roles share ONE frozen `Anima-Gem-2.9B v3` transformer via PEFT:
        * `real_score`: base model (`LoRA disabled`, `CFG = 4.5`)
        * `fake_score`: `critic` LoRA (`rank=32`, TTUR `critic_steps=4` per generator step)
        * `student`   : `turbo` LoRA (`rank=64`, `CFG = 1.0`) + EMA (`decay=0.985`)
    - `0.15` Reflow anchor prevents CFG over-saturation and preserves pure-2D Pixiv palette.

  Stage 3 — Export & Stock ComfyUI Verification:
    - Exports native ComfyUI `Load LoRA` `.safetensors` (`diffusion_model.blocks.{0..39}.*.lora_down/up/alpha`, 1,200 tensors).
    - Renders visual validation grids at Stage 1 and DMD2 steps 200 / 400 / 600:
      `Teacher 30s CFG4.5 | Turbo 8s CFG1.0 | Turbo 6s CFG1.0 | Turbo 4s CFG1.0`.
    - Optionally verifies the exported LoRA inside real ComfyUI on BOTH `BF16` and `INT8`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model
from PIL import Image, ImageDraw
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.common_anima import get_wan_vae_stats, load_anima_pipeline, sample_flow_sigmas
from train.train_sft_harmonize import run_llm_adapter_single

DEFAULT_NEG = (
    "worst quality, low quality, blurry, jpeg artifacts, watermark, signature, "
    "bad anatomy, bad hands, extra fingers, deformed eyes"
)

TRAIN_BUCKETS: List[Tuple[int, int]] = [
    (896, 1152),
    (1024, 1024),
    (1152, 896),
]

TARGET_MODULES = [
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
]

# Diffusers PEFT suffix -> ComfyUI Anima diffusion_model suffix
PEFT_TO_COMFY_SUFFIX: Dict[str, str] = {
    "attn1.to_q": "self_attn.q_proj",
    "attn1.to_k": "self_attn.k_proj",
    "attn1.to_v": "self_attn.v_proj",
    "attn1.to_out.0": "self_attn.output_proj",
    "attn2.to_q": "cross_attn.q_proj",
    "attn2.to_k": "cross_attn.k_proj",
    "attn2.to_v": "cross_attn.v_proj",
    "attn2.to_out.0": "cross_attn.output_proj",
    "ff.net.0.proj": "mlp.layer1",
    "ff.net.2": "mlp.layer2",
}

VAL_PROMPTS: List[Dict[str, Any]] = [
    {
        "id": "v1_frieren",
        "w": 896,
        "h": 1152,
        "seed": 1001,
        "prompt": (
            "masterpiece, best quality, newest, year 2025, 1girl, solo, frieren, sousou no frieren, "
            "white hair, twin tails, green eyes, pointy ears, white jacket, striped shirt, holding staff, "
            "standing in a sunlit meadow of blue flowers, gentle breeze, crisp 2d Japanese Pixiv anime illustration"
        ),
    },
    {
        "id": "v2_portrait_sun",
        "w": 896,
        "h": 1152,
        "seed": 2002,
        "prompt": (
            "masterpiece, best quality, newest, year 2025, 1girl, solo, upper body portrait, "
            "long straight dark blue hair, bright amber eyes, white lace collar dress, "
            "warm golden afternoon sunlight through cafe window, soft bokeh, gentle smile, clean 2d anime art"
        ),
    },
    {
        "id": "v3_miku_action",
        "w": 1024,
        "h": 1024,
        "seed": 3003,
        "prompt": (
            "masterpiece, best quality, newest, year 2025, 1girl, solo, hatsune miku, aqua twintails, "
            "dynamic mid-air leap over a futuristic Tokyo rooftop at sunset, glowing neon city below, "
            "flowing sleeves, joyful expression, dramatic anime key visual, sharp clean lineart"
        ),
    },
    {
        "id": "v4_two_girls_cafe",
        "w": 1152,
        "h": 896,
        "seed": 4004,
        "prompt": (
            "masterpiece, best quality, newest, year 2025, 2girls, cozy rainy twilight cafe interior, "
            "girl with pink bob hair sipping iced latte on left, girl with long black hair reading a book on right, "
            "warm golden table lamps, rain droplets on window glass, crisp 2d anime illustration"
        ),
    },
    {
        "id": "v5_cyber_biker",
        "w": 896,
        "h": 1152,
        "seed": 5005,
        "prompt": (
            "masterpiece, best quality, 1990s anime style, retro cel shading, 1girl, solo, cool cyberpunk girl "
            "leaning against a red futuristic motorcycle in a neon rain alley, leather jacket, sunglasses on forehead, "
            "holding a soda can, sharp black ink outlines, hand-painted 90s OVA anime aesthetic"
        ),
    },
    {
        "id": "v6_artist_ask",
        "w": 896,
        "h": 1152,
        "seed": 6006,
        "prompt": (
            "masterpiece, best quality, newest, year 2025, @ask, 1girl, solo, elegant noblewoman "
            "standing inside a grand marble library, silver hair in low bun, ruby eyes, ornate white and gold gown, "
            "floating dust motes in cathedral sunbeams, detailed 2d anime illustration"
        ),
    },
]


def make_shifted_sigmas(num_steps: int, shift: float = 3.0) -> List[float]:
    """Exact ComfyUI Anima `simple` / FlowMatchEulerDiscreteScheduler shifted sigma grid."""
    us = np.linspace(1.0, 0.0, num_steps + 1, dtype=np.float64)
    sigmas = [(shift * float(u)) / (1.0 + (shift - 1.0) * float(u)) if u > 0 else 0.0 for u in us]
    return sigmas


def load_training_prompts(max_prompts: int = 1200, seed: int = 42) -> List[Dict[str, Any]]:
    raw: List[Dict[str, Any]] = []
    for rel in ("data/v2_rl_prompts_600.json", "data/dpo_prompts_1500.json"):
        p = ROOT / rel
        if p.exists():
            raw.extend(json.loads(p.read_text(encoding="utf-8")))

    seen = set()
    cleaned: List[Dict[str, Any]] = []
    rng = random.Random(seed)
    rng.shuffle(raw)
    for item in raw:
        txt = (item.get("prompt") or "").strip()
        if not txt or len(txt) < 20 or txt in seen:
            continue
        seen.add(txt)
        w = int(item.get("width", 896))
        h = int(item.get("height", 1152))
        # Snap to our 3 clean 1MP buckets
        ar = w / max(h, 1)
        bw, bh = min(TRAIN_BUCKETS, key=lambda b: abs((b[0] / b[1]) - ar))
        cleaned.append({"prompt": txt, "w": bw, "h": bh})
        if len(cleaned) >= max_prompts:
            break
    assert len(cleaned) >= 100, f"Too few training prompts loaded: {len(cleaned)}"
    return cleaned


@torch.no_grad()
def encode_all_prompts(
    pipe,
    train_prompts: List[Dict[str, Any]],
    val_prompts: List[Dict[str, Any]],
    cache_path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"[Prompts] Loading cached prompt embeddings from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    print(f"[Prompts] Encoding {len(train_prompts)} train + {len(val_prompts)} val + 1 neg prompts...", flush=True)
    t0 = time.perf_counter()

    def _encode_one(text: str) -> torch.Tensor:
        qwen_in = pipe.tokenizer([text], padding=True, truncation=True, max_length=512, return_tensors="pt")
        qh = pipe.text_encoder(
            input_ids=qwen_in.input_ids.to(device),
            attention_mask=qwen_in.attention_mask.to(device),
        ).last_hidden_state.to(dtype=torch.bfloat16)
        t5_in = pipe.t5_tokenizer([text], padding=True, truncation=True, max_length=512, return_tensors="pt")
        adapted = run_llm_adapter_single(pipe.llm_adapter, qh.squeeze(0), t5_in.input_ids.to(device).squeeze(0))
        return adapted.squeeze(0).to(device="cpu", dtype=torch.bfloat16)  # [512, 1024]

    neg_embed = _encode_one(DEFAULT_NEG)
    train_embeds = []
    for idx, item in enumerate(train_prompts, 1):
        train_embeds.append(_encode_one(item["prompt"]))
        if idx % 200 == 0 or idx == len(train_prompts):
            print(f"  Encoded train {idx}/{len(train_prompts)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    val_embeds = [_encode_one(item["prompt"]) for item in val_prompts]

    payload = {
        "neg": neg_embed,
        "train_embeds": torch.stack(train_embeds, dim=0),  # [N, 512, 1024]
        "train_meta": [(it["w"], it["h"]) for it in train_prompts],
        "val_embeds": torch.stack(val_embeds, dim=0),      # [V, 512, 1024]
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    print(f"[Prompts] Saved cache ({cache_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return payload


@torch.no_grad()
def decode_latent_to_pil(vae, x_0: torch.Tensor, device: torch.device) -> Image.Image:
    mean, std = get_wan_vae_stats(vae, device=device, dtype=torch.float32)
    z = (x_0.to(device=device, dtype=torch.float32) * std + mean).to(dtype=vae.dtype)
    img = vae.decode(z, return_dict=False)[0]  # [1, 3, 1, H, W]
    arr = ((img[0, :, 0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    arr = arr.permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


@torch.no_grad()
def euler_sample_batch(
    transformer,
    eps: torch.Tensor,
    pos_embeds: torch.Tensor,
    neg_embed: Optional[torch.Tensor],
    w: int,
    h: int,
    num_steps: int,
    cfg: float,
    shift: float = 3.0,
) -> torch.Tensor:
    device = eps.device
    bsz = eps.shape[0]
    sigmas = make_shifted_sigmas(num_steps, shift=shift)
    pad_mask = torch.zeros(1, 1, h, w, device=device, dtype=torch.bfloat16)
    x = eps.float()

    use_cfg = cfg > 1.001 and neg_embed is not None
    if use_cfg:
        neg_b = neg_embed.unsqueeze(0).expand(bsz, -1, -1).to(device=device, dtype=torch.bfloat16)
        ctx_both = torch.cat([neg_b, pos_embeds.to(device=device, dtype=torch.bfloat16)], dim=0)
    else:
        ctx_pos = pos_embeds.to(device=device, dtype=torch.bfloat16)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(num_steps):
            t_cur, t_next = sigmas[i], sigmas[i + 1]
            dt = t_next - t_cur
            if use_cfg:
                x_in = torch.cat([x, x], dim=0).to(torch.bfloat16)
                t_in = torch.full((2 * bsz,), t_cur, device=device, dtype=torch.bfloat16)
                v_both = transformer(
                    hidden_states=x_in,
                    timestep=t_in,
                    encoder_hidden_states=ctx_both,
                    padding_mask=pad_mask,
                    return_dict=False,
                )[0].float()
                v_uncond, v_cond = v_both.chunk(2, dim=0)
                v = v_uncond + cfg * (v_cond - v_uncond)
            else:
                t_in = torch.full((bsz,), t_cur, device=device, dtype=torch.bfloat16)
                v = transformer(
                    hidden_states=x.to(torch.bfloat16),
                    timestep=t_in,
                    encoder_hidden_states=ctx_pos,
                    padding_mask=pad_mask,
                    return_dict=False,
                )[0].float()
            x = x + dt * v
    return x


@torch.no_grad()
def generate_reflow_pairs(
    transformer,
    prompt_cache: Dict[str, Any],
    pairs_dir: Path,
    num_pairs: int,
    batch_size: int,
    teacher_steps: int,
    teacher_cfg: float,
    shift: float,
    device: torch.device,
) -> List[Path]:
    pairs_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(pairs_dir.glob("pair_*.pt"))
    if len(existing) >= num_pairs:
        print(f"[Stage 1 Data] Found {len(existing)} cached teacher pairs in {pairs_dir}, reusing!", flush=True)
        return existing[:num_pairs]

    train_embeds: torch.Tensor = prompt_cache["train_embeds"]
    train_meta: List[Tuple[int, int]] = prompt_cache["train_meta"]
    neg_embed: torch.Tensor = prompt_cache["neg"]

    # Group indices by bucket so we run fast full batches
    by_bucket: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx in range(num_pairs):
        p_idx = idx % len(train_meta)
        by_bucket[train_meta[p_idx]].append(idx)

    print(
        f"[Stage 1 Data] Generating {num_pairs} on-policy teacher pairs "
        f"({teacher_steps} steps, CFG={teacher_cfg}, bs={batch_size})...",
        flush=True,
    )
    t0 = time.perf_counter()
    done = len(existing)

    for (bw, bh), idxs in by_bucket.items():
        pending = [i for i in idxs if not (pairs_dir / f"pair_{i:05d}.pt").exists()]
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            bsz = len(chunk)
            eps_list = []
            emb_list = []
            for idx in chunk:
                gen = torch.Generator(device="cpu").manual_seed(100000 + idx)
                eps_list.append(torch.randn((1, 16, 1, bh // 8, bw // 8), generator=gen, dtype=torch.float32))
                emb_list.append(train_embeds[idx % len(train_meta)])
            eps_b = torch.cat(eps_list, dim=0).to(device)
            emb_b = torch.stack(emb_list, dim=0).to(device=device, dtype=torch.bfloat16)

            x0_b = euler_sample_batch(
                transformer=transformer,
                eps=eps_b,
                pos_embeds=emb_b,
                neg_embed=neg_embed,
                w=bw,
                h=bh,
                num_steps=teacher_steps,
                cfg=teacher_cfg,
                shift=shift,
            )
            for j, idx in enumerate(chunk):
                torch.save(
                    {
                        "eps": eps_b[j].to(device="cpu", dtype=torch.bfloat16),
                        "x0": x0_b[j].to(device="cpu", dtype=torch.bfloat16),
                        "p_idx": idx % len(train_meta),
                        "w": bw,
                        "h": bh,
                    },
                    pairs_dir / f"pair_{idx:05d}.pt",
                )
            done += bsz
            if done % 32 == 0 or done >= num_pairs:
                elapsed = time.perf_counter() - t0
                rate = max(done - len(existing), 1) / max(elapsed, 1e-3)
                eta = (num_pairs - done) / max(rate, 1e-4)
                print(
                    f"  [Reflow Data] {done}/{num_pairs} pairs ({rate:.2f} img/s, elapsed {elapsed/60:.1f}m, ETA {eta/60:.1f}m)",
                    flush=True,
                )

    return sorted(pairs_dir.glob("pair_*.pt"))[:num_pairs]


def export_peft_to_comfy_lora(
    peft_model,
    adapter_name: str,
    alpha: float,
    out_path: Path,
    ema_state: Optional[Dict[str, torch.Tensor]] = None,
    meta: Optional[Dict[str, str]] = None,
) -> Path:
    """Export PEFT adapter (or its EMA weights) to stock ComfyUI `Load LoRA` `.safetensors`."""
    pat = re.compile(
        rf"^(?:base_model\.model\.)?transformer_blocks\.(\d+)\.(.+)\.(lora_A|lora_B)\.{re.escape(adapter_name)}\.weight$"
    )
    source = ema_state if ema_state is not None else dict(peft_model.named_parameters())
    out_sd: Dict[str, torch.Tensor] = {}
    alphas_seen = set()

    for name, tensor in source.items():
        m = pat.match(name)
        if not m:
            continue
        blk, diff_mod, side = m.group(1), m.group(2), m.group(3)
        comfy_mod = PEFT_TO_COMFY_SUFFIX.get(diff_mod)
        if comfy_mod is None:
            raise KeyError(f"Unmapped PEFT module for ComfyUI LoRA export: {diff_mod} (full={name})")
        prefix = f"diffusion_model.blocks.{blk}.{comfy_mod}"
        comfy_side = "lora_down.weight" if side == "lora_A" else "lora_up.weight"
        out_sd[f"{prefix}.{comfy_side}"] = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        if prefix not in alphas_seen:
            alphas_seen.add(prefix)
            out_sd[f"{prefix}.alpha"] = torch.tensor(float(alpha), dtype=torch.float32)

    expected = 40 * len(PEFT_TO_COMFY_SUFFIX) * 3
    assert len(out_sd) == expected, f"Expected {expected} ComfyUI LoRA tensors, got {len(out_sd)}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    md = {"format": "pt", "anima_gem_turbo": "2.9b_40l_cfg1"}
    if meta:
        md.update({k: str(v) for k, v in meta.items()})
    save_file(out_sd, str(out_path), metadata=md)
    print(f"[Export] Saved ComfyUI Turbo LoRA ({len(out_sd)} tensors, {out_path.stat().st_size / 1e6:.1f} MB) -> {out_path}", flush=True)
    return out_path


@torch.no_grad()
def render_validation_grid(
    transformer,
    vae,
    prompt_cache: Dict[str, Any],
    teacher_imgs: Dict[str, Image.Image],
    out_grid: Path,
    title_prefix: str,
    shift: float,
    device: torch.device,
    ema_state: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    """Render 6 held-out prompts at 8 / 6 / 4 steps (CFG=1.0) vs Teacher (30s CFG=4.5)."""
    # Temporarily swap in EMA weights if provided
    backup = {}
    if ema_state is not None:
        for n, p in transformer.named_parameters():
            if n in ema_state:
                backup[n] = p.detach().clone()
                p.copy_(ema_state[n].to(device=p.device, dtype=p.dtype))

    vae.to(device)
    val_embeds = prompt_cache["val_embeds"]
    step_list = [8, 6, 4]
    cols: List[str] = ["Teacher 30s CFG4.5"] + [f"{title_prefix} {s}s CFG1.0" for s in step_list]
    rows_imgs: List[Tuple[str, List[Image.Image]]] = []

    try:
        for i, vp in enumerate(VAL_PROMPTS):
            bw, bh = vp["w"], vp["h"]
            gen = torch.Generator(device="cpu").manual_seed(vp["seed"])
            eps = torch.randn((1, 16, 1, bh // 8, bw // 8), generator=gen, dtype=torch.float32).to(device)
            emb = val_embeds[i : i + 1].to(device=device, dtype=torch.bfloat16)

            row_list = [teacher_imgs[vp["id"]]]
            for st in step_list:
                x0 = euler_sample_batch(
                    transformer=transformer,
                    eps=eps,
                    pos_embeds=emb,
                    neg_embed=None,
                    w=bw,
                    h=bh,
                    num_steps=st,
                    cfg=1.0,
                    shift=shift,
                )
                row_list.append(decode_latent_to_pil(vae, x0, device))
            rows_imgs.append((vp["id"], row_list))
    finally:
        vae.to("cpu")
        if backup:
            for n, p in transformer.named_parameters():
                if n in backup:
                    p.copy_(backup[n])
            del backup
        torch.cuda.empty_cache()

    # Assemble visual comparison grid
    col_w, pad, hdr = 420, 12, 32
    row_hs = []
    resized = []
    for pid, ims in rows_imgs:
        th = int(round(ims[0].height * (col_w / ims[0].width)))
        row_hs.append(th)
        resized.append((pid, [im.resize((col_w, th), Image.Resampling.LANCZOS) for im in ims]))

    total_w = pad + len(cols) * (col_w + pad)
    total_h = pad + sum(hdr + h + pad for h in row_hs)
    canvas = Image.new("RGB", (total_w, total_h), (12, 15, 20))
    draw = ImageDraw.Draw(canvas)

    y = pad
    for (pid, ims), h in zip(resized, row_hs):
        for c_idx, (cname, im) in enumerate(zip(cols, ims)):
            x = pad + c_idx * (col_w + pad)
            lbl = f"{pid} | {cname}" if c_idx == 0 else cname
            draw.text((x + 6, y + 8), lbl, fill=(235, 240, 248))
            canvas.paste(im, (x, y + hdr))
        y += hdr + h + pad

    out_grid.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_grid, quality=92)
    print(f"[Val Grid] Saved -> {out_grid}", flush=True)


def set_adapter_grads(peft_model, active_name: str) -> None:
    peft_model.set_adapter(active_name)
    token = f".{active_name}."
    for n, p in peft_model.named_parameters():
        p.requires_grad_(token in n)


def roll_student_multistep_x0(
    peft_model,
    eps: torch.Tensor,
    pos_embeds: torch.Tensor,
    w: int,
    h: int,
    step_sigmas: List[float],
    k_idx: int,
    with_grad: bool,
) -> torch.Tensor:
    """Multi-step Euler simulation matching ComfyUI `KSampler(euler, simple)`:
    Runs steps `0 .. k_idx - 1` under `no_grad`, then predicts clean `x_gen = x_t - t * v` at `k_idx`."""
    device = eps.device
    bsz = eps.shape[0]
    pad_mask = torch.zeros(1, 1, h, w, device=device, dtype=torch.bfloat16)
    ctx = pos_embeds.to(device=device, dtype=torch.bfloat16)

    x = eps.float()
    if k_idx > 0:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for j in range(k_idx):
                t_cur, t_next = step_sigmas[j], step_sigmas[j + 1]
                t_in = torch.full((bsz,), t_cur, device=device, dtype=torch.bfloat16)
                v = peft_model(
                    hidden_states=x.to(torch.bfloat16),
                    timestep=t_in,
                    encoder_hidden_states=ctx,
                    padding_mask=pad_mask,
                    return_dict=False,
                )[0].float()
                x = x + (t_next - t_cur) * v

    t_k = step_sigmas[k_idx]
    t_in = torch.full((bsz,), t_k, device=device, dtype=torch.bfloat16)
    grad_ctx = torch.enable_grad() if with_grad else torch.no_grad()
    x_k = x.detach()
    with grad_ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_in = x_k.to(torch.bfloat16)
        if with_grad:
            x_in = x_in.requires_grad_(True)
        v_k = peft_model(
            hidden_states=x_in,
            timestep=t_in,
            encoder_hidden_states=ctx,
            padding_mask=pad_mask,
            return_dict=False,
        )[0].float()
        x_gen = x_k - t_k * v_k
    return x_gen


def verify_in_comfyui(comfy_dir: Path, lora_path: Path, out_dir: Path) -> None:
    """Verify exported `.safetensors` Turbo LoRA in real ComfyUI on BOTH BF16 and INT8."""
    if not (comfy_dir / "nodes.py").exists():
        print("[Comfy Verify] ComfyUI directory not found, skipping ComfyUI verification.", flush=True)
        return

    print("\n================ STAGE 3: Stock ComfyUI Verification (BF16 + INT8) ================", flush=True)
    if str(comfy_dir) not in sys.path:
        sys.path.insert(0, str(comfy_dir))
    old_cwd = os.getcwd()
    os.chdir(str(comfy_dir))
    try:
        import comfy.model_management as mm
        import comfy.sd
        import nodes

        te_dir = comfy_dir / "models" / "text_encoders"
        vae_dir = comfy_dir / "models" / "vae"
        dm_dir = comfy_dir / "models" / "diffusion_models"
        lora_dir = comfy_dir / "models" / "loras"
        for d in (te_dir, vae_dir, dm_dir, lora_dir):
            d.mkdir(parents=True, exist_ok=True)

        def _link(repo: str, filename: str, d: Path) -> Path:
            dst = d / Path(filename).name
            if dst.exists() and dst.stat().st_size > 1000:
                return dst
            src = Path(hf_hub_download(repo, filename))
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src)
            return dst

        _link("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors", te_dir)
        _link("circlestone-labs/Anima", "split_files/vae/qwen_image_vae.safetensors", vae_dir)
        p_bf16 = _link("aivv73/Anima-Gem-2.9B", "Anima-Gem-2.9B-v3.safetensors", dm_dir)
        p_int8 = _link("aivv73/Anima-Gem-2.9B", "Anima-Gem-2.9B-v3-int8.safetensors", dm_dir)

        dst_lora = lora_dir / lora_path.name
        if dst_lora.exists() or dst_lora.is_symlink():
            dst_lora.unlink()
        dst_lora.symlink_to(lora_path.resolve())

        clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
        vae = nodes.VAELoader().load_vae("qwen_image_vae.safetensors")[0]
        ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()
        lora_loader = nodes.LoraLoaderModelOnly()

        test_vps = VAL_PROMPTS[:4]
        conds = {}
        with torch.inference_mode():
            neg = ce.encode(clip06, DEFAULT_NEG)[0]
            for vp in test_vps:
                conds[vp["id"]] = (ce.encode(clip06, vp["prompt"])[0], neg)
        mm.unload_all_models()
        mm.soft_empty_cache()

        results: Dict[str, Dict[str, Image.Image]] = {}
        timings: Dict[str, float] = {}

        for tag, ckpt_p in (("BF16_8s", p_bf16), ("INT8_8s", p_int8)):
            mm.unload_all_models()
            mm.soft_empty_cache()
            model = comfy.sd.load_diffusion_model(str(ckpt_p))
            model_turbo = lora_loader.load_lora_model_only(model, lora_path.name, 1.0)[0]
            results[tag] = {}
            ts = []
            with torch.inference_mode():
                # 1 warm-up step
                vp0 = test_vps[0]
                lat0 = {"samples": torch.zeros([1, 16, vp0["h"] // 8, vp0["w"] // 8])}
                _ = ks.sample(model_turbo, vp0["seed"], 2, 1.0, "euler", "simple", conds[vp0["id"]][0], conds[vp0["id"]][1], lat0, denoise=1.0)[0]
                torch.cuda.synchronize()
                for vp in test_vps:
                    lat = {"samples": torch.zeros([1, 16, vp["h"] // 8, vp["w"] // 8])}
                    t0 = time.perf_counter()
                    samp = ks.sample(model_turbo, vp["seed"], 8, 1.0, "euler", "simple", conds[vp["id"]][0], conds[vp["id"]][1], lat, denoise=1.0)[0]
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t0)
                    arr = (vd.decode(vae, samp)[0][0].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                    results[tag][vp["id"]] = Image.fromarray(arr[:, :, :3])
            timings[tag] = round(sum(ts) / len(ts), 2)
            print(f"  [ComfyUI {tag}] avg_8step={timings[tag]:.2f}s/img", flush=True)
            del model, model_turbo
            mm.unload_all_models()
            mm.soft_empty_cache()

        # Save BF16 vs INT8 ComfyUI grid
        col_w, pad, hdr = 460, 12, 32
        row_hs = [int(round(results["BF16_8s"][vp["id"]].height * (col_w / results["BF16_8s"][vp["id"]].width))) for vp in test_vps]
        canvas = Image.new("RGB", (pad + 2 * (col_w + pad), pad + sum(hdr + h + pad for h in row_hs)), (12, 15, 20))
        draw = ImageDraw.Draw(canvas)
        y = pad
        for vp, h in zip(test_vps, row_hs):
            for c_idx, tag in enumerate(("BF16_8s", "INT8_8s")):
                x = pad + c_idx * (col_w + pad)
                draw.text((x + 6, y + 8), f"{vp['id']} | ComfyUI {tag} ({timings[tag]}s)", fill=(235, 240, 248))
                canvas.paste(results[tag][vp["id"]].resize((col_w, h), Image.Resampling.LANCZOS), (x, y + hdr))
            y += hdr + h + pad
        out_p = out_dir / "grid_comfy_verify_bf16_vs_int8.jpg"
        canvas.save(out_p, quality=93)
        print(f"  [Comfy Verify] Saved -> {out_p}", flush=True)
    finally:
        os.chdir(old_cwd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/drive/MyDrive/anima_waifu_breakthrough/turbo_29b_v1"))
    ap.add_argument("--comfy-dir", type=Path, default=Path("/content/ComfyUI"))
    ap.add_argument("--num-pairs", type=int, default=480, help="Stage-1 teacher (eps, x0) pairs")
    ap.add_argument("--pair-bs", type=int, default=8, help="Batch size for teacher pair generation")
    ap.add_argument("--reflow-bs", type=int, default=2, help="Micro-batch size for Stage-1 Reflow (auto-accum to eff_bs=8)")
    ap.add_argument("--dmd-bs", type=int, default=1, help="Micro-batch size for Stage-2 DMD2 (auto-accum to eff_bs=4)")
    ap.add_argument("--reflow-steps", type=int, default=500, help="Stage-1 Reflow warmup optimizer steps")
    ap.add_argument("--critic-warmup", type=int, default=40, help="Stage-2 initial critic-only steps")
    ap.add_argument("--dmd-steps", type=int, default=300, help="Stage-2 DMD2 generator updates")
    ap.add_argument("--critic-steps", type=int, default=3, help="Critic updates per generator step (TTUR via fresh replay)")
    ap.add_argument("--save-every", type=int, default=100, help="Export LoRA + validation grid + resume state every N DMD2 steps")
    ap.add_argument("--rank", type=int, default=64, help="Student Turbo LoRA rank")
    ap.add_argument("--critic-rank", type=int, default=32, help="Fake-score critic LoRA rank")
    ap.add_argument("--teacher-cfg", type=float, default=4.5)
    ap.add_argument("--teacher-steps", type=int, default=28)
    ap.add_argument("--target-steps", type=int, default=8)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--reflow-lr", type=float, default=1.5e-4)
    ap.add_argument("--dmd-gen-lr", type=float, default=5e-5)
    ap.add_argument("--dmd-critic-lr", type=float, default=1.5e-4)
    ap.add_argument("--anchor-weight", type=float, default=0.15)
    ap.add_argument("--ema-decay", type=float, default=0.985)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Turbo 2.9B] GPU: {torch.cuda.get_device_name(0)} | out_dir={out_dir}", flush=True)

    # 1. Load exact Anima-Gem-2.9B v3 checkpoint into Diffusers pipeline
    ckpt_v3 = hf_hub_download("aivv73/Anima-Gem-2.9B", "Anima-Gem-2.9B-v3.safetensors")
    pipe = load_anima_pipeline(
        model_id="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers",
        comfy_ckpt=ckpt_v3,
        dtype=torch.bfloat16,
        device="cuda",
    )

    # 2. Pre-encode diverse prompt pool & val prompts once, then offload text encoder + llm_adapter + VAE
    train_prompts = load_training_prompts(max_prompts=1200, seed=args.seed)
    prompt_cache = encode_all_prompts(pipe, train_prompts, VAL_PROMPTS, out_dir / "prompt_embeds_cache.pt", device)

    transformer = pipe.transformer
    vae = pipe.vae
    del pipe.text_encoder, pipe.llm_adapter
    pipe.text_encoder = None
    pipe.llm_adapter = None
    vae.to("cpu")
    torch.cuda.empty_cache()
    gc.collect()

    # 3. Render Teacher 30-step CFG=4.5 validation reference images (cached on disk)
    val_ref_dir = out_dir / "val_teacher_refs"
    val_ref_dir.mkdir(parents=True, exist_ok=True)
    teacher_imgs: Dict[str, Image.Image] = {}
    val_embeds = prompt_cache["val_embeds"]
    neg_embed = prompt_cache["neg"]
    vae.to(device)
    with torch.no_grad():
        for i, vp in enumerate(VAL_PROMPTS):
            rp = val_ref_dir / f"{vp['id']}.png"
            if rp.exists():
                teacher_imgs[vp["id"]] = Image.open(rp).convert("RGB")
                continue
            gen = torch.Generator(device="cpu").manual_seed(vp["seed"])
            eps = torch.randn((1, 16, 1, vp["h"] // 8, vp["w"] // 8), generator=gen, dtype=torch.float32).to(device)
            x0 = euler_sample_batch(
                transformer=transformer,
                eps=eps,
                pos_embeds=val_embeds[i : i + 1].to(device=device, dtype=torch.bfloat16),
                neg_embed=neg_embed,
                w=vp["w"],
                h=vp["h"],
                num_steps=30,
                cfg=args.teacher_cfg,
                shift=args.shift,
            )
            im = decode_latent_to_pil(vae, x0, device)
            im.save(rp)
            teacher_imgs[vp["id"]] = im
    vae.to("cpu")
    torch.cuda.empty_cache()
    print(f"[Val Refs] Ready {len(teacher_imgs)} teacher reference images.", flush=True)

    # 4. Stage 1A: Generate on-policy teacher pairs (eps, x0)
    pair_files = generate_reflow_pairs(
        transformer=transformer,
        prompt_cache=prompt_cache,
        pairs_dir=out_dir / "reflow_pairs",
        num_pairs=args.num_pairs,
        batch_size=args.pair_bs,
        teacher_steps=args.teacher_steps,
        teacher_cfg=args.teacher_cfg,
        shift=args.shift,
        device=device,
    )

    # Preload all teacher pairs into CPU RAM (~480 MB total) to eliminate Drive FUSE I/O during training
    pairs_by_bucket: Dict[Tuple[int, int], List[Tuple[torch.Tensor, torch.Tensor, int]]] = defaultdict(list)
    for pf in pair_files:
        d = torch.load(pf, map_location="cpu", weights_only=True)
        pairs_by_bucket[(int(d["w"]), int(d["h"]))].append((d["eps"], d["x0"], int(d["p_idx"])))
    bucket_keys = sorted(pairs_by_bucket.keys())
    print(f"[Pairs] Preloaded into RAM. Bucket counts: { {k: len(v) for k, v in pairs_by_bucket.items()} }", flush=True)

    # 5. Attach PEFT multi-adapter ("student" rank=64 + "critic" rank=32) on ONE frozen base model
    transformer.enable_gradient_checkpointing()
    student_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        target_modules=TARGET_MODULES,
        init_lora_weights="gaussian",
    )
    critic_cfg = LoraConfig(
        r=args.critic_rank,
        lora_alpha=args.critic_rank,
        target_modules=TARGET_MODULES,
        init_lora_weights="gaussian",
    )
    peft_model = get_peft_model(transformer, student_cfg, adapter_name="student")
    peft_model.add_adapter("critic", critic_cfg)
    peft_model.train()

    student_params = [p for n, p in peft_model.named_parameters() if ".student." in n]
    critic_params = [p for n, p in peft_model.named_parameters() if ".critic." in n]
    print(
        f"[PEFT] student params={sum(p.numel() for p in student_params)/1e6:.2f}M ({len(student_params)} tensors) | "
        f"critic params={sum(p.numel() for p in critic_params)/1e6:.2f}M ({len(critic_params)} tensors)",
        flush=True,
    )
    assert len(student_params) == 800 and len(critic_params) == 800

    train_embeds_cpu: torch.Tensor = prompt_cache["train_embeds"]
    train_meta: List[Tuple[int, int]] = prompt_cache["train_meta"]
    prompts_by_bucket: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, wh in enumerate(train_meta):
        prompts_by_bucket[wh].append(idx)

    # Precompute shifted Euler schedules for multi-step distillation (4, 6, and 8 steps)
    schedules_by_steps = {m: make_shifted_sigmas(m, shift=args.shift) for m in (4, 6, 8)}
    step_sigmas = schedules_by_steps[args.target_steps]
    grid_ts = torch.tensor(step_sigmas[:-1], dtype=torch.float32, device=device)

    def sample_dmd_schedule() -> Tuple[List[float], int]:
        """Sample a (schedule, k_idx) pair matching stock ComfyUI 4/6/8-step Euler schedules.
        Balanced across 4/6/8 steps and always runs >=1 Euler step before the gradient jump."""
        m = random.choices([4, 6, 8], weights=[0.40, 0.35, 0.25], k=1)[0]
        sched = schedules_by_steps[m]
        if random.random() < 0.5:
            k_idx = m - 1
        else:
            k_idx = random.randint(max(1, m // 2), m - 1)
        return sched, k_idx

    def sample_reflow_batch(bsz: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        bw, bh = random.choice(bucket_keys)
        chosen = random.choices(pairs_by_bucket[(bw, bh)], k=bsz)
        eps_l, x0_l, emb_l = [], [], []
        for eps_t, x0_t, p_idx in chosen:
            eps_l.append(eps_t)
            x0_l.append(x0_t)
            emb_l.append(train_embeds_cpu[p_idx])
        return (
            torch.stack(eps_l, dim=0).to(device=device, dtype=torch.float32),
            torch.stack(x0_l, dim=0).to(device=device, dtype=torch.float32),
            torch.stack(emb_l, dim=0).to(device=device, dtype=torch.bfloat16),
            bw,
            bh,
        )

    def sample_prompt_batch(bsz: int) -> Tuple[torch.Tensor, int, int]:
        bw, bh = random.choice(bucket_keys)
        p_idxs = random.choices(prompts_by_bucket[(bw, bh)], k=bsz)
        emb = torch.stack([train_embeds_cpu[i] for i in p_idxs], dim=0).to(device=device, dtype=torch.bfloat16)
        return emb, bw, bh

    # =========================================================================
    # STAGE 1B: On-Policy Reflow + CFG-Distill Warmup
    # =========================================================================
    stage1_pt = out_dir / "stage1_reflow_student.pt"
    if stage1_pt.exists():
        print(f"\n[Stage 1B] Resuming student LoRA weights from {stage1_pt}", flush=True)
        sd_s1 = torch.load(stage1_pt, map_location="cpu", weights_only=True)
        for n, p in peft_model.named_parameters():
            if n in sd_s1:
                p.data.copy_(sd_s1[n].to(device=p.device, dtype=p.dtype))
    else:
        print(f"\n================ STAGE 1B: Reflow + CFG-Distill Warmup ({args.reflow_steps} steps) ================", flush=True)
        set_adapter_grads(peft_model, "student")
        opt_s1 = torch.optim.AdamW(student_params, lr=args.reflow_lr, betas=(0.9, 0.99), weight_decay=1e-2)
        sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s1, T_max=args.reflow_steps, eta_min=args.reflow_lr * 0.2)

        t_s1 = time.perf_counter()
        loss_ema = 0.0
        reflow_accum = max(1, 8 // args.reflow_bs)
        for step in range(1, args.reflow_steps + 1):
            opt_s1.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(reflow_accum):  # eff_bs=8 regardless of GPU VRAM
                eps, x0, emb, bw, bh = sample_reflow_batch(args.reflow_bs)
                bsz = eps.shape[0]
                # 50% exact 8-step Euler nodes, 50% continuous shifted logit-normal
                if random.random() < 0.5:
                    t_idx = torch.randint(0, len(grid_ts), (bsz,), device=device)
                    sigma = grid_ts[t_idx]
                else:
                    sigma = sample_flow_sigmas(bsz, device=device, shift=args.shift)
                sv = sigma.view(bsz, 1, 1, 1, 1)
                x_t = (1.0 - sv) * x0 + sv * eps
                v_target = eps - x0
                pad_mask = torch.zeros(1, 1, bh, bw, device=device, dtype=torch.bfloat16)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_pred = peft_model(
                        hidden_states=x_t.to(torch.bfloat16).requires_grad_(True),
                        timestep=sigma.to(torch.bfloat16),
                        encoder_hidden_states=emb,
                        padding_mask=pad_mask,
                        return_dict=False,
                    )[0].float()
                    loss = F.mse_loss(v_pred, v_target) / float(reflow_accum)
                loss.backward()
                step_loss += float(loss.item())

            torch.nn.utils.clip_grad_norm_(student_params, 1.0)
            opt_s1.step()
            sched_s1.step()
            loss_ema = step_loss if step == 1 else (0.95 * loss_ema + 0.05 * step_loss)
            if step % 50 == 0 or step == 1 or step == args.reflow_steps:
                print(
                    f"  [Reflow {step:4d}/{args.reflow_steps}] loss={step_loss:.4f} (ema={loss_ema:.4f}) "
                    f"lr={sched_s1.get_last_lr()[0]:.2e} elapsed={(time.perf_counter()-t_s1)/60:.1f}m",
                    flush=True,
                )

        sd_s1 = {n: p.detach().cpu().clone() for n, p in peft_model.named_parameters() if ".student." in n}
        torch.save(sd_s1, stage1_pt)
        export_peft_to_comfy_lora(
            peft_model, "student", args.rank, out_dir / "Anima-Gem-2.9B-Turbo-stage1-reflow.safetensors",
            meta={"stage": "reflow_warmup", "steps": str(args.reflow_steps)},
        )
        peft_model.eval()
        render_validation_grid(
            peft_model, vae, prompt_cache, teacher_imgs,
            out_dir / "grid_stage1_reflow.jpg", "Reflow", args.shift, device,
        )
        peft_model.train()
        del opt_s1, sched_s1
        torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 2: Data-Free DMD2 (Multi-Step Euler + Fresh Replay Critic + EMA)
    # =========================================================================
    print(f"\n================ STAGE 2: DMD2 ({args.critic_warmup} critic warmup + {args.dmd_steps} DMD steps) ================", flush=True)
    opt_gen = torch.optim.AdamW(student_params, lr=args.dmd_gen_lr, betas=(0.9, 0.99), weight_decay=1e-2)
    opt_crit = torch.optim.AdamW(critic_params, lr=args.dmd_critic_lr, betas=(0.9, 0.99), weight_decay=1e-2)
    sched_gen = torch.optim.lr_scheduler.CosineAnnealingLR(opt_gen, T_max=args.dmd_steps, eta_min=args.dmd_gen_lr * 0.25)

    # EMA shadow of student LoRA parameters
    ema_state: Dict[str, torch.Tensor] = {
        n: p.detach().clone().float() for n, p in peft_model.named_parameters() if ".student." in n
    }

    # Tiny FIFO replay buffer of fresh student `x_gen` batches (stored on CPU in bf16).
    # Eliminates redundant multi-step student rollouts inside TTUR critic steps (~2.5x speedup!).
    dmd_accum = max(1, 4 // args.dmd_bs)
    replay_buf: deque = deque(maxlen=max(6, dmd_accum * 3))

    def train_critic_on_xgen(x_gen: torch.Tensor, emb: torch.Tensor, bw: int, bh: int) -> float:
        bsz = x_gen.shape[0]
        set_adapter_grads(peft_model, "critic")
        opt_crit.zero_grad(set_to_none=True)
        tau = sample_flow_sigmas(bsz, device=device, shift=args.shift).clamp(0.02, 0.98)
        tv = tau.view(bsz, 1, 1, 1, 1)
        eta = torch.randn_like(x_gen)
        x_tau = (1.0 - tv) * x_gen + tv * eta
        v_target = eta - x_gen
        pad_mask = torch.zeros(1, 1, bh, bw, device=device, dtype=torch.bfloat16)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_pred = peft_model(
                hidden_states=x_tau.to(torch.bfloat16).requires_grad_(True),
                timestep=tau.to(torch.bfloat16),
                encoder_hidden_states=emb,
                padding_mask=pad_mask,
                return_dict=False,
            )[0].float()
            loss_c = F.mse_loss(v_pred, v_target)
        loss_c.backward()
        torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
        opt_crit.step()
        return float(loss_c.item())

    def seed_replay_from_student(num_batches: int, bsz: int) -> None:
        peft_model.set_adapter("student")
        for _ in range(num_batches):
            emb, bw, bh = sample_prompt_batch(bsz)
            eps = torch.randn((bsz, 16, 1, bh // 8, bw // 8), device=device, dtype=torch.float32)
            sched, k_idx = sample_dmd_schedule()
            x_gen = roll_student_multistep_x0(peft_model, eps, emb, bw, bh, sched, k_idx, with_grad=False).detach()
            replay_buf.append((x_gen.cpu().to(torch.bfloat16), emb.detach().cpu(), bw, bh))

    # Resume Stage 2 cleanly if `dmd2_resume.pt` exists
    resume_pt = out_dir / "dmd2_resume.pt"
    start_step = 0
    if resume_pt.exists():
        ck = torch.load(resume_pt, map_location="cpu", weights_only=False)
        start_step = int(ck["step"])
        for n, p in peft_model.named_parameters():
            if n in ck["lora_state"]:
                p.data.copy_(ck["lora_state"][n].to(device=p.device, dtype=p.dtype))
        for n in ema_state:
            if n in ck["ema_state"]:
                ema_state[n] = ck["ema_state"][n].to(device=device, dtype=torch.float32)
        opt_gen.load_state_dict(ck["opt_gen"])
        opt_crit.load_state_dict(ck["opt_crit"])
        sched_gen.load_state_dict(ck["sched_gen"])
        print(f"[Stage 2] Resumed DMD2 state from step {start_step} ({resume_pt})", flush=True)
        seed_replay_from_student(num_batches=max(4, dmd_accum * 2), bsz=args.dmd_bs)
    else:
        # 2A: Fast critic-only warmup on a cached pool of frozen-student rollouts
        t_cw = time.perf_counter()
        n_pool = max(8, min(16, args.critic_warmup // 2))
        print(f"  [Critic Warmup] Pre-rolling {n_pool} frozen-student batches (bs={args.dmd_bs})...", flush=True)
        warmup_pool: List[Tuple[torch.Tensor, torch.Tensor, int, int]] = []
        peft_model.set_adapter("student")
        for _ in range(n_pool):
            emb, bw, bh = sample_prompt_batch(args.dmd_bs)
            eps = torch.randn((args.dmd_bs, 16, 1, bh // 8, bw // 8), device=device, dtype=torch.float32)
            sched, k_idx = sample_dmd_schedule()
            x_gen = roll_student_multistep_x0(peft_model, eps, emb, bw, bh, sched, k_idx, with_grad=False).detach()
            entry = (x_gen.cpu().to(torch.bfloat16), emb.detach().cpu(), bw, bh)
            warmup_pool.append(entry)
            replay_buf.append(entry)

        c_losses = []
        for cw in range(1, args.critic_warmup + 1):
            xg_cpu, emb_cpu, bw, bh = random.choice(warmup_pool)
            c_losses.append(
                train_critic_on_xgen(
                    xg_cpu.to(device=device, dtype=torch.float32),
                    emb_cpu.to(device=device, dtype=torch.bfloat16),
                    bw,
                    bh,
                )
            )
            if cw % 20 == 0 or cw == args.critic_warmup:
                print(
                    f"  [Critic Warmup {cw:3d}/{args.critic_warmup}] loss={sum(c_losses[-20:])/len(c_losses[-20:]):.4f} "
                    f"({time.perf_counter()-t_cw:.1f}s)",
                    flush=True,
                )
        del warmup_pool

    # 2B: Main DMD2 alternating loop
    t_dmd = time.perf_counter()
    dmd_ema, crit_ema, anch_ema = 0.0, 0.0, 0.0
    neg_gpu = neg_embed.to(device=device, dtype=torch.bfloat16)

    for step in range(start_step + 1, args.dmd_steps + 1):
        # 1) Critic updates (TTUR on freshest student outputs from replay_buf — ZERO extra rollouts!)
        c_step = 0.0
        buf_list = list(replay_buf)
        for ci in range(args.critic_steps):
            # Prioritize newest generator outputs (last dmd_accum entries), mix older slightly for stability
            if ci < dmd_accum and len(buf_list) >= dmd_accum:
                xg_cpu, emb_cpu, bw, bh = buf_list[-(ci + 1)]
            else:
                xg_cpu, emb_cpu, bw, bh = random.choice(buf_list)
            c_step += train_critic_on_xgen(
                xg_cpu.to(device=device, dtype=torch.float32),
                emb_cpu.to(device=device, dtype=torch.bfloat16),
                bw,
                bh,
            )
        c_step /= max(1, args.critic_steps)

        # 2) Student generator update (eff_bs=4)
        set_adapter_grads(peft_model, "student")
        opt_gen.zero_grad(set_to_none=True)
        dmd_acc = 0.0
        anch_acc = 0.0

        for acc_i in range(dmd_accum):
            bsz = args.dmd_bs
            emb, bw, bh = sample_prompt_batch(bsz)
            eps = torch.randn((bsz, 16, 1, bh // 8, bw // 8), device=device, dtype=torch.float32)
            sched, k_idx = sample_dmd_schedule()

            peft_model.set_adapter("student")
            x_gen = roll_student_multistep_x0(peft_model, eps, emb, bw, bh, sched, k_idx, with_grad=True)
            replay_buf.append((x_gen.detach().cpu().to(torch.bfloat16), emb.detach().cpu(), bw, bh))

            # Evaluate real teacher (CFG=4.5) and fake critic (CFG=1.0) at random tau
            with torch.no_grad():
                tau = sample_flow_sigmas(bsz, device=device, shift=args.shift).clamp(0.05, 0.95)
                tv = tau.view(bsz, 1, 1, 1, 1)
                eta = torch.randn_like(x_gen)
                x_tau = (1.0 - tv) * x_gen.detach() + tv * eta
                pad_mask = torch.zeros(1, 1, bh, bw, device=device, dtype=torch.bfloat16)

                # Real score: base model (LoRA disabled) with CFG=teacher_cfg
                neg_b = neg_gpu.unsqueeze(0).expand(bsz, -1, -1)
                ctx_both = torch.cat([neg_b, emb], dim=0)
                x_in2 = torch.cat([x_tau, x_tau], dim=0).to(torch.bfloat16)
                t_in2 = torch.cat([tau, tau], dim=0).to(torch.bfloat16)
                with peft_model.disable_adapter(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_both = peft_model(
                        hidden_states=x_in2,
                        timestep=t_in2,
                        encoder_hidden_states=ctx_both,
                        padding_mask=pad_mask,
                        return_dict=False,
                    )[0].float()
                v_uncond, v_cond = v_both.chunk(2, dim=0)
                v_real = v_uncond + args.teacher_cfg * (v_cond - v_uncond)
                mu_real = x_tau - tv * v_real

                # Fake score: critic LoRA (CFG=1.0)
                peft_model.set_adapter("critic")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_fake = peft_model(
                        hidden_states=x_tau.to(torch.bfloat16),
                        timestep=tau.to(torch.bfloat16),
                        encoder_hidden_states=emb,
                        padding_mask=pad_mask,
                        return_dict=False,
                    )[0].float()
                mu_fake = x_tau - tv * v_fake

                # Adaptive DMD2 gradient (sign checked: descent moves x_gen -> mu_real)
                scale = torch.abs(x_gen.detach() - mu_real).mean(dim=(1, 2, 3, 4), keepdim=True) + 1e-5
                grad = (mu_fake - mu_real) / scale
                grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0).clamp(-5.0, 5.0)
                dmd_target = (x_gen.detach() - grad).detach()

            # Restore student adapter before backward / anchor forward
            set_adapter_grads(peft_model, "student")
            loss_dmd = 0.5 * F.mse_loss(x_gen, dmd_target)
            if step == start_step + 1 and acc_i == 0:
                (loss_dmd / float(dmd_accum)).backward()
                dmd_gnorm = sum(p.grad.detach().float().norm().item() for p in student_params if p.grad is not None)
                assert dmd_gnorm > 0.0, "FATAL: DMD2 loss produced zero gradients on student_params!"
                print(f"  [Sanity] Step-{step} pure DMD2 grad_norm={dmd_gnorm:.4f} (verified non-zero!)", flush=True)
                dmd_done = True
            else:
                dmd_done = False

            # Small on-policy Reflow anchor once per optimizer step (acc_i == 0) to preserve pure-2D palette
            loss_anch = torch.tensor(0.0, device=device)
            use_anchor = args.anchor_weight > 0.0 and acc_i == 0
            if use_anchor:
                a_eps, a_x0, a_emb, abw, abh = sample_reflow_batch(bsz)
                a_sigma = grid_ts[torch.randint(0, len(grid_ts), (bsz,), device=device)]
                a_sv = a_sigma.view(bsz, 1, 1, 1, 1)
                a_xt = (1.0 - a_sv) * a_x0 + a_sv * a_eps
                a_pad = torch.zeros(1, 1, abh, abw, device=device, dtype=torch.bfloat16)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    a_v = peft_model(
                        hidden_states=a_xt.to(torch.bfloat16).requires_grad_(True),
                        timestep=a_sigma.to(torch.bfloat16),
                        encoder_hidden_states=a_emb,
                        padding_mask=a_pad,
                        return_dict=False,
                    )[0].float()
                    loss_anch = F.mse_loss(a_v, a_eps - a_x0)
                anch_acc = float(loss_anch.item())

            if dmd_done:
                rem_loss = args.anchor_weight * loss_anch if use_anchor else torch.tensor(0.0, device=device)
            else:
                rem_loss = (loss_dmd / float(dmd_accum)) + (args.anchor_weight * loss_anch if use_anchor else 0.0)
            if rem_loss.requires_grad:
                rem_loss.backward()
            dmd_acc += float(loss_dmd.item()) / float(dmd_accum)

        torch.nn.utils.clip_grad_norm_(student_params, 1.0)
        opt_gen.step()
        sched_gen.step()

        # Update EMA shadow of student LoRA
        with torch.no_grad():
            for n, p in peft_model.named_parameters():
                if n in ema_state:
                    ema_state[n].mul_(args.ema_decay).add_(p.detach().float(), alpha=1.0 - args.ema_decay)

        dmd_ema = dmd_acc if step == start_step + 1 else (0.95 * dmd_ema + 0.05 * dmd_acc)
        crit_ema = c_step if step == start_step + 1 else (0.95 * crit_ema + 0.05 * c_step)
        anch_ema = anch_acc if step == start_step + 1 else (0.95 * anch_ema + 0.05 * anch_acc)

        if step % 25 == 0 or step == start_step + 1 or step == args.dmd_steps:
            done_steps = step - start_step
            elapsed = (time.perf_counter() - t_dmd) / 60.0
            eta = elapsed / done_steps * (args.dmd_steps - step)
            print(
                f"  [DMD2 {step:4d}/{args.dmd_steps}] dmd={dmd_acc:.4f} (ema={dmd_ema:.4f}) | "
                f"critic={c_step:.4f} (ema={crit_ema:.4f}) | anchor={anch_acc:.4f} | "
                f"lr={sched_gen.get_last_lr()[0]:.2e} | {elapsed:.1f}m (ETA {eta:.1f}m)",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.dmd_steps:
            lora_out = out_dir / f"Anima-Gem-2.9B-Turbo-dmd2-step{step:04d}.safetensors"
            export_peft_to_comfy_lora(
                peft_model, "student", args.rank, lora_out, ema_state=ema_state,
                meta={"stage": "dmd2_ema", "dmd_step": str(step), "target_steps": str(args.target_steps)},
            )
            torch.save(
                {
                    "step": step,
                    "lora_state": {n: p.detach().cpu().clone() for n, p in peft_model.named_parameters() if ".student." in n or ".critic." in n},
                    "ema_state": {n: t.detach().cpu().clone() for n, t in ema_state.items()},
                    "opt_gen": opt_gen.state_dict(),
                    "opt_crit": opt_crit.state_dict(),
                    "sched_gen": sched_gen.state_dict(),
                },
                resume_pt,
            )
            peft_model.set_adapter("student")
            peft_model.eval()
            render_validation_grid(
                peft_model, vae, prompt_cache, teacher_imgs,
                out_dir / f"grid_dmd2_step{step:04d}.jpg", f"DMD2-{step}", args.shift, device,
                ema_state=ema_state,
            )
            peft_model.train()

    final_lora = out_dir / f"Anima-Gem-2.9B-Turbo-dmd2-step{args.dmd_steps:04d}.safetensors"
    del peft_model, transformer, vae, opt_gen, opt_crit, ema_state
    torch.cuda.empty_cache()
    gc.collect()

    # Stage 3: Verify exported LoRA inside stock ComfyUI on BOTH BF16 and INT8!
    verify_in_comfyui(args.comfy_dir.resolve(), final_lora, out_dir)
    print("\n================ ALL DONE ================", flush=True)


if __name__ == "__main__":
    main()
