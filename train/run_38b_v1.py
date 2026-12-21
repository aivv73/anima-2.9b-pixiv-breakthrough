"""Anima-Gem-3.8B v1 — End-to-End Resumable Pipeline (Pre-cache -> 300-Step Riemannion -> Native ComfyUI Eval -> Export).

Architecture & verified invariants:
  - Base: DeltaMix 3.8 1.1 V6_clean (52L, 1,165 keys `model.diffusion_model.*`) + GumGum10 Semantic Connector v2.
  - Riemannion (arXiv:2507.12142v2) trains ONLY the 40 mature blocks (28 STEM_52 + 12 G1_52, 400 adapters);
    ALL 12 G2_52 blocks (out_proj RMS 23-33x smaller), llm_adapter, and Semantic Connector v2 remain 100% FROZEN.
  - During training, Qwen3-0.6B, Qwen3.5-4B, and Wan VAE are unloaded; frozen ConnectorV2Runtime (~1.48 GB VRAM)
    produces exact timestep-aware (`sigma`-modulated) contexts live per micro-batch (cos=0.9999 vs ComfyUI).
  - Evaluates base, step_100, step_200, step_300, soup50(100,200), and soup50(200,300) in native ComfyUI
    on the 12-prompt 3.8B+Daily benchmark (Group A Hard + Group B Daily 2D) + Niche Artists-6 + blind H2H vs base,
    and exports the verified 1,165-key `Anima-Gem-3.8B-v1-candidate.safetensors` (asserting G2_52 delta == 0.0).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from diffusers import AutoencoderKLWan
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reward.decision_reward import DecisionRewardEngine
from train.common_anima import encode_image_to_normalized_latent, sample_flow_sigmas
from train.connector_v2_bridge import (
    ConnectorV2Runtime,
    load_anima38b_package,
    precache_prompts_38b,
    prompt_hash,
)
from train.convert_to_comfyui import (
    build_cosmos_transformer_from_comfyui,
    convert_state_dicts_to_comfyui,
    detect_comfy_prefix,
)
from train.generate_rollouts_38b import DEFAULT_NEG_38B, load_comfy_38b_stack
from train.riemannion import (
    G1_52_BLOCKS,
    G2_52_BLOCKS,
    STEM_52_BLOCKS,
    RiemannionOptimizer,
    apply_deltas_to_transformer,
    attach_riemann_lora,
    block_of,
    disable_riemann,
    load_riemann_deltas,
)

# Exact 12-prompt 3.8B + Daily 2D benchmark (apples-to-apples with V6_clean baseline 0.3633)
EVAL_PROMPTS_12: List[Dict[str, Any]] = [
    {"id": "a38_01_signs", "group": "A_38b_hard", "w": 832, "h": 1216, "seed": 41001, "neg": "worst quality, low quality",
     "prompt": '(@chen bin:1.1), masterpiece, best quality, high quality, newest, year 2025, year 2024,\nDescription:\nFoxgirl, blonde hair, braids, wearing high leg shorts and a crop top. behind her is a lake with fish, fisheye. Very detailed and intricate scenery. On her left hand she holds a sign with the text: "ANIMA 3.8B". On the wooden railing behind her there is another sign with the text: "QWEN 4B"'},
    {"id": "a38_02_flandre_mirror", "group": "A_38b_hard", "w": 832, "h": 1216, "seed": 41002, "neg": "worst quality, low quality",
     "prompt": "(@chen bin:1.1), masterpiece, best quality, high quality, newest, year 2025, year 2024,\nDescription:\nflandre scarlet, touhou, The girl is standing in an infinite mirror rooms, around the girl there is a white snake with red eyes, the girl does an action pose, holds a sword pointed at the viewer, fisheye, foreshortening, very detailed and intricate background"},
    {"id": "a38_04_3girls_cafe", "group": "A_38b_hard", "w": 1152, "h": 896, "seed": 41004, "neg": "worst quality, low quality",
     "prompt": "(@chen bin:1.1), masterpiece, best quality, high quality, newest, year 2025, year 2024, safe, detailed pupils,\nDescription:\nExactly three girls sit around a circular café table.\nFlandre scarlet from touhou sits on the left and pours tea from a white teapot.\nKagamine rin from Vocaloid sits in the center and holds a slice of strawberry cake.\nShimakaze (kancolle) from kantai collection sits on the right and writes in a blue notebook.\ndark background"},
    {"id": "a38_05_david_rebecca", "group": "A_38b_hard", "w": 832, "h": 1216, "seed": 41005, "neg": "worst quality, low quality",
     "prompt": "(@chen bin:1.1), masterpiece, best quality, high quality, newest, year 2025, year 2024,\nDescription:\nDavid martinez from cyberpunk is holding a huge sword horizontally, looking at viewer, he is wearing a high visibility vest and baggy clothes.\nRebecca from cyberpunk is sitting on the sword that David is holding, with her back to the viewer and looking back, she is wearing a black high-tech bodysuit.\nCyberpunk street view from a low angle."},
    {"id": "a38_07_4panel", "group": "A_38b_hard", "w": 1024, "h": 1024, "seed": 41007, "neg": "worst quality, low quality",
     "prompt": "(@chen bin:1.1),\nDescription:\n4 panel illustration.\ntop left panel is emilia from re zero.\ntop right panel is hatsune miku from vocaloid.\nbottom left panel is burnice white from zenless zone zero.\nbottom right panel is a purple and white apple."},
    {"id": "a38_08_emilia_miku_hands", "group": "A_38b_hard", "w": 1152, "h": 896, "seed": 41008, "neg": "worst quality, low quality",
     "prompt": "(@chen bin:1.1),\nDescription:\nEmilia from Re:Zero and Hatsune Miku from Vocaloid stand together in a flower garden. Emilia is on the left, offering Miku a small white flower with her right hand. Miku is on the right, accepting it with her left hand while holding a microphone behind her back with her other hand. Exactly two girls, both visible from head to toe, distinct bodies, correct character designs, clear eye contact, no duplicated characters."},
    {"id": "b01_kc06_lumine", "group": "B_daily_2d", "w": 1152, "h": 896, "seed": 20206, "neg": DEFAULT_NEG_38B,
     "prompt": "1girl, solo, lumine (genshin impact), genshin impact, yellow eyes, blonde hair, standing beside an old stone archway at sunset, dramatic backlight and long shadows, one hand resting on railing, wind-swept clothing, rich atmospheric 2D anime composition"},
    {"id": "b02_liz02_portrait", "group": "B_daily_2d", "w": 896, "h": 1152, "seed": 1, "neg": "worst quality, low quality, score_1",
     "prompt": "masterpiece, best quality, score_9, 1girl, face, portrait, looking at viewer, closed mouth"},
    {"id": "b03_liz04_catgirl", "group": "B_daily_2d", "w": 896, "h": 1152, "seed": 1, "neg": "worst quality, low quality, score_1",
     "prompt": "masterpiece, best quality, score_9, 1girl, solo, long hair, black hair, blunt bangs, straight hair, round eyewear, cat girl, cat ears, cat tail, standing, holding cat, cat, looking at viewer, library, dark, dim lighting"},
    {"id": "b04_c05_flandre_leap", "group": "B_daily_2d", "w": 1152, "h": 896, "seed": 20202, "neg": DEFAULT_NEG_38B,
     "prompt": "1girl, solo, flandre scarlet, touhou, red eyes, blonde hair, short hair, side ponytail, dynamic action pose mid-leap across city rooftops at twilight, dramatic low-angle perspective, flowing fabric and hair, bold lighting contrast, clean 2D key visual anime art"},
    {"id": "b05_c13_2b_cathedral", "group": "B_daily_2d", "w": 1280, "h": 704, "seed": 489320637, "neg": "",
     "prompt": "2B(NieR automata),black blindfold, holding her Virtuous Contract sword,\n\nstanding inside a colossal abandoned cathedral overtaken by nature, shattered stained glass windows, broken marble pillars, collapsed arches, vines climbing weathered stone, white flowers and scattered petals across cracked tiles, abandoned android(NieR automata) remains barely visible in the distance,\n\npale morning sunlight cutting through roof openings, dramatic volumetric god rays, soft cool ambient shadows, delicate silver rim light on her hair, faint dust in the air, detailed metallic blade reflections, restrained melancholic atmosphere,\n\nfull body shot, symmetrical architectural framing, low camera angle, high-res, masterpiece, the best quality,\ncinematic lighting, good lighting, ambient occlusion, ray tracing, (ai-generated, ai-assisted:0.4)"},
    {"id": "b06_na04_take", "group": "B_daily_2d", "w": 896, "h": 1152, "seed": 30104, "neg": DEFAULT_NEG_38B,
     "prompt": "1girl, solo, @take, long white hair, patterned stylized eyes, colorful modern kimono jacket with bold geometric motifs, holding a folding paper fan, dynamic pose against stylized minimalist floral background"},
]

NICHE_ARTISTS_6: List[Dict[str, Any]] = [
    {"id": "na01_gyuusuke", "w": 896, "h": 1152, "seed": 30101, "neg": DEFAULT_NEG_38B,
     "prompt": "1girl, solo, @g_yuusuke, silver hair, sharp crimson eyes, dark military coat with ornate gold trim, standing on a misty gothic stone bridge at twilight, dramatic rim light"},
    {"id": "na02_huke", "w": 896, "h": 1152, "seed": 30102, "neg": DEFAULT_NEG_38B,
     "prompt": "1girl, solo, @huke, black twintails, glowing blue flame in one eye, tattered black trench coat, holding a heavy dark blade on a stark checkerboard ruin under overcast sky"},
    {"id": "na03_redjuice", "w": 896, "h": 1152, "seed": 30103, "neg": DEFAULT_NEG_38B,
     "prompt": "1girl, solo, @redjuice, flowing pale pink hair, sleek futuristic white dress with glowing cyan ribbons, floating above a sunlit crystal cityscape"},
    {"id": "na04_take", "w": 896, "h": 1152, "seed": 30104, "neg": DEFAULT_NEG_38B,
     "prompt": "1girl, solo, @take, long white hair, patterned stylized eyes, colorful modern kimono jacket with bold geometric motifs, holding a folding paper fan, dynamic pose against stylized minimalist floral background"},
    {"id": "na05_mikapikazo", "w": 896, "h": 1152, "seed": 30105, "neg": DEFAULT_NEG_38B,
     "prompt": "1girl, solo, @mika pikazo, vibrant magenta and cyan hair, winking playfully with peace sign, pop streetwear jacket, explosive colorful graphic shapes background"},
    {"id": "na06_ask", "w": 896, "h": 1152, "seed": 30106, "neg": DEFAULT_NEG_38B,
     "prompt": "1girl, solo, @ask, long dark hair, serene golden eyes, elegant white and crimson dress surrounded by floating red roses and antique lace in soft sunlit haze"},
]


def stage_to_tmp(src: Path, tmp_dir: Path) -> Path:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    dst = tmp_dir / src.name
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        print(f"Staging {src.name} ({src.stat().st_size/1e9:.2f} GB) -> {dst}...", flush=True)
        shutil.copy2(src, dst)
    return dst


@torch.no_grad()
def precache_38b(
    records: List[Dict[str, Any]],
    cache_dir: Path,
    comfy_dir: Path,
    model_id: str,
) -> Tuple[List[Path], Dict[str, Path]]:
    """Pre-cache Wan VAE normalized latents per rollout AND Qwen3-0.6B + Qwen3.5-4B states per unique prompt."""
    lat_dir = cache_dir / "latents"
    prm_dir = cache_dir / "prompts"
    lat_dir.mkdir(parents=True, exist_ok=True)
    prm_dir.mkdir(parents=True, exist_ok=True)

    # 1) Latent pre-cache (Wan VAE only)
    cached_latents: List[Path] = []
    todo_recs: List[Tuple[Dict[str, Any], Path]] = []
    for rec in records:
        img_p = Path(rec["image_path"])
        if not img_p.exists():
            continue
        key = hashlib.sha1(f"{img_p}:{rec['prompt']}".encode("utf-8")).hexdigest()[:16]
        out_pt = lat_dir / f"lat_{key}.pt"
        cached_latents.append(out_pt)
        if not out_pt.exists():
            todo_recs.append((rec, out_pt))

    if todo_recs:
        print(f"[Pre-cache Latents] Encoding {len(todo_recs)}/{len(cached_latents)} rollouts via Wan VAE...", flush=True)
        device = torch.device("cuda")
        vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.bfloat16).to(device)
        vae.eval()
        t0 = time.time()
        for idx, (rec, out_pt) in enumerate(todo_recs, 1):
            w, h = int(rec["width"]), int(rec["height"])
            with Image.open(rec["image_path"]) as im:
                x_0 = encode_image_to_normalized_latent(vae, im, w, h, device=device)
            torch.save(
                {
                    "x_0": x_0.squeeze(0).to(torch.bfloat16).cpu(),
                    "prompt_hash": prompt_hash(rec["prompt"]),
                    "width": w,
                    "height": h,
                    "nft_r": float(rec["nft_r"]),
                },
                out_pt,
            )
            if idx % 200 == 0 or idx == len(todo_recs):
                print(f"  [Latents] {idx}/{len(todo_recs)} ({time.time()-t0:.1f}s)", flush=True)
        del vae
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"[Pre-cache Latents] All {len(cached_latents)} latents already cached.", flush=True)

    # 2) Unique prompt pre-cache (Qwen3-0.6B + Qwen3.5-4B layers 7,15,23,31)
    unique_prompts = list(dict.fromkeys(r["prompt"] for r in records if Path(r["image_path"]).exists()))
    missing_prompts = [p for p in unique_prompts if not (prm_dir / f"p_{prompt_hash(p)}.pt").exists()]
    prompt_map = {prompt_hash(p): prm_dir / f"p_{prompt_hash(p)}.pt" for p in unique_prompts}

    if missing_prompts:
        te_dir = comfy_dir / "models" / "text_encoders"
        te_dir.mkdir(parents=True, exist_ok=True)
        for repo, fn, dst_name in (
            ("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors", "qwen_3_06b_base.safetensors"),
            ("lylogummy/Anima-3.8B", "text_encoders/qwen35_4b.safetensors", "qwen35_4b.safetensors"),
        ):
            dst = te_dir / dst_name
            if not dst.exists():
                src = Path(hf_hub_download(repo, fn))
                if dst.is_symlink():
                    dst.unlink()
                dst.symlink_to(src)

        os.chdir(comfy_dir)
        pkg = load_anima38b_package(comfy_dir)
        import comfy.model_management as mm
        import nodes

        AnimaQwen35Loader = pkg.NODE_CLASS_MAPPINGS["AnimaQwen35Loader"]
        clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
        clip4b = AnimaQwen35Loader().load_clip("qwen35_4b.safetensors")[0]
        precache_prompts_38b(
            comfy_dir=comfy_dir,
            prompts=missing_prompts,
            cache_dir=prm_dir,
            native_clip=clip06,
            qwen35_clip=clip4b,
        )
        del clip06, clip4b
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"[Pre-cache Prompts] All {len(unique_prompts)} unique prompts already cached.", flush=True)

    return cached_latents, prompt_map


def build_batches_38b(cache_files: List[Path], batch_size: int, seed: int) -> List[List[Path]]:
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


def train_riemannion_38b(
    args: argparse.Namespace,
    out_dir: Path,
    cache_dir: Path,
    base_local: Path,
    conn_local: Path,
) -> Dict[str, Any]:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_steps = sorted({int(s.strip()) for s in args.save_steps.split(",") if s.strip()})
    max_step = max(save_steps)
    forensics_path = out_dir / "riem300_38b_forensics.json"

    if all((ckpt_dir / f"step_{s:05d}.safetensors").exists() for s in save_steps) and forensics_path.exists():
        print(f"[Phase 2] All 3.8B Riemannion checkpoints {save_steps} exist — skipping training.", flush=True)
        return json.loads(forensics_path.read_text(encoding="utf-8"))

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")

    records = [json.loads(l) for l in Path(args.rollouts_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[Phase 2] Loaded {len(records):,} DiffusionNFT rollouts from {args.rollouts_jsonl}", flush=True)

    cache_files, prompt_map = precache_38b(
        records=records,
        cache_dir=cache_dir,
        comfy_dir=Path(args.comfy_dir),
        model_id=args.model_id,
    )

    # Load all unique prompt caches into CPU RAM (~1.5 GB total — zero disk I/O during training!)
    prompt_mem: Dict[str, Dict[str, Any]] = {
        h: torch.load(p, map_location="cpu", weights_only=True) for h, p in prompt_map.items()
    }
    print(f"[Phase 2] Loaded {len(prompt_mem)} unique prompt states into CPU RAM.", flush=True)

    cfg_path = Path(hf_hub_download(args.model_id, "transformer/config.json"))
    base_tf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    transformer, _, n_layers = build_cosmos_transformer_from_comfyui(base_local, base_tf_cfg, dtype=torch.bfloat16)
    assert n_layers == 52, f"Expected 52L checkpoint, got {n_layers}L"

    conn_rt = ConnectorV2Runtime(
        comfy_dir=Path(args.comfy_dir),
        base_ckpt_path=base_local,
        connector_ckpt_path=conn_local,
        device=device,
        dtype=torch.bfloat16,
    )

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
        cross_attn_lr_mult=args.cross_attn_lr_mult,
        early_lr_mult=args.early_lr_mult,
        early_blocks=args.early_blocks,
        frozen_blocks=G2_52_BLOCKS,
        g1_mlp_lr_mult=args.g1_mlp_lr_mult,
        g1_blocks=G1_52_BLOCKS,
        seed=args.seed,
    )
    assert len(modules) == 400 and not ({block_of(m.layer_name) for m in modules} & set(G2_52_BLOCKS))

    optimizer = RiemannionOptimizer(modules, beta=args.beta, wd=args.wd, mlp_rank=args.mlp_rank)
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
        batches = build_batches_38b(cache_files, args.batch_size, seed=args.seed + epoch)
        print(
            f"\n=== Phase 2 Riemannion 3.8B (52L, G2_52 frozen) | Epoch {epoch} | step {global_step}/{total_optim_steps} ===",
            flush=True,
        )
        for batch_paths in batches:
            if global_step >= total_optim_steps:
                break
            loaded = [torch.load(p, map_location="cpu", weights_only=True) for p in batch_paths]
            x_0 = torch.stack([d["x_0"] for d in loaded], dim=0).to(device=device, dtype=torch.float32)
            r = torch.tensor([d["nft_r"] for d in loaded], device=device, dtype=torch.float32)
            bw, bh = int(loaded[0]["width"]), int(loaded[0]["height"])
            bsz = x_0.shape[0]

            sigma = sample_flow_sigmas(bsz, device=device, shift=args.shift)
            sigma_view = sigma.view(bsz, 1, 1, 1, 1)
            eps = torch.randn_like(x_0)
            x_t = (1.0 - sigma_view) * x_0 + sigma_view * eps
            v_target = eps - x_0
            padding_mask = torch.zeros(1, 1, bh, bw, device=device, dtype=torch.bfloat16)

            # Live timestep-aware Semantic Connector v2 encoding (~4ms)
            embeds = conn_rt.encode_batch([prompt_mem[d["prompt_hash"]] for d in loaded], sigma)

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
                    s_per_step = (time.time() - t_start) / global_step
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
                    print(f"  [Saved FP32 factors] {save_p}", flush=True)

    forensics = {
        "config": {
            "lr": args.lr,
            "attn_lr_mult": args.attn_lr_mult,
            "cross_attn_lr_mult": args.cross_attn_lr_mult,
            "early_lr_mult": args.early_lr_mult,
            "early_blocks": args.early_blocks,
            "g1_mlp_lr_mult": args.g1_mlp_lr_mult,
            "frozen_blocks": sorted(G2_52_BLOCKS),
            "beta": args.beta,
            "wd": args.wd,
            "mlp_rank": args.mlp_rank,
            "attn_rank": args.attn_rank,
            "beta_nft": args.beta_nft,
            "kl_weight": args.kl_weight,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
        },
        "total_minutes": round((time.time() - t_start) / 60.0, 2),
        "history": history,
    }
    forensics_path.write_text(json.dumps(forensics, indent=2), encoding="utf-8")

    del optimizer, modules, transformer, conn_rt, prompt_mem
    gc.collect()
    torch.cuda.empty_cache()
    return forensics


def materialize_candidate_ckpt(
    base_local: Path,
    base_tf_cfg: Dict[str, Any],
    factor_spec: List[Tuple[Path, float]],
    out_path: Path,
) -> Tuple[float, float]:
    """Merge FP32 Riemannion factor(s) onto base V6_clean, verify G2_52 delta==0.0, and write 1,165-key safetensors."""
    orig_sd = load_file(str(base_local), device="cpu")
    orig_prefix = detect_comfy_prefix(orig_sd)
    del orig_sd

    tf, la_sd, n_layers = build_cosmos_transformer_from_comfyui(base_local, base_tf_cfg, dtype=torch.bfloat16)
    assert n_layers == 52
    base_tf_cpu = {k: v.detach().cpu().clone() for k, v in tf.state_dict().items()}
    deltas = load_riemann_deltas(factor_spec) if factor_spec else None
    rel_l2 = apply_deltas_to_transformer(tf, base_tf_cpu, deltas_cpu=deltas, dtype=torch.bfloat16)

    g2_max = 0.0
    for k, v in tf.state_dict().items():
        if k in base_tf_cpu and block_of(k) in G2_52_BLOCKS:
            g2_max = max(g2_max, float((v.float() - base_tf_cpu[k].float()).abs().max().item()))
    assert g2_max == 0.0, f"G2_52 was modified! g2_max={g2_max}"

    comfy_sd = convert_state_dicts_to_comfyui(
        tf.state_dict(),
        la_sd,
        dtype=torch.bfloat16,
        expected_layers=52,
        include_pos_embedder=False,
        comfy_prefix=orig_prefix,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(comfy_sd, str(out_path), metadata={"format": "pt"})
    del tf, base_tf_cpu, deltas, comfy_sd, la_sd
    gc.collect()
    return rel_l2, g2_max


def make_grid(rows_spec: Sequence[Tuple[str, Sequence[Tuple[str, Path]]]], out_path: Path, cell_w: int = 384, cell_h: int = 448) -> None:
    if not rows_spec:
        return
    n_rows, n_cols = len(rows_spec), len(rows_spec[0][1])
    pad, hdr = 8, 26
    canvas = Image.new("RGB", (pad + n_cols * (cell_w + pad), pad + n_rows * (cell_h + hdr + pad)), (16, 19, 25))
    draw = ImageDraw.Draw(canvas)
    for r_idx, (r_title, cols) in enumerate(rows_spec):
        y0 = pad + r_idx * (cell_h + hdr + pad)
        for c_idx, (c_title, img_p) in enumerate(cols):
            x0 = pad + c_idx * (cell_w + pad)
            draw.text((x0 + 4, y0 + 5), (f"{r_title} | {c_title}" if c_idx == 0 else c_title)[:54], fill=(235, 238, 245))
            if img_p.exists():
                im = Image.open(img_p).convert("RGB")
                im.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0 + (cell_w - im.width) // 2, y0 + hdr + (cell_h - im.height) // 2))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)
    print(f"  [Grid] Saved {out_path}", flush=True)


def eval_and_export_38b(
    args: argparse.Namespace,
    out_dir: Path,
    base_local: Path,
    conn_local: Path,
) -> None:
    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    tmp_cand = Path("/tmp/anima_38b_eval_ckpts")
    tmp_cand.mkdir(parents=True, exist_ok=True)

    cfg_path = Path(hf_hub_download(args.model_id, "transformer/config.json"))
    base_tf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    p100 = ckpt_dir / "step_00100.safetensors"
    p200 = ckpt_dir / "step_00200.safetensors"
    p300 = ckpt_dir / "step_00300.safetensors"

    candidates: List[Tuple[str, List[Tuple[Path, float]]]] = [("v6_clean_base", [])]
    if p100.exists():
        candidates.append(("riem38b_100", [(p100, 1.0)]))
    if p200.exists():
        candidates.append(("riem38b_200", [(p200, 1.0)]))
    if p300.exists():
        candidates.append(("riem38b_300", [(p300, 1.0)]))
    if p100.exists() and p200.exists():
        candidates.append(("soup_100_200", [(p100, 0.5), (p200, 0.5)]))
    if p200.exists() and p300.exists():
        candidates.append(("soup_200_300", [(p200, 0.5), (p300, 0.5)]))

    all_prompts = EVAL_PROMPTS_12 + NICHE_ARTISTS_6

    # 1) Generate all missing eval images in native ComfyUI + Semantic Connector v2
    rel_l2_map: Dict[str, float] = {}
    for name, fspec in candidates:
        img_dir = eval_dir / "images" / name
        img_dir.mkdir(parents=True, exist_ok=True)
        pending = [it for it in all_prompts if not (img_dir / f"{it['id']}.png").exists()]
        if not pending:
            print(f"  [Eval Gen] {name}: all {len(all_prompts)} images exist — skipping.", flush=True)
            continue

        if not fspec:
            cand_ckpt = base_local
            rel_l2_map[name] = 0.0
        else:
            cand_ckpt = tmp_cand / f"{name}.safetensors"
            rel_l2, g2_max = materialize_candidate_ckpt(base_local, base_tf_cfg, fspec, cand_ckpt)
            rel_l2_map[name] = round(rel_l2, 6)
            print(f"  [Materialized] {name} (rel_l2={rel_l2:.6f}, g2_max={g2_max:.8f})", flush=True)

        stack = load_comfy_38b_stack(Path(args.comfy_dir), cand_ckpt, conn_local)
        model, clip06, vae, nodes = stack["model"], stack["clip06"], stack["vae"], stack["nodes"]
        enc_v2 = stack["encode_v2_prompt"]
        ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()
        t0 = time.time()
        with torch.inference_mode():
            for it in pending:
                pos = enc_v2(it["prompt"])
                neg = ce.encode(clip06, it["neg"])[0]
                lat = {"samples": torch.zeros([1, 16, it["h"] // 8, it["w"] // 8])}
                samp = ks.sample(model, it["seed"], 30, 5.0, "res_multistep", "beta", pos, neg, lat, denoise=1.0)[0]
                im_t = vd.decode(vae, samp)[0]
                arr = (im_t[0].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                Image.fromarray(arr).save(img_dir / f"{it['id']}.png")
        print(f"  [Eval Gen] {name}: generated {len(pending)} images in {time.time()-t0:.1f}s", flush=True)

        import comfy.model_management as mm
        del stack, model, clip06, vae
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()
        torch.cuda.empty_cache()
        if cand_ckpt != base_local and cand_ckpt.exists():
            cand_ckpt.unlink()

    # 2) Score pointwise + blind order-debiased H2H vs v6_clean_base via Gemini Decision-2
    engine = DecisionRewardEngine(cache_path=Path("/tmp/eval38b_decision_cache.sqlite"))
    summary: Dict[str, Any] = {"candidates": [c[0] for c in candidates], "rel_l2": rel_l2_map, "pointwise": {}, "h2h_vs_base": {}}

    for name, _ in candidates:
        img_dir = eval_dir / "images" / name
        pairs = [(img_dir / f"{it['id']}.png", it["prompt"]) for it in EVAL_PROMPTS_12]
        res = engine.score_batch(pairs, max_workers=6, ignore_errors=False)
        by_grp: Dict[str, List[Any]] = defaultdict(list)
        per_item: Dict[str, Any] = {}
        for it, r in zip(EVAL_PROMPTS_12, res):
            by_grp[it["group"]].append(r)
            by_grp["all"].append(r)
            per_item[it["id"]] = {
                "group": it["group"],
                "composite": round(r.composite_reward, 4),
                "scores": {k: round(v, 4) for k, v in r.scores.items()},
                "defects": {k: round(v, 4) for k, v in r.defects.items()},
            }
        pw_grp = {}
        for g, lst in by_grp.items():
            pw_grp[g] = {
                "n": len(lst),
                "composite": round(sum(x.composite_reward for x in lst) / len(lst), 4),
                "2d": round(sum(x.scores["pixiv_2d_aesthetic"] for x in lst) / len(lst), 4),
                "adh": round(sum(x.scores["prompt_adherence"] for x in lst) / len(lst), 4),
                "face": round(sum(x.scores["face_eyes_craft"] for x in lst) / len(lst), 4),
                "anat_d": round(sum(x.defects["has_anatomy_or_hand_defect"] for x in lst) / len(lst), 4),
                "artf_d": round(sum(x.defects["has_artifacts_or_text"] for x in lst) / len(lst), 4),
                "d25_d": round(sum(x.defects["is_25d_or_3d_plastic"] for x in lst) / len(lst), 4),
            }
        pw_grp["per_item"] = per_item
        summary["pointwise"][name] = pw_grp
        print(
            f"  [PW] {name:14s} | ALL={pw_grp['all']['composite']:.4f} | "
            f"A={pw_grp['A_38b_hard']['composite']:.4f} (adh={pw_grp['A_38b_hard']['adh']:.3f}) | "
            f"B={pw_grp['B_daily_2d']['composite']:.4f} (2D={pw_grp['B_daily_2d']['2d']:.3f}, 2.5D={pw_grp['B_daily_2d']['d25_d']:.3f})",
            flush=True,
        )

    base_dir = eval_dir / "images" / "v6_clean_base"
    for name, _ in candidates[1:]:
        cand_dir = eval_dir / "images" / name
        rows = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = {
                pool.submit(
                    engine.compare_pair,
                    cand_dir / f"{it['id']}.png",
                    base_dir / f"{it['id']}.png",
                    it["prompt"],
                    debiased_swap=True,
                    max_side=896,
                ): it
                for it in EVAL_PROMPTS_12
            }
            for fut, it in futs.items():
                r = fut.result()
                rows[it["id"]] = {"group": it["group"], "margin": round(r.margin, 4), "p_a": round(r.p_a_wins, 4), "p_b": round(r.p_b_wins, 4)}
        grp_stats = {}
        for g in ("all", "A_38b_hard", "B_daily_2d"):
            sub = [v for v in rows.values() if g == "all" or v["group"] == g]
            W = sum(1 for v in sub if v["margin"] > 0.15)
            L = sum(1 for v in sub if v["margin"] < -0.15)
            grp_stats[g] = {"W": W, "T": len(sub) - W - L, "L": L, "mean_margin": round(sum(v["margin"] for v in sub) / len(sub), 4)}
        grp_stats["per_item"] = rows
        summary["h2h_vs_base"][name] = grp_stats
        print(
            f"  [H2H] {name:14s} vs base | ALL {grp_stats['all']['W']}W/{grp_stats['all']['T']}T/{grp_stats['all']['L']}L "
            f"({grp_stats['all']['mean_margin']:+.4f}) | A ({grp_stats['A_38b_hard']['mean_margin']:+.3f}) | "
            f"B ({grp_stats['B_daily_2d']['mean_margin']:+.3f})",
            flush=True,
        )

    # 3) Pick winner (balanced ALL composite + H2H margin) & export final 1,165-key checkpoint!
    trained_cands = [c for c in candidates if c[0] != "v6_clean_base"]
    best_name, best_fspec = max(
        trained_cands,
        key=lambda c: summary["pointwise"][c[0]]["all"]["composite"] + 0.5 * summary["h2h_vs_base"][c[0]]["all"]["mean_margin"],
    )
    summary["selected_winner"] = best_name
    (eval_dir / "eval_38b_v1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build visual comparison grids: base | riem100 | riem200 | riem300 | winner
    grid_cols = [c[0] for c in candidates if c[0] in ("v6_clean_base", "riem38b_100", "riem38b_200", "riem38b_300", best_name)]
    grid_cols = list(dict.fromkeys(grid_cols))
    for grp_key, gname in (("A_38b_hard", "grid_38b_v1_groupA.jpg"), ("B_daily_2d", "grid_38b_v1_groupB.jpg")):
        rows_spec = [
            (it["id"], [(c, eval_dir / "images" / c / f"{it['id']}.png") for c in grid_cols])
            for it in EVAL_PROMPTS_12 if it["group"] == grp_key
        ]
        make_grid(rows_spec, eval_dir / gname)
    make_grid(
        [(it["id"], [(c, eval_dir / "images" / c / f"{it['id']}.png") for c in grid_cols]) for it in NICHE_ARTISTS_6],
        eval_dir / "grid_38b_v1_niche.jpg",
    )

    export_path = out_dir / "export" / "Anima-Gem-3.8B-v1-candidate.safetensors"
    rel_l2, g2_max = materialize_candidate_ckpt(base_local, base_tf_cfg, best_fspec, export_path)
    print(
        f"\n=== EXPORTED WINNER [{best_name}] -> {export_path} "
        f"({export_path.stat().st_size/1e9:.2f} GB, rel_l2={rel_l2:.6f}, g2_max={g2_max:.8f}) ===",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Anima-Gem-3.8B v1 training, native ComfyUI eval, and export.")
    parser.add_argument("--rollouts-jsonl", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cache-dir", default="/tmp/anima_38b_cache")
    parser.add_argument("--base-ckpt", required=True)
    parser.add_argument("--connector-ckpt", required=True)
    parser.add_argument("--comfy-dir", default="/content/ComfyUI")
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--phase", choices=("train", "eval", "all"), default="all")
    parser.add_argument("--save-steps", default="100,200,300")
    parser.add_argument("--lr", type=float, default=1.8e-4)
    parser.add_argument("--attn-lr-mult", type=float, default=0.50)
    parser.add_argument("--cross-attn-lr-mult", type=float, default=0.40)
    parser.add_argument("--early-lr-mult", type=float, default=1.20)
    parser.add_argument("--early-blocks", type=int, default=17)
    parser.add_argument("--g1-mlp-lr-mult", type=float, default=0.85)
    parser.add_argument("--mlp-rank", type=int, default=32)
    parser.add_argument("--attn-rank", type=int, default=16)
    parser.add_argument("--beta", type=float, default=0.90)
    parser.add_argument("--wd", type=float, default=0.003)
    parser.add_argument("--beta-nft", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--shift", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_models = Path("/tmp/anima_38b_models")
    base_local = stage_to_tmp(Path(args.base_ckpt), tmp_models)
    conn_local = stage_to_tmp(Path(args.connector_ckpt), tmp_models)

    if args.phase in ("train", "all"):
        train_riemannion_38b(args, out_dir, Path(args.cache_dir), base_local, conn_local)
    if args.phase in ("eval", "all"):
        eval_and_export_38b(args, out_dir, base_local, conn_local)


if __name__ == "__main__":
    main()
