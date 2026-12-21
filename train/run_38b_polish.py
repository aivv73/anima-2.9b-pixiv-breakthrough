"""Surgical Bare-Negative RL Polish on top of Anima-Gem-3.8B-v1 (`ta_gem65_v645` single-file bundle).

Fixes every root cause diagnosed from the first 3.8B RL run:
  1) Starts directly from winning `Anima-Gem-3.8B-v1-ta_gem65_v645.safetensors` (ALL=0.4177, sweeps V6_clean,
     gem38b_a050, and Gem-2.9B v3) rather than raw V6_clean.
  2) Uses BARE / MINIMAL negatives (`""` or `"worst quality, low quality, blurry, jpeg artifacts, watermark"`)
     with ZERO `"2.5d, semi-realistic, plastic skin"` suppression in rollouts, so unguided 2.5D drift on
     portraits & dim scenes actually surfaces in coarse rollouts and receives strong contrastive push against
     pure-2D C2F winners via `normalize_group_nft_rewards` (p25d > 0.35 cap).
  3) Compact 120-prompt surgical pool (`data/v38b_polish_prompts_120.json`):
       48 portrait/dim bare-neg + 36 text/4-panel/spatial + 36 @artist/anchor.
  4) Gentle early-stopped Riemannion (`step_40, step_80, step_120`, lr=1.2e-4, kl=0.06, G2_52 100% FROZEN)
     evaluated in-place in native ComfyUI with blind order-debiased H2H directly vs `ta_gem65_v645`,
     exporting the best RL candidate as a drop-in single-file 8.81 GB `anima.3-8B-v2` bundle (1,358 keys).

Designed for G4 / Blackwell RTX PRO 6000 (~70-80 min end-to-end, 100% resumable per prompt/phase).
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
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reward.decision_reward import DecisionRewardEngine
from train.connector_v2_bridge import ConnectorV2Runtime, load_anima38b_package, prompt_hash
from train.convert_to_comfyui import build_cosmos_transformer_from_comfyui, map_transformer_key
from train.generate_nft_rollouts import (
    V2_PENALTY_WEIGHTS,
    V2_POSITIVE_WEIGHTS,
    normalize_group_nft_rewards,
)
from train.generate_rollouts_38b import expand_coarse_to_fine_38b
from train.riemannion import (
    G1_52_BLOCKS,
    G2_52_BLOCKS,
    RiemannionOptimizer,
    attach_riemann_lora,
    block_of,
    disable_riemann,
    load_riemann_deltas,
)
from train.run_38b_v1 import (
    EVAL_PROMPTS_12,
    NICHE_ARTISTS_6,
    build_batches_38b,
    make_grid,
    precache_38b,
    stage_to_tmp,
)
from train.common_anima import sample_flow_sigmas

EMPTY_NEG = ""
MINIMAL_NEG = "worst quality, low quality, blurry, jpeg artifacts, watermark"


def load_bundled_comfy_stack(comfy_dir: Path, bundle_local: Path):
    """Load single-file 1,358-key `anima.3-8B-v2` bundle + Qwen3-0.6B + Qwen3.5-4B + Wan VAE."""
    dm_dir = comfy_dir / "models" / "diffusion_models"
    te_dir = comfy_dir / "models" / "text_encoders"
    vae_dir = comfy_dir / "models" / "vae"
    for d in (dm_dir, te_dir, vae_dir):
        d.mkdir(parents=True, exist_ok=True)

    def _link(src: Path, dst: Path) -> None:
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src)

    te06 = Path(hf_hub_download("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors"))
    te4b = Path(hf_hub_download("lylogummy/Anima-3.8B", "text_encoders/qwen35_4b.safetensors"))
    vae_p = Path(hf_hub_download("circlestone-labs/Anima", "split_files/vae/qwen_image_vae.safetensors"))
    _link(bundle_local, dm_dir / bundle_local.name)
    _link(te06, te_dir / "qwen_3_06b_base.safetensors")
    _link(te4b, te_dir / "qwen35_4b.safetensors")
    _link(vae_p, vae_dir / "qwen_image_vae.safetensors")

    os.chdir(comfy_dir)
    pkg = load_anima38b_package(comfy_dir)
    import comfy.model_management as mm
    import nodes

    v2_mod = sys.modules[f"{pkg.__name__}.v2"]
    prompt_mod = sys.modules[f"{pkg.__name__}.prompt"]
    runtime_mod = sys.modules[f"{pkg.__name__}.semantic_v2_runtime"]
    AnimaQwen35Loader = pkg.NODE_CLASS_MAPPINGS["AnimaQwen35Loader"]

    model = v2_mod.load_bundled_v2_model(str(dm_dir / bundle_local.name), disable_dynamic=True)
    clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
    clip4b = AnimaQwen35Loader().load_clip("qwen35_4b.safetensors")[0]
    vae = nodes.VAELoader().load_vae("qwen_image_vae.safetensors")[0]

    dm = model.model.diffusion_model
    na = dm.llm_adapter
    conn = dm.anima_v2_connector

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    keep_clips = vram_gb >= 36.0
    print(
        f"[ComfyUI Bundled V2] {bundle_local.name} | GPU={torch.cuda.get_device_name(0)} "
        f"({vram_gb:.1f} GB) | keep_clips={keep_clips}",
        flush=True,
    )

    def encode_v2_fast(text: str):
        UnifiedPrompt = prompt_mod.AnimaQwen35UnifiedPrompt
        native = UnifiedPrompt._encode_native(clip06, text)
        native_source, native_meta = native[0]
        sem_states, sem_mask = UnifiedPrompt._encode_semantic_layers(clip4b, text)
        if not keep_clips:
            mm.unload_model_and_clones(clip06.patcher, unload_additional_models=False, all_devices=True)
            mm.unload_model_and_clones(clip4b.patcher, unload_additional_models=False, all_devices=True)
        expanded, _ = runtime_mod.emit_conditioning(
            expanded_adapter=conn,
            native_adapter=na,
            native=native,
            native_source=native_source,
            native_metadata=native_meta,
            semantic_states=sem_states,
            semantic_mask=sem_mask,
            adapter_strength=1.0,
            architecture=prompt_mod.V2_ARCHITECTURE,
            checkpoint_path=bundle_local.name,
        )
        return expanded

    return {
        "model": model,
        "dm": dm,
        "conn": conn,
        "clip06": clip06,
        "clip4b": clip4b,
        "vae": vae,
        "nodes": nodes,
        "mm": mm,
        "encode_v2_fast": encode_v2_fast,
    }


def phase1_bare_neg_rollouts(args: argparse.Namespace, out_dir: Path, bundle_local: Path) -> Path:
    """Phase 1: Generate K=6 bare-negative on-policy C2F rollouts directly from `ta_gem65_v645`."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    assert api_key, "GEMINI_API_KEY env var missing!"

    img_root = out_dir / "rollouts"
    img_root.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "nft_rollouts.jsonl"
    skipped_path = out_dir / "nft_rollouts_skipped.txt"

    prompts: List[Dict[str, Any]] = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    if args.limit > 0:
        prompts = prompts[: args.limit]

    done_ids = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["prompt_id"])
    skipped_ids = set()
    if skipped_path.exists():
        skipped_ids = {l.strip() for l in skipped_path.read_text(encoding="utf-8").splitlines() if l.strip()}

    pending = [it for it in prompts if it["id"] not in done_ids and it["id"] not in skipped_ids]
    print(
        f"\n=== [Phase 1: Bare-Neg Rollouts] target={len(prompts)} | done={len(done_ids)} | "
        f"skipped={len(skipped_ids)} | pending={len(pending)} ===",
        flush=True,
    )
    if not pending:
        return jsonl_path

    stack = load_bundled_comfy_stack(Path(args.comfy_dir), bundle_local)
    model, clip06, vae, nodes, mm = stack["model"], stack["clip06"], stack["vae"], stack["nodes"], stack["mm"]
    encode_v2_fast = stack["encode_v2_fast"]
    ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()

    with torch.inference_mode():
        neg_empty_cond = ce.encode(clip06, EMPTY_NEG)[0]
        neg_minimal_cond = ce.encode(clip06, MINIMAL_NEG)[0]

    reward_engine = DecisionRewardEngine(
        cache_path=Path("/tmp/polish38b_decision_cache.sqlite"),
        positive_weights=V2_POSITIVE_WEIGHTS,
        penalty_weights=V2_PENALTY_WEIGHTS,
    )

    cfg_schedule = [4.5, 5.0, 4.8, 5.2, 4.6, 5.0]
    n_coarse = args.k_rollouts // 2
    n_fine = args.k_rollouts - n_coarse
    total_written = 0
    total_p25d_hits = 0
    processed_since_sync = 0
    consecutive_api_failures = 0

    def _record_skipped(pid: str, reason: str) -> None:
        if pid in skipped_ids:
            return
        skipped_ids.add(pid)
        with skipped_path.open("a", encoding="utf-8") as fs:
            fs.write(f"{pid}\n")
        print(f"  [Skip] {pid}: {reason}", flush=True)

    score_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_score = None
    f_out = jsonl_path.open("a", encoding="utf-8")

    def _consume_score(item_info) -> None:
        nonlocal total_written, total_p25d_hits, processed_since_sync, consecutive_api_failures, f_out
        it, r_paths, dt_gen, fut = item_info
        pid = it["id"]
        coarse_prompt = it["prompt"]
        w, h = int(it.get("width", 896)), int(it.get("height", 1152))
        scores = fut.result()

        valid_indices = [k for k, s in enumerate(scores) if s is not None]
        if len(valid_indices) < 2:
            consecutive_api_failures += 1
            print(f"  [API Warn] {pid}: {len(valid_indices)} valid ({consecutive_api_failures}/3)", flush=True)
            if consecutive_api_failures >= 3:
                raise RuntimeError("Aborting after 3 consecutive Gemini API failures.")
            return
        consecutive_api_failures = 0

        coarse_scores = sorted(scores[k].composite_reward for k in valid_indices if k < n_coarse)
        coarse_median = coarse_scores[len(coarse_scores) // 2] if coarse_scores else 0.0

        kept_indices: List[int] = []
        c2f_hit = 0
        for k in valid_indices:
            s = scores[k]
            if k < n_coarse:
                kept_indices.append(k)
            else:
                adh = s.scores.get("prompt_adherence", 0.0)
                p25d = s.defects.get("is_25d_or_3d_plastic", 0.0)
                if s.composite_reward >= coarse_median and p25d <= 0.25 and adh >= args.c2f_min_adherence:
                    kept_indices.append(k)
                    c2f_hit += 1

        if len(kept_indices) < 2:
            _record_skipped(pid, f"only {len(kept_indices)} kept")
            return

        raw_rewards = [scores[k].composite_reward for k in kept_indices]
        p25ds = [scores[k].defects.get("is_25d_or_3d_plastic", 0.0) for k in kept_indices]
        mean_r = sum(raw_rewards) / len(raw_rewards)
        std_r = math.sqrt(sum((x - mean_r) ** 2 for x in raw_rewards) / len(raw_rewards))
        has_25d_contrast = (max(p25ds) > 0.35) and (min(p25ds) <= 0.25)
        if std_r < args.min_group_std and not has_25d_contrast:
            _record_skipped(pid, f"low variance std={std_r:.4f}")
            return

        nft_rs = normalize_group_nft_rewards(raw_rewards, p25ds, temp=1.5)
        total_p25d_hits += sum(1 for p in p25ds if p > 0.35)
        for k, raw_r, p25d, nr in zip(kept_indices, raw_rewards, p25ds, nft_rs):
            s = scores[k]
            rec = {
                "prompt_id": pid,
                "prompt": coarse_prompt,
                "knowledge_mode": it.get("knowledge_mode", "oc"),
                "neg_mode": it.get("neg_mode", "minimal"),
                "k": k,
                "is_c2f_fine": k >= n_coarse,
                "image_path": str(r_paths[k]),
                "width": w,
                "height": h,
                "raw_reward": round(raw_r, 4),
                "nft_r": round(nr, 4),
                "is_25d": round(p25d, 4),
                "scores": {sk: round(sv, 4) for sk, sv in s.scores.items()},
                "defects": {dk: round(dv, 4) for dk, dv in s.defects.items()},
            }
            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total_written += 1

        f_out.flush()
        done_ids.add(pid)
        processed_since_sync += 1
        print(
            f"  [{len(done_ids):3d}/{len(prompts)}] {pid:14s} ({it.get('knowledge_mode',''):18s}|neg={it.get('neg_mode','min')[:3]}) "
            f"| kept={len(kept_indices)}/{args.k_rollouts} (c2f+{c2f_hit}) "
            f"| raw={min(raw_rewards):.3f}..{max(raw_rewards):.3f} | 2.5D={min(p25ds):.2f}..{max(p25ds):.2f} "
            f"| 2.5D_hits={total_p25d_hits} | gen={dt_gen:.1f}s",
            flush=True,
        )
        if processed_since_sync >= 15:
            os.fsync(f_out.fileno())
            f_out.close()
            f_out = jsonl_path.open("a", encoding="utf-8")
            processed_since_sync = 0

    t0_all = time.time()
    try:
        for item in pending:
            pid = item["id"]
            coarse_prompt = item["prompt"]
            w, h = int(item.get("width", 896)), int(item.get("height", 1152))
            p_dir = img_root / pid
            p_dir.mkdir(parents=True, exist_ok=True)
            neg_cond = neg_empty_cond if item.get("neg_mode") == "empty" else neg_minimal_cond

            t0 = time.time()
            r_paths: List[Path] = [p_dir / f"r{k}.jpg" for k in range(args.k_rollouts)]
            need_gen = any(not p.exists() for p in r_paths)

            if need_gen:
                fine_prompts = expand_coarse_to_fine_38b(coarse_prompt, n_fine, api_key=api_key, model=args.c2f_model)
                base_seed = int(hashlib.sha1(pid.encode("utf-8")).hexdigest()[:8], 16) % (2 ** 31)

                with torch.inference_mode():
                    # Coarse batch (BS=n_coarse in 1 KSampler call!)
                    if any(not r_paths[k].exists() for k in range(n_coarse)):
                        pos_c = encode_v2_fast(coarse_prompt)
                        lat_c = {"samples": torch.zeros([n_coarse, 16, h // 8, w // 8])}
                        samp_c = ks.sample(
                            model, base_seed, args.rollout_steps, cfg_schedule[0], "res_multistep", "beta", pos_c, neg_cond, lat_c, denoise=1.0
                        )[0]
                        imgs_c = vd.decode(vae, samp_c)[0]
                        for k in range(n_coarse):
                            if not r_paths[k].exists():
                                arr = (imgs_c[k].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                                Image.fromarray(arr).save(r_paths[k], quality=95)

                    # Fine C2F rollouts (each with distinct pure-2D expansion + minimal neg)
                    for fk in range(n_fine):
                        k = n_coarse + fk
                        if r_paths[k].exists():
                            continue
                        pos_f = encode_v2_fast(fine_prompts[fk])
                        lat_f = {"samples": torch.zeros([1, 16, h // 8, w // 8])}
                        samp_f = ks.sample(
                            model, base_seed + 1000 + fk, args.rollout_steps, cfg_schedule[k % len(cfg_schedule)], "res_multistep", "beta", pos_f, neg_minimal_cond, lat_f, denoise=1.0
                        )[0]
                        img_f = vd.decode(vae, samp_f)[0]
                        arr = (img_f[0].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                        Image.fromarray(arr).save(r_paths[k], quality=95)

            dt_gen = time.time() - t0
            if pending_score is not None:
                _consume_score(pending_score)
                pending_score = None

            score_pairs = [(p, coarse_prompt) for p in r_paths]
            fut = score_pool.submit(
                reward_engine.score_batch,
                score_pairs,
                max_workers=6,
                max_side=1024,
                ignore_errors=True,
            )
            pending_score = (item, r_paths, dt_gen, fut)

        if pending_score is not None:
            _consume_score(pending_score)
    finally:
        score_pool.shutdown(wait=True)
        os.fsync(f_out.fileno())
        f_out.close()

    del stack, model, clip06, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"[Phase 1 Done] {(time.time()-t0_all)/60.0:.1f}m | written={total_written} | "
        f"total_done={len(done_ids)}/{len(prompts)} | 2.5D_hits={total_p25d_hits}",
        flush=True,
    )
    return jsonl_path


def phase2_train_riemannion_polish(
    args: argparse.Namespace,
    out_dir: Path,
    cache_dir: Path,
    bundle_local: Path,
    jsonl_path: Path,
) -> Dict[str, Any]:
    """Phase 2: Conservative 120-step Riemannion polish on 40 non-G2 blocks (G2_52 100% FROZEN)."""
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_steps = sorted({int(s.strip()) for s in args.save_steps.split(",") if s.strip()})
    max_step = max(save_steps)
    forensics_path = out_dir / "polish_riem_forensics.json"

    if all((ckpt_dir / f"step_{s:05d}.safetensors").exists() for s in save_steps) and forensics_path.exists():
        print(f"[Phase 2] All checkpoints {save_steps} exist — skipping training.", flush=True)
        return json.loads(forensics_path.read_text(encoding="utf-8"))

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")

    records = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    p25d_gt35 = sum(1 for r in records if r.get("is_25d", 0.0) > 0.35)
    print(
        f"\n=== [Phase 2: Riemannion Polish] {len(records)} rollouts (2.5D>0.35 hits: {p25d_gt35}) | steps={save_steps} ===",
        flush=True,
    )

    cache_files, prompt_map = precache_38b(
        records=records,
        cache_dir=cache_dir,
        comfy_dir=Path(args.comfy_dir),
        model_id=args.model_id,
    )
    prompt_mem = {h: torch.load(p, map_location="cpu", weights_only=True) for h, p in prompt_map.items()}

    cfg_path = Path(hf_hub_download(args.model_id, "transformer/config.json"))
    base_tf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    transformer, _, n_layers = build_cosmos_transformer_from_comfyui(bundle_local, base_tf_cfg, dtype=torch.bfloat16)
    assert n_layers == 52, f"Expected 52L bundle, got {n_layers}L"

    # Load frozen LLMAdapter + Semantic Connector v2 directly from the single-file bundle!
    conn_rt = ConnectorV2Runtime(
        comfy_dir=Path(args.comfy_dir),
        base_ckpt_path=bundle_local,
        connector_ckpt_path=bundle_local,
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
    warmup_steps = max(8, int(0.10 * total_optim_steps))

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

            v_pos = (1.0 - args.beta_nft) * v_old + args.beta_nft * v_theta
            v_neg = (1.0 + args.beta_nft) * v_old - args.beta_nft * v_theta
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
                        "kl": round(acc_kl / max(denom, 1), 5),
                        "lr_scale": round(lrs, 4),
                        "gate_mean": round(step_info["gate_mean"], 4),
                        "skipped_nan": int(step_info["skipped_nan"]),
                        "s_per_step": round(s_per_step, 2),
                    }
                    if global_step % 20 == 0 or global_step in save_steps:
                        row.update(optimizer.current_stats())
                    history.append(row)
                    print(
                        f"  step {global_step:3d}/{total_optim_steps} | loss={row['loss']:.4f} | kl={row['kl']:.5f} "
                        f"| gate={row['gate_mean']:.3f} | nan={row['skipped_nan']} | {s_per_step:.2f}s/step"
                        + (f" | rel_l2={row['rel_l2']:.6f} erank_mlp={row['erank_mlp']}" if "rel_l2" in row else ""),
                        flush=True,
                    )
                    acc_loss = acc_pos = acc_neg = acc_kl = 0.0

                if global_step in save_steps:
                    save_p = ckpt_dir / f"step_{global_step:05d}.safetensors"
                    optimizer.save_factors(save_p)
                    print(f"  [Saved FP32 factors] {save_p}", flush=True)

    forensics = {
        "n_rollouts": len(records),
        "p25d_gt35_hits": p25d_gt35,
        "lr": args.lr,
        "kl_weight": args.kl_weight,
        "g1_mlp_lr_mult": args.g1_mlp_lr_mult,
        "save_steps": save_steps,
        "total_minutes": round((time.time() - t_start) / 60.0, 2),
        "history": history,
    }
    forensics_path.write_text(json.dumps(forensics, indent=2), encoding="utf-8")

    del optimizer, modules, transformer, conn_rt, prompt_mem
    gc.collect()
    torch.cuda.empty_cache()
    return forensics


def phase3_eval_and_export_bundle(
    args: argparse.Namespace,
    out_dir: Path,
    bundle_local: Path,
) -> None:
    """Phase 3: Fast in-place ComfyUI eval of 5 RL candidates vs champion `ta_gem65_v645` + single-file 8.81 GB export."""
    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"

    drive_root = Path("/content/drive/MyDrive/anima_waifu_breakthrough")
    champ_dir = drive_root / "v38b_gem_x_deltamix_micro" / "images" / "ta_gem65_v645"
    champ_sum_p = drive_root / "v38b_gem_x_deltamix_micro" / "ab_task_add_micro_summary.json"
    v6c_dir = drive_root / "v3_run" / "bench_q35_4way" / "images" / "v6_clean_base"
    v3_29_dir = drive_root / "v3_run" / "bench_q35_4way" / "images" / "gem_v3_29b"

    save_steps = sorted({int(s.strip()) for s in args.save_steps.split(",") if s.strip()})
    p40 = ckpt_dir / f"step_{save_steps[0]:05d}.safetensors"
    p80 = ckpt_dir / f"step_{save_steps[1]:05d}.safetensors" if len(save_steps) > 1 else None
    p120 = ckpt_dir / f"step_{save_steps[2]:05d}.safetensors" if len(save_steps) > 2 else None

    candidates: List[Tuple[str, List[Tuple[Path, float]]]] = []
    if p40.exists():
        candidates.append((f"rl_{save_steps[0]}", [(p40, 1.0)]))
    if p80 and p80.exists():
        candidates.append((f"rl_{save_steps[1]}", [(p80, 1.0)]))
    if p120 and p120.exists():
        candidates.append((f"rl_{save_steps[2]}", [(p120, 1.0)]))
    if p40.exists() and p80 and p80.exists():
        candidates.append((f"soup_{save_steps[0]}_{save_steps[1]}", [(p40, 0.5), (p80, 0.5)]))
    if p80 and p80.exists() and p120 and p120.exists():
        candidates.append((f"soup_{save_steps[1]}_{save_steps[2]}", [(p80, 0.5), (p120, 0.5)]))

    all_prompts = EVAL_PROMPTS_12 + NICHE_ARTISTS_6

    # Load base bundle ONCE and apply FP32 deltas in-place (~0.3s per arm!)
    stack = load_bundled_comfy_stack(Path(args.comfy_dir), bundle_local)
    model, dm, conn, clip06, vae, nodes, mm = (
        stack["model"],
        stack["dm"],
        stack["conn"],
        stack["clip06"],
        stack["vae"],
        stack["nodes"],
        stack["mm"],
    )
    encode_v2_fast = stack["encode_v2_fast"]
    ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()

    dm_params = dict(dm.named_parameters())
    conn_params = dict(conn.named_parameters())
    orig_cpu = {k: p.detach().cpu().clone() for k, p in dm_params.items()}
    g2_ref = {k: orig_cpu[k] for k in dm_params if any(k.startswith(f"blocks.{b}.") for b in G2_52_BLOCKS)}
    llm_ref = {k: orig_cpu[k] for k in dm_params if k.startswith("llm_adapter.")}
    conn_ref = {k: p.detach().cpu().clone() for k, p in conn_params.items()}

    @torch.no_grad()
    def apply_fspec_inplace(fspec: List[Tuple[Path, float]]) -> float:
        mm.unload_all_models()
        deltas_diff = load_riemann_deltas(fspec)
        deltas_bare: Dict[str, torch.Tensor] = {}
        for dk, dW in deltas_diff.items():
            ck = map_transformer_key(dk)
            assert ck.startswith("net.")
            bare_k = ck[len("net.") :]
            blk = int(bare_k.split(".")[1])
            assert blk not in G2_52_BLOCKS, f"Delta touched frozen G2_52 block {blk}!"
            deltas_bare[bare_k] = dW

        num_sq = den_sq = 0.0
        for bare_k, base_t in orig_cpu.items():
            p = dm_params[bare_k]
            if bare_k in deltas_bare:
                dW = deltas_bare[bare_k]
                num_sq += float((dW * dW).sum().item())
                den_sq += float((base_t.float() ** 2).sum().item())
                p.data.copy_((base_t.float() + dW).to(device=p.device, dtype=p.dtype))
            elif bare_k.startswith("blocks."):
                p.data.copy_(base_t.to(device=p.device, dtype=p.dtype))

        for k, ref_t in g2_ref.items():
            assert torch.equal(dm_params[k].detach().cpu(), ref_t), f"G2_52 key {k} mutated!"
        for k, ref_t in llm_ref.items():
            assert torch.equal(dm_params[k].detach().cpu(), ref_t), f"llm_adapter key {k} mutated!"
        for k, ref_t in conn_ref.items():
            assert torch.equal(conn_params[k].detach().cpu(), ref_t), f"connector key {k} mutated!"
        return (num_sq / max(den_sq, 1e-12)) ** 0.5

    rel_l2_map: Dict[str, float] = {}
    for name, fspec in candidates:
        img_dir = eval_dir / "images" / name
        img_dir.mkdir(parents=True, exist_ok=True)
        pending = [it for it in all_prompts if not (img_dir / f"{it['id']}.png").exists()]
        rel_l2 = apply_fspec_inplace(fspec)
        rel_l2_map[name] = round(rel_l2, 6)
        if not pending:
            print(f"  [Eval Gen] {name} (rel_l2={rel_l2:.6f}): all images exist — skipping.", flush=True)
            continue

        print(f"\n=== [Eval Gen] {name} (rel_l2={rel_l2:.6f}, {len(pending)} imgs) ===", flush=True)
        t0 = time.time()
        with torch.inference_mode():
            for it in pending:
                pos = encode_v2_fast(it["prompt"])
                neg = ce.encode(clip06, it["neg"])[0]
                lat = {"samples": torch.zeros([1, 16, it["h"] // 8, it["w"] // 8])}
                samp = ks.sample(model, it["seed"], 30, 5.0, "res_multistep", "beta", pos, neg, lat, denoise=1.0)[0]
                im_t = vd.decode(vae, samp)[0]
                arr = (im_t[0].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                Image.fromarray(arr).save(img_dir / f"{it['id']}.png")
        dt = time.time() - t0
        print(f"  [Eval Gen] {name}: {len(pending)} imgs in {dt:.1f}s ({dt/len(pending):.2f}s/img)", flush=True)

    del stack, model, dm, conn, clip06, vae, dm_params, conn_params, orig_cpu, g2_ref, llm_ref, conn_ref
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Scoring Pointwise + Blind H2H directly vs Champion `ta_gem65_v645` ===", flush=True)
    engine = DecisionRewardEngine(cache_path=Path("/tmp/polish38b_eval_cache.sqlite"))
    summary: Dict[str, Any] = {
        "base_champion": "ta_gem65_v645",
        "candidates": [c[0] for c in candidates],
        "rel_l2": rel_l2_map,
        "pointwise": {},
        "h2h": {},
    }

    if champ_sum_p.exists():
        cs = json.loads(champ_sum_p.read_text(encoding="utf-8"))
        if "ta_gem65_v645" in cs.get("pointwise", {}):
            summary["pointwise"]["ta_gem65_v645"] = cs["pointwise"]["ta_gem65_v645"]
            pw = summary["pointwise"]["ta_gem65_v645"]
            l2 = pw["per_item"]["b02_liz02_portrait"]["defects"]["is_25d_or_3d_plastic"]
            print(
                f"  [REF] {'ta_gem65_v645':14s} | ALL={pw['all']['composite']:.4f} | A={pw['A_38b_hard']['composite']:.4f} "
                f"| B={pw['B_daily_2d']['composite']:.4f} (2D={pw['B_daily_2d']['2d']:.3f}, 2.5D={pw['B_daily_2d']['d25_d']:.3f}, liz02={l2:.3f})",
                flush=True,
            )

    for name, _ in candidates:
        img_dir = eval_dir / "images" / name
        pairs = [(img_dir / f"{it['id']}.png", it["prompt"]) for it in EVAL_PROMPTS_12]
        res = engine.score_batch(pairs, max_workers=6, max_side=1024, ignore_errors=False)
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
        pw_grp: Dict[str, Any] = {}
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
        l2 = per_item["b02_liz02_portrait"]["defects"]["is_25d_or_3d_plastic"]
        print(
            f"  [PW]  {name:14s} | ALL={pw_grp['all']['composite']:.4f} | A={pw_grp['A_38b_hard']['composite']:.4f} "
            f"| B={pw_grp['B_daily_2d']['composite']:.4f} (2D={pw_grp['B_daily_2d']['2d']:.3f}, 2.5D={pw_grp['B_daily_2d']['d25_d']:.3f}, liz02={l2:.3f})",
            flush=True,
        )

    def _run_h2h(tag_a: str, dir_a: Path, tag_b: str, dir_b: Path) -> Dict[str, Any]:
        rows: Dict[str, Any] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = {
                pool.submit(
                    engine.compare_pair,
                    dir_a / f"{it['id']}.png",
                    dir_b / f"{it['id']}.png",
                    it["prompt"],
                    debiased_swap=True,
                    max_side=896,
                ): it
                for it in EVAL_PROMPTS_12
            }
            for fut, it in futs.items():
                r = fut.result()
                rows[it["id"]] = {"group": it["group"], "margin": round(r.margin, 4), "p_a": round(r.p_a_wins, 4), "p_b": round(r.p_b_wins, 4)}
        grp_stats: Dict[str, Any] = {}
        for g in ("all", "A_38b_hard", "B_daily_2d"):
            sub = [v for v in rows.values() if g == "all" or v["group"] == g]
            W = sum(1 for v in sub if v["margin"] > 0.15)
            L = sum(1 for v in sub if v["margin"] < -0.15)
            grp_stats[g] = {"W": W, "T": len(sub) - W - L, "L": L, "mean_margin": round(sum(v["margin"] for v in sub) / len(sub), 4)}
        grp_stats["per_item"] = rows
        key = f"{tag_a}_vs_{tag_b}"
        summary["h2h"][key] = grp_stats
        print(
            f"  [H2H] {key:32s} | ALL {grp_stats['all']['W']}W/{grp_stats['all']['T']}T/{grp_stats['all']['L']}L "
            f"({grp_stats['all']['mean_margin']:+.4f}) | A ({grp_stats['A_38b_hard']['mean_margin']:+.3f}) | "
            f"B ({grp_stats['B_daily_2d']['mean_margin']:+.3f})",
            flush=True,
        )
        return grp_stats

    for name, _ in candidates:
        _run_h2h(name, eval_dir / "images" / name, "ta_gem65_v645", champ_dir)

    best_name, best_fspec = max(
        candidates,
        key=lambda c: summary["pointwise"][c[0]]["all"]["composite"] + 0.6 * summary["h2h"][f"{c[0]}_vs_ta_gem65_v645"]["all"]["mean_margin"],
    )
    best_margin = summary["h2h"][f"{best_name}_vs_ta_gem65_v645"]["all"]["mean_margin"]
    summary["best_rl_candidate"] = best_name
    summary["beats_ta_gem65_v645"] = best_margin > 0.0

    if v6c_dir.exists():
        _run_h2h(best_name, eval_dir / "images" / best_name, "v6_clean_base", v6c_dir)
    if v3_29_dir.exists():
        _run_h2h(best_name, eval_dir / "images" / best_name, "gem_v3_29b", v3_29_dir)

    # Visual comparison grids: Col 1 = ta_gem65_v645, Cols 2..6 = 5 RL candidates
    cols: List[Tuple[str, Path]] = [("ta_gem65_v645", champ_dir)] + [(n, eval_dir / "images" / n) for n, _ in candidates]
    for grp_key, gname in (("A_38b_hard", "grid_polish_groupA.jpg"), ("B_daily_2d", "grid_polish_groupB.jpg")):
        rows_spec = [
            (it["id"], [(lbl, d / f"{it['id']}.png") for lbl, d in cols])
            for it in EVAL_PROMPTS_12
            if it["group"] == grp_key
        ]
        make_grid(rows_spec, eval_dir / gname, cell_w=320, cell_h=390)

    make_grid(
        [(it["id"], [(lbl, d / f"{it['id']}.png") for lbl, d in cols]) for it in NICHE_ARTISTS_6],
        eval_dir / "grid_polish_niche.jpg",
        cell_w=320,
        cell_h=390,
    )

    # Export best RL candidate as drop-in single-file 8.81 GB `anima.3-8B-v2` bundle (1,358 keys)
    print(f"\n=== Exporting best RL bundle [{best_name}] (vs ta_gem65_v645: {best_margin:+.4f}) ===", flush=True)
    with safe_open(str(bundle_local), framework="pt", device="cpu") as f:
        bundle_meta = dict(f.metadata() or {})
    bundle_sd = load_file(str(bundle_local), device="cpu")
    deltas_diff = load_riemann_deltas(best_fspec)

    applied = 0
    for dk, dW in deltas_diff.items():
        ck = map_transformer_key(dk)
        assert ck in bundle_sd, f"Missing bundle key {ck}!"
        blk = int(ck.split(".")[2])
        assert blk not in G2_52_BLOCKS
        bundle_sd[ck] = (bundle_sd[ck].float() + dW).to(dtype=bundle_sd[ck].dtype).contiguous()
        applied += 1
    assert applied == 400 and len(bundle_sd) == 1358

    bundle_meta["anima_gem_rl_polish"] = best_name
    bundle_meta["anima_gem_rl_rel_l2"] = f"{rel_l2_map[best_name]:.6f}"
    export_p = out_dir / "export" / f"Anima-Gem-3.8B-v1-rl-{best_name}.safetensors"
    export_p.parent.mkdir(parents=True, exist_ok=True)
    save_file(bundle_sd, str(export_p), metadata=bundle_meta)

    summary["exported_bundle"] = str(export_p)
    summary["exported_bytes"] = export_p.stat().st_size
    (eval_dir / "eval_38b_polish_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"DONE! Best RL: {best_name} (vs ta_gem65_v645: {best_margin:+.4f}) -> {export_p} "
        f"({export_p.stat().st_size/1e9:.2f} GB, 1,358 keys)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Surgical bare-negative RL polish on Anima-Gem-3.8B-v1 (`ta_gem65_v645`).")
    parser.add_argument(
        "--base-bundle",
        default="/content/drive/MyDrive/anima_waifu_breakthrough/v38b_gem_x_deltamix_micro/export/Anima-Gem-3.8B-v1-ta_gem65_v645.safetensors",
    )
    parser.add_argument("--prompts", default=str(ROOT / "data" / "v38b_polish_prompts_120.json"))
    parser.add_argument("--out-dir", default="/content/drive/MyDrive/anima_waifu_breakthrough/v38b_polish_v1")
    parser.add_argument("--cache-dir", default="/tmp/anima_38b_polish_cache")
    parser.add_argument("--comfy-dir", default="/content/ComfyUI")
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--phase", choices=("rollouts", "train", "eval", "all"), default="all")
    parser.add_argument("--k-rollouts", type=int, default=6)
    parser.add_argument("--rollout-steps", type=int, default=24)
    parser.add_argument("--c2f-model", default="gemini-3.5-flash-lite")
    parser.add_argument("--c2f-min-adherence", type=float, default=0.70)
    parser.add_argument("--min-group-std", type=float, default=0.025)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save-steps", default="40,80,120")
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--attn-lr-mult", type=float, default=0.45)
    parser.add_argument("--cross-attn-lr-mult", type=float, default=0.35)
    parser.add_argument("--early-lr-mult", type=float, default=1.15)
    parser.add_argument("--early-blocks", type=int, default=17)
    parser.add_argument("--g1-mlp-lr-mult", type=float, default=1.15)
    parser.add_argument("--mlp-rank", type=int, default=32)
    parser.add_argument("--attn-rank", type=int, default=16)
    parser.add_argument("--beta", type=float, default=0.90)
    parser.add_argument("--wd", type=float, default=0.003)
    parser.add_argument("--beta-nft", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=0.06)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--shift", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_local = stage_to_tmp(Path(args.base_bundle), Path("/tmp/anima_38b_polish_models"))

    jsonl_path = out_dir / "nft_rollouts.jsonl"
    if args.phase in ("rollouts", "all"):
        jsonl_path = phase1_bare_neg_rollouts(args, out_dir, bundle_local)
    if args.phase in ("train", "all"):
        phase2_train_riemannion_polish(args, out_dir, Path(args.cache_dir), bundle_local, jsonl_path)
    if args.phase in ("eval", "all"):
        phase3_eval_and_export_bundle(args, out_dir, bundle_local)
    print(f"\n=== ALL PHASES FINISHED IN {(time.time()-t0)/60.0:.2f}m ===", flush=True)


if __name__ == "__main__":
    main()
