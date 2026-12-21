"""Generate K=6 on-policy C2F-DiffusionNFT rollouts for Anima-3.8B in native ComfyUI.

Uses DeltaMix 3.8B Q35 V6_clean + GumGum10 Semantic Connector v2 (`res_multistep + beta`)
for 100% zero train/inference mismatch, with three key speed & quality optimizations:
  1) Keeps Qwen3-0.6B + Qwen3.5-4B resident on GPU (when VRAM >= 48 GB) instead of
     unloading/reloading per prompt (~30x faster prompt encoding).
  2) Generates all 3 coarse rollouts (k=0,1,2) in ONE batched BS=3 KSampler pass.
  3) Overlaps Gemini Decision-2 (v2 profile) API scoring of prompt i-1 with GPU
     generation of prompt i, and preserves exact quoted text / panel layouts / @artist
     tags in C2F prompt expansions.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.caption_hydrogen import _call_hydrogen
from reward.decision_reward import DecisionRewardEngine
from train.connector_v2_bridge import load_anima38b_package
from train.generate_nft_rollouts import (
    V2_PENALTY_WEIGHTS,
    V2_POSITIVE_WEIGHTS,
    normalize_group_nft_rewards,
)

DEFAULT_NEG_38B = (
    "worst quality, low quality, blurry, jpeg artifacts, watermark, signature, text, "
    "3d, cgi, 2.5d, semi-realistic, photorealistic, plastic skin, bad anatomy, bad hands, "
    "extra fingers, fused fingers, missing fingers, mutated hands, deformed eyes"
)
TEXT_SAFE_NEG_38B = (
    "worst quality, low quality, blurry, jpeg artifacts, watermark, signature, "
    "3d, cgi, 2.5d, semi-realistic, photorealistic, plastic skin, bad anatomy, bad hands, "
    "extra fingers, fused fingers, missing fingers, mutated hands, deformed eyes"
)


def expand_coarse_to_fine_38b(
    coarse_prompt: str,
    n_fine: int,
    api_key: str,
    model: str = "gemini-3.5-flash-lite",
) -> List[str]:
    """Expand a coarse prompt into `n_fine` pure-2D Pixiv modes while preserving 3.8B spatial/text/panel/@artist constraints."""
    instruction = (
        f"You are expanding a coarse anime illustration prompt into {n_fine} visually distinct, "
        f"fine-grained pure 2D Japanese Pixiv anime prompts while STRICTLY keeping EVERY original subject, "
        f"character name, series/copyright tag, `@artist` tag, quoted text string, panel layout, and spatial relation verbatim.\n"
        f"Coarse prompt: {coarse_prompt}\n\n"
        f"CRITICAL PRESERVATION RULES:\n"
        f"- Copy any `@artist` tag(s) VERBATIM in the exact same prefix position; DO NOT dilute that artist's palette.\n"
        f"- Keep every canonical character name, series, hair/eye color, and outfit 100% faithful.\n"
        f"- Preserve EVERY quoted text string (e.g. \"CAFE LUMIERE\", \"OPEN\") character-for-character.\n"
        f"- Preserve exact left/center/right spatial placements and multi-panel (4-panel / 2-panel / 3-panel) assignments.\n"
        f"- NEVER turn regular anime portraits/panels into chibi, and NEVER add unrequested text captions or labels.\n"
        f"- NEVER introduce 2.5D, 3D, CGI, semi-realistic plastic skin, or muddy silhouette-only lighting.\n\n"
        f"For each of the {n_fine} expansions, vary ONE different bold combination of:\n"
        f"- crisp 2D anime cel/key-visual lighting (clean key light on face & eyes, expressive rim light, readable shadows even in dim scenes)\n"
        f"- expressive framing / camera angle (only where it does not conflict with explicit spatial/panel layout)\n"
        f"- natural hand pose, crisp Japanese 2D linework, vibrant anime illustration polish\n"
        f"Return ONLY a JSON array of {n_fine} strings."
    )
    try:
        raw = _call_hydrogen(
            api_key=api_key,
            parts=[{"text": instruction}],
            model=model,
            thinking_level="LOW" if "gemini-4" in model else None,
            max_output_tokens=2048 if "gemini-4" in model else 1280,
            temperature=0.82,
            response_mime_type="application/json",
        )
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            clean = [str(x).strip() for x in parsed if str(x).strip()]
            if len(clean) >= n_fine:
                return clean[:n_fine]
    except Exception as e:
        print(f"  [C2F fallback] {model} error: {e}", flush=True)
    return [coarse_prompt] * n_fine


def load_comfy_38b_stack(comfy_dir: Path, base_ckpt: Path, conn_ckpt: Path):
    """Load ComfyUI + V6_clean + Semantic Connector v2 + Qwen3-0.6B + Qwen3.5-4B + Wan VAE."""
    dm_dir = comfy_dir / "models" / "diffusion_models"
    te_dir = comfy_dir / "models" / "text_encoders"
    vae_dir = comfy_dir / "models" / "vae"
    for d in (dm_dir, te_dir, vae_dir):
        d.mkdir(parents=True, exist_ok=True)

    def _link(src: Path, dst: Path):
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src)

    _link(base_ckpt, dm_dir / base_ckpt.name)
    _link(conn_ckpt, te_dir / conn_ckpt.name)
    te06 = Path(hf_hub_download("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors"))
    te4b = Path(hf_hub_download("lylogummy/Anima-3.8B", "text_encoders/qwen35_4b.safetensors"))
    vae_p = Path(hf_hub_download("circlestone-labs/Anima", "split_files/vae/qwen_image_vae.safetensors"))
    _link(te06, te_dir / "qwen_3_06b_base.safetensors")
    _link(te4b, te_dir / "qwen35_4b.safetensors")
    _link(vae_p, vae_dir / "qwen_image_vae.safetensors")

    os.chdir(comfy_dir)
    pkg = load_anima38b_package(comfy_dir)
    import comfy.model_management as mm
    import comfy.ops
    import comfy.sd
    import comfy.utils
    import nodes

    AnimaQwen35Loader = pkg.NODE_CLASS_MAPPINGS["AnimaQwen35Loader"]
    sc2_mod = sys.modules[f"{pkg.__name__}.semantic_connector_v2"]
    prompt_mod = sys.modules[f"{pkg.__name__}.prompt"]
    runtime_mod = sys.modules[f"{pkg.__name__}.semantic_v2_runtime"]

    st, mt = comfy.utils.load_torch_file(str(base_ckpt), return_metadata=True)
    cst, cmt = comfy.utils.load_torch_file(str(conn_ckpt), return_metadata=True)
    cleaned = {}
    for k, v in cst.items():
        ck = k
        for pref in ("net.anima_v2_connector.", "anima_v2_connector.", "model.diffusion_model.anima_v2_connector."):
            if ck.startswith(pref):
                ck = ck[len(pref) :]
                break
        cleaned[ck] = v

    model = comfy.sd.load_diffusion_model_state_dict(st, model_options={}, metadata=mt or {})
    base_m = model.model
    dm = base_m.diffusion_model
    na = dm.llm_adapter
    ops = base_m.model_config.custom_operations or comfy.ops.pick_operations(
        base_m.get_dtype(),
        base_m.manual_cast_dtype,
        fp8_optimizations=base_m.model_config.optimizations.get("fp8", False),
        model_config=base_m.model_config,
    )
    ad = {k[len("anima_v2_adapter_") :]: v for k, v in (cmt or {}).items() if k.startswith("anima_v2_adapter_")}
    conn = sc2_mod.QualityAnchoredSemanticConnectorV2(
        native_adapter=na,
        semantic_source_dim=2560,
        layer_indices=(7, 15, 23, 31),
        operations=ops,
        num_queries=int(ad.get("semantic_query_tokens", "64")),
        resampler_blocks=int(ad.get("semantic_resampler_blocks", "6")),
        resampler_dim=int(ad.get("semantic_resampler_dim", "2048")),
        resampler_heads=int(ad.get("semantic_resampler_heads", "16")),
        mlp_hidden_dim=int(ad.get("semantic_resampler_mlp_hidden_dim", "5632")),
        initialize_from_native=False,
        register_native_adapter=False,
        initialize_resampler=False,
    )
    conn.load_trainable_state_dict(cleaned, assign=model.is_dynamic())
    conn.eval().requires_grad_(False)
    conn._anima_v2_model_managed = True
    conn._anima_v2_bundle_path = base_ckpt.name
    dm.add_module("anima_v2_connector", conn)
    mm.archive_model_dtypes(conn)
    model.size = 0

    clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
    clip4b = AnimaQwen35Loader().load_clip("qwen35_4b.safetensors")[0]
    vae = nodes.VAELoader().load_vae("qwen_image_vae.safetensors")[0]

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    keep_clips_resident = vram_gb >= 48.0
    print(
        f"[ComfyUI 3.8B] Loaded {base_ckpt.name} + Connector v2 ({len(cleaned)} tensors) "
        f"| VRAM={vram_gb:.1f} GB | keep_clips_resident={keep_clips_resident}",
        flush=True,
    )

    def encode_v2_prompt(text: str):
        """Fast V2 conditioning that avoids unloading clips on high-VRAM GPUs."""
        UnifiedPrompt = prompt_mod.AnimaQwen35UnifiedPrompt
        native = UnifiedPrompt._encode_native(clip06, text)
        native_source, native_meta = native[0]
        semantic_states, semantic_mask = UnifiedPrompt._encode_semantic_layers(clip4b, text)
        if not keep_clips_resident:
            mm.unload_model_and_clones(clip06.patcher, unload_additional_models=False, all_devices=True)
            mm.unload_model_and_clones(clip4b.patcher, unload_additional_models=False, all_devices=True)
        expanded, _ = runtime_mod.emit_conditioning(
            expanded_adapter=conn,
            native_adapter=na,
            native=native,
            native_source=native_source,
            native_metadata=native_meta,
            semantic_states=semantic_states,
            semantic_mask=semantic_mask,
            adapter_strength=1.0,
            architecture=prompt_mod.V2_ARCHITECTURE,
            checkpoint_path=base_ckpt.name,
        )
        return expanded

    return {
        "model": model,
        "clip06": clip06,
        "clip4b": clip4b,
        "vae": vae,
        "nodes": nodes,
        "encode_v2_prompt": encode_v2_prompt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate on-policy ComfyUI 3.8B C2F-DiffusionNFT rollouts.")
    parser.add_argument("--prompts", required=True, help="Path to data/v38b_rl_prompts_450.json")
    parser.add_argument("--out-dir", required=True, help="Output dir for rollouts/ and nft_rollouts.jsonl")
    parser.add_argument("--base-ckpt", required=True, help="Path to DeltaMix_3.8B_Q35_V6_clean.safetensors")
    parser.add_argument("--connector-ckpt", required=True, help="Path to anima_connector_only.safetensors")
    parser.add_argument("--comfy-dir", default="/content/ComfyUI")
    parser.add_argument("--cache-db", default="/tmp/nft38b_decision_cache.sqlite")
    parser.add_argument("--k-rollouts", type=int, default=6)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--c2f-explore", action="store_true")
    parser.add_argument("--c2f-model", default="gemini-3.5-flash-lite")
    parser.add_argument("--c2f-min-adherence", type=float, default=0.72)
    parser.add_argument("--min-group-std", type=float, default=0.03)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sync-every", type=int, default=20)
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    assert api_key, "GEMINI_API_KEY env var missing!"

    out_dir = Path(args.out_dir)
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
        f"[Rollouts 3.8B] target={len(prompts)} | done={len(done_ids)} | skipped={len(skipped_ids)} | pending={len(pending)}",
        flush=True,
    )
    if not pending:
        print("[Rollouts 3.8B] All prompts already processed!", flush=True)
        return

    # Stage base checkpoint & connector onto fast local /tmp SSD once
    tmp_models = Path("/tmp/anima_38b_models")
    tmp_models.mkdir(parents=True, exist_ok=True)
    base_src, conn_src = Path(args.base_ckpt), Path(args.connector_ckpt)
    base_local = tmp_models / base_src.name
    conn_local = tmp_models / conn_src.name
    if not base_local.exists():
        print(f"Staging {base_src.name} to local /tmp SSD...", flush=True)
        shutil.copy2(base_src, base_local)
    if not conn_local.exists():
        shutil.copy2(conn_src, conn_local)

    stack = load_comfy_38b_stack(Path(args.comfy_dir), base_local, conn_local)
    model = stack["model"]
    clip06 = stack["clip06"]
    vae = stack["vae"]
    nodes = stack["nodes"]
    encode_v2_prompt = stack["encode_v2_prompt"]

    ksampler = nodes.KSampler()
    vae_decode = nodes.VAEDecode()
    clip_enc = nodes.CLIPTextEncode()

    # Cache the two constant negative conditionings ONCE
    with torch.inference_mode():
        neg_default_cond = clip_enc.encode(clip06, DEFAULT_NEG_38B)[0]
        neg_textsafe_cond = clip_enc.encode(clip06, TEXT_SAFE_NEG_38B)[0]

    print(f"[Reward] Using v2 profile: pos={V2_POSITIVE_WEIGHTS} pen={V2_PENALTY_WEIGHTS}", flush=True)
    reward_engine = DecisionRewardEngine(
        cache_path=Path(args.cache_db),
        positive_weights=V2_POSITIVE_WEIGHTS,
        penalty_weights=V2_PENALTY_WEIGHTS,
    )

    cfg_schedule = [4.5, 5.0, 4.8, 5.2, 4.6, 5.0]
    total_written = 0
    total_c2f_accepted = 0
    processed_since_sync = 0
    consecutive_api_failures = 0

    def _record_skipped(pid: str, reason: str) -> None:
        if pid in skipped_ids:
            return
        skipped_ids.add(pid)
        with skipped_path.open("a", encoding="utf-8") as fs:
            fs.write(f"{pid}\n")
        print(f"  [Skip] {pid}: {reason}", flush=True)

    # Background executor so scoring prompt i-1 overlaps with GPU generation of prompt i!
    score_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_score: Optional[Tuple[Dict[str, Any], List[Path], int, float, concurrent.futures.Future]] = None

    f_out = jsonl_path.open("a", encoding="utf-8")

    def _consume_score(item_info):
        nonlocal total_written, total_c2f_accepted, processed_since_sync, consecutive_api_failures, f_out
        it, r_paths, n_coarse, dt_gen, fut = item_info
        pid = it["id"]
        coarse_prompt = it["prompt"]
        w, h = int(it.get("width", 896)), int(it.get("height", 1152))
        scores = fut.result()

        valid_indices = [k for k, s in enumerate(scores) if s is not None]
        if len(valid_indices) < 2:
            consecutive_api_failures += 1
            print(
                f"  [API Warn] {pid}: only {len(valid_indices)} valid scores "
                f"(consecutive_api_failures={consecutive_api_failures}/3)",
                flush=True,
            )
            if consecutive_api_failures >= 3:
                raise RuntimeError("Aborting after 3 consecutive Gemini API failures (check key/quota).")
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
                adherence = s.scores.get("prompt_adherence", 0.0)
                p25d = s.defects.get("is_25d_or_3d_plastic", 0.0)
                if s.composite_reward >= coarse_median and p25d <= 0.25 and adherence >= args.c2f_min_adherence:
                    kept_indices.append(k)
                    c2f_hit += 1
                    total_c2f_accepted += 1

        if len(kept_indices) < 2:
            _record_skipped(pid, f"only {len(kept_indices)} kept after C2F gates")
            return

        raw_rewards = [scores[k].composite_reward for k in kept_indices]
        p25ds = [scores[k].defects.get("is_25d_or_3d_plastic", 0.0) for k in kept_indices]
        mean_r = sum(raw_rewards) / len(raw_rewards)
        std_r = math.sqrt(sum((x - mean_r) ** 2 for x in raw_rewards) / len(raw_rewards))
        if std_r < args.min_group_std:
            _record_skipped(pid, f"low variance std={std_r:.4f} < {args.min_group_std}")
            return

        nft_rs = normalize_group_nft_rewards(raw_rewards, p25ds, temp=1.5)
        for k, raw_r, p25d, nr in zip(kept_indices, raw_rewards, p25ds, nft_rs):
            s = scores[k]
            rec = {
                "prompt_id": pid,
                "prompt": coarse_prompt,
                "knowledge_mode": it.get("knowledge_mode", "oc"),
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
            f"  [{len(done_ids):3d}/{len(prompts)}] {pid:14s} ({it.get('knowledge_mode',''):18s}) | "
            f"kept={len(kept_indices)}/{args.k_rollouts} (c2f+{c2f_hit}) | "
            f"raw={min(raw_rewards):.3f}..{max(raw_rewards):.3f} (std={std_r:.3f}) | "
            f"2.5D={min(p25ds):.2f}..{max(p25ds):.2f} | gen={dt_gen:.1f}s",
            flush=True,
        )
        if processed_since_sync >= args.sync_every:
            os.fsync(f_out.fileno())
            f_out.close()
            f_out = jsonl_path.open("a", encoding="utf-8")
            processed_since_sync = 0

    t_run_start = time.time()
    try:
        for idx, item in enumerate(pending, 1):
            pid = item["id"]
            coarse_prompt = item["prompt"]
            w, h = int(item.get("width", 896)), int(item.get("height", 1152))
            km = item.get("knowledge_mode", "")
            neg_cond = neg_textsafe_cond if (km == "hard_38b_text" or '"' in coarse_prompt) else neg_default_cond

            p_dir = img_root / pid
            p_dir.mkdir(parents=True, exist_ok=True)
            rollout_paths: List[Path] = [p_dir / f"k{k}.png" for k in range(args.k_rollouts)]
            missing_ks = [k for k, rp in enumerate(rollout_paths) if not rp.exists()]

            n_coarse = args.k_rollouts // 2 if args.c2f_explore else args.k_rollouts
            n_fine = args.k_rollouts - n_coarse

            t0 = time.time()
            if missing_ks:
                missing_coarse = [k for k in missing_ks if k < n_coarse]
                missing_fine = [k for k in missing_ks if k >= n_coarse]

                # 1) Generate ALL missing coarse rollouts in ONE batched GPU pass (with BS=1 safety fallback)
                if missing_coarse:
                    base_seed = int(hashlib.sha1(f"{pid}:coarse:38b".encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
                    cfg = cfg_schedule[idx % len(cfg_schedule)]
                    try:
                        with torch.inference_mode():
                            pos_c = encode_v2_prompt(coarse_prompt)
                            lat_c = {"samples": torch.zeros([len(missing_coarse), 16, h // 8, w // 8])}
                            sampled_c = ksampler.sample(
                                model,
                                base_seed,
                                args.steps,
                                cfg,
                                "res_multistep",
                                "beta",
                                pos_c,
                                neg_cond,
                                lat_c,
                                denoise=1.0,
                            )[0]
                            imgs_c = vae_decode.decode(vae, sampled_c)[0]
                        for j, k in enumerate(missing_coarse):
                            arr = (imgs_c[j].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                            Image.fromarray(arr).save(rollout_paths[k])
                    except Exception as batch_err:
                        print(f"  [Batch fallback BS=1] {pid}: {batch_err}", flush=True)
                        for k in missing_coarse:
                            c_seed = int(hashlib.sha1(f"{pid}:coarse:{k}:38b".encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
                            with torch.inference_mode():
                                pos_c = encode_v2_prompt(coarse_prompt)
                                lat_c = {"samples": torch.zeros([1, 16, h // 8, w // 8])}
                                sampled_c = ksampler.sample(
                                    model, c_seed, args.steps, cfg, "res_multistep", "beta",
                                    pos_c, neg_cond, lat_c, denoise=1.0,
                                )[0]
                                img_c = vae_decode.decode(vae, sampled_c)[0]
                            arr = (img_c[0].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                            Image.fromarray(arr).save(rollout_paths[k])

                # 2) Generate C2F fine expansions (each has its own fine prompt)
                if missing_fine:
                    fine_prompts = expand_coarse_to_fine_38b(coarse_prompt, n_fine, api_key, model=args.c2f_model)
                    for k in missing_fine:
                        fp = fine_prompts[k - n_coarse]
                        f_seed = int(hashlib.sha1(f"{pid}:fine:{k}:38b".encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
                        cfg_f = cfg_schedule[(idx + k) % len(cfg_schedule)]
                        with torch.inference_mode():
                            pos_f = encode_v2_prompt(fp)
                            lat_f = {"samples": torch.zeros([1, 16, h // 8, w // 8])}
                            sampled_f = ksampler.sample(
                                model,
                                f_seed,
                                args.steps,
                                cfg_f,
                                "res_multistep",
                                "beta",
                                pos_f,
                                neg_cond,
                                lat_f,
                                denoise=1.0,
                            )[0]
                            img_f = vae_decode.decode(vae, sampled_f)[0]
                        arr = (img_f[0].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                        Image.fromarray(arr).save(rollout_paths[k])

            dt_gen = time.time() - t0

            # Consume previous prompt's overlapped Gemini score before queuing the new one
            if pending_score is not None:
                _consume_score(pending_score)
                pending_score = None

            fut = score_pool.submit(
                reward_engine.score_batch,
                [(p, coarse_prompt) for p in rollout_paths],
                max_workers=args.workers,
                max_side=1024,
                ignore_errors=True,
            )
            pending_score = (item, rollout_paths, n_coarse, dt_gen, fut)

        if pending_score is not None:
            _consume_score(pending_score)
            pending_score = None
    finally:
        score_pool.shutdown(wait=True)
        os.fsync(f_out.fileno())
        f_out.close()

    print(
        f"\n[Rollouts 3.8B DONE] written={total_written} | c2f_accepted={total_c2f_accepted} | "
        f"total_done={len(done_ids)}/{len(prompts)} | elapsed={(time.time()-t_run_start)/60:.1f}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
