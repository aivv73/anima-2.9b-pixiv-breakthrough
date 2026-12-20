"""Generate K=6 on-policy rollouts per prompt with C2F (Coarse-to-Fine, arXiv:2612.17983) exploration
and continuous DiffusionNFT (ICLR 2026 Oral) rewards from Gemini Decision-2.

C2F-DiffusionNFT breakthrough:
  - For each coarse prompt, generates 3 direct coarse rollouts + 3 fine-grained expansions
    synthesized by `gemini-4-hydrogen` (varying camera angle, lighting, hand gesture, 2D brushwork).
  - Dual Reward Gate via `gemini-decision-2` evaluated STRICTLY against the ORIGINAL coarse prompt:
      Gate 1: Fine rollout beats coarse median reward and passes anti-2.5D gate (is_25d <= 0.25).
      Gate 2: Fine rollout preserves high adherence (>= 0.72) to the ORIGINAL coarse prompt.
  - Surviving diverse fine trajectories are stored under `coarse_prompt`, transferring rich,
    non-collapsed Pixiv 2D variety into short-prompt generation!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.caption_hydrogen import _call_hydrogen
from eval.run_eval import DEFAULT_NEGATIVE
from reward.decision_reward import DecisionRewardEngine
from reward.embedding_diversity import MultimodalDiversityEngine
from train.common_anima import load_anima_pipeline


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def expand_coarse_to_fine(
    coarse_prompt: str,
    n_fine: int,
    api_key: str,
    model: str = "gemini-3.5-flash-lite",
) -> List[str]:
    """Use Gemini (default gemini-3.5-flash-lite) to create diverse fine-grained visual modes of a coarse prompt."""
    instruction = (
        f"You are expanding a coarse anime illustration prompt into {n_fine} visually distinct, "
        f"fine-grained pure 2D Pixiv anime prompts while STRICTLY keeping EVERY original subject, "
        f"character name, series/copyright tag, `@artist` tag, and canonical character trait verbatim.\n"
        f"Coarse prompt: {coarse_prompt}\n\n"
        f"CRITICAL PRESERVATION RULES:\n"
        f"- If the coarse prompt contains any `@artist` tag(s), copy them VERBATIM in the exact same prefix position "
        f"and DO NOT override or dilute that artist's signature palette/contrast.\n"
        f"- If the coarse prompt names a canonical anime/game character or series, keep the character name, series, "
        f"hair, eye color, and iconic outfit 100% faithful.\n\n"
        f"For each of the {n_fine} expansions, vary ONE different bold combination of:\n"
        f"- dramatic camera angle / dynamic framing (e.g., bold low-angle, expressive close-up, sweeping wide shot, diagonal depth)\n"
        f"- expressive high-craft 2D anime lighting (e.g., dramatic golden rim light, deep chiaroscuro shadows, vibrant backlit twilight, crisp atmospheric bounce)\n"
        f"- natural hand gesture / expressive body pose / dynamic flowing hair & fabric\n"
        f"- pure 2D Japanese anime illustration craft (bold crisp linework, dramatic key visual shading, expressive brushwork — never generic flat pastel unless the artist is pastel)\n"
        f"NEVER introduce 2.5D, 3D, CGI, or contradicting characters. "
        f"Return ONLY a JSON array of {n_fine} strings."
    )
    try:
        raw = _call_hydrogen(
            api_key=api_key,
            parts=[{"text": instruction}],
            model=model,
            thinking_level="LOW" if "gemini-4" in model else None,
            max_output_tokens=2048 if "gemini-4" in model else 1024,
            temperature=0.85,
            response_mime_type="application/json",
        )
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            clean = [str(x).strip() for x in parsed if str(x).strip()]
            if len(clean) >= n_fine:
                return clean[:n_fine]
    except Exception as e:
        print(f"  C2F expansion fallback ({model} error: {e})", flush=True)
    return [coarse_prompt] * n_fine


def normalize_group_nft_rewards(
    raw_rewards: List[float],
    is_25d_probs: List[float],
    temp: float = 1.5,
) -> List[float]:
    n = len(raw_rewards)
    mean_r = sum(raw_rewards) / max(n, 1)
    var_r = sum((x - mean_r) ** 2 for x in raw_rewards) / max(n, 1)
    std_r = math.sqrt(var_r) + 1e-4

    out: List[float] = []
    for raw, p25d in zip(raw_rewards, is_25d_probs):
        z = (raw - mean_r) / std_r
        r = _sigmoid(z * temp)
        if p25d > 0.35:
            r = min(r, max(0.02, 0.15 * (1.0 - p25d)))
        out.append(max(0.02, min(0.98, r)))
    return out


V2_POSITIVE_WEIGHTS: Dict[str, float] = {
    "pixiv_2d_aesthetic": 0.20,
    "face_eyes_craft": 0.24,
    "hands_anatomy": 0.24,
    "composition_lighting": 0.22,
    "prompt_adherence": 0.10,
}

V2_PENALTY_WEIGHTS: Dict[str, float] = {
    "is_25d_or_3d_plastic": 0.45,
    "has_anatomy_or_hand_defect": 0.40,
    "has_face_defect": 0.28,
    "has_artifacts_or_text": 0.30,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate C2F-DiffusionNFT rollouts with Gemini Decision-2 continuous rewards."
    )
    parser.add_argument("--prompts", required=True, help="JSON list of diverse Pixiv 2D prompts")
    parser.add_argument("--out-dir", required=True, help="Output dir for rollouts & nft_rollouts.jsonl")
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--comfy-ckpt", default=None, help="Optional base ComfyUI/Forge-Neo single-file .safetensors checkpoint")
    parser.add_argument("--llm-adapter-pt", default=None, help="Optional explicit llm_adapter .pt/.safetensors override")
    parser.add_argument("--prev-ckpt", default=None, help="Previous checkpoint (Stage 1 SFT or prior NFT iter)")
    parser.add_argument("--cache-db", default="/tmp/nft_decision_cache.sqlite", help="Local SQLite cache (avoid Google Drive FUSE WAL deadlocks)")
    parser.add_argument("--reward-profile", choices=("v1", "v2"), default="v1", help="Decision-2 reward weights (v2 boosts Comp/Light, Face, Hands, Artf/Anat penalties)")
    parser.add_argument("--k-rollouts", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=6, help="GPU batch size per rollout step (6 generates all K=6 in 1 pass!)")
    parser.add_argument("--steps", type=int, default=26)
    parser.add_argument("--c2f-explore", action="store_true", help="Enable C2F-GRPO (arXiv:2612.17983) coarse-to-fine exploration")
    parser.add_argument("--c2f-model", default="gemini-3.5-flash-lite", help="Gemini model for C2F prompt expansion")
    parser.add_argument("--c2f-min-adherence", type=float, default=0.72, help="Gate 2: min coarse-prompt adherence for fine rollouts")
    parser.add_argument("--use-diversity", action="store_true", help="Add Embedding-2 diversity bonus")
    parser.add_argument("--diversity-weight", type=float, default=0.12)
    parser.add_argument("--min-group-std", type=float, default=0.03)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--sync-every",
        type=int,
        default=25,
        help="Close & reopen nft_rollouts.jsonl every N newly processed prompts so Drive FUSE flushes safely",
    )
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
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

    def _record_skipped(pid: str, reason: str) -> None:
        if pid in skipped_ids:
            return
        skipped_ids.add(pid)
        with skipped_path.open("a", encoding="utf-8") as fs:
            fs.write(f"{pid}\n")
        print(f"  [Skip] {pid}: {reason} (recorded in {skipped_path.name})", flush=True)

    pending_count = sum(1 for it in prompts if it["id"] not in done_ids and it["id"] not in skipped_ids)
    print(
        f"[Rollouts] target={len(prompts)} | done={len(done_ids)} | skipped={len(skipped_ids)} | pending={pending_count}",
        flush=True,
    )
    if pending_count == 0:
        print(f"[Rollouts] All {len(prompts)} prompts already processed — skipping pipeline load.", flush=True)
        return

    pipe = load_anima_pipeline(
        model_id=args.model_id,
        comfy_ckpt=args.comfy_ckpt,
        llm_adapter_pt=args.llm_adapter_pt,
        lora_path=args.prev_ckpt,
        merge_lora=bool(args.prev_ckpt),
        dtype=torch.bfloat16,
    )
    if args.reward_profile == "v2":
        print(f"[Reward] Using v2 profile: pos={V2_POSITIVE_WEIGHTS} pen={V2_PENALTY_WEIGHTS}", flush=True)
        reward_engine = DecisionRewardEngine(
            cache_path=Path(args.cache_db),
            positive_weights=V2_POSITIVE_WEIGHTS,
            penalty_weights=V2_PENALTY_WEIGHTS,
        )
    else:
        reward_engine = DecisionRewardEngine(cache_path=Path(args.cache_db))
    div_engine = MultimodalDiversityEngine() if args.use_diversity else None

    cfg_schedule = [4.0, 4.5, 5.0, 3.8, 4.4, 4.8]
    total_written = 0
    total_c2f_accepted = 0
    processed_since_sync = 0
    consecutive_api_failures = 0

    f_out = jsonl_path.open("a", encoding="utf-8")
    try:
        for idx, item in enumerate(prompts, 1):
            pid = item["id"]
            if pid in done_ids or pid in skipped_ids:
                continue

            coarse_prompt = item["prompt"]
            w = int(item.get("width", 896))
            h = int(item.get("height", 1152))
            p_dir = img_root / pid
            p_dir.mkdir(parents=True, exist_ok=True)

            rollout_paths: List[Path] = [p_dir / f"k{k}.png" for k in range(args.k_rollouts)]
            missing_ks = [k for k, rp in enumerate(rollout_paths) if not rp.exists()]

            # C2F: half coarse prompts, half fine-grained Hydrogen expansions (skip Hydrogen if all PNGs already exist)
            n_coarse = args.k_rollouts // 2 if args.c2f_explore else args.k_rollouts
            n_fine = args.k_rollouts - n_coarse
            gen_prompts = [coarse_prompt] * n_coarse
            if n_fine > 0:
                if missing_ks:
                    gen_prompts += expand_coarse_to_fine(coarse_prompt, n_fine, api_key, model=args.c2f_model)
                else:
                    gen_prompts += [coarse_prompt] * n_fine

            t0 = time.time()
            # Generate missing rollouts in parallel GPU batches (up to K=6 in 1 forward pass!)
            for b_start in range(0, len(missing_ks), args.batch_size):
                b_ks = missing_ks[b_start : b_start + args.batch_size]
                gens = [
                    torch.Generator(device="cuda").manual_seed(
                        int(hashlib.sha1(f"{pid}:{k}:{args.prev_ckpt or 'base'}".encode("utf-8")).hexdigest()[:8], 16)
                        % (2**31 - 1)
                    )
                    for k in b_ks
                ]
                cfg = cfg_schedule[(idx + b_start) % len(cfg_schedule)]
                out = pipe(
                    prompt=[gen_prompts[k] for k in b_ks],
                    negative_prompt=[DEFAULT_NEGATIVE] * len(b_ks),
                    width=w,
                    height=h,
                    num_inference_steps=args.steps,
                    guidance_scale=cfg,
                    generator=gens,
                )
                for k, img in zip(b_ks, out.images):
                    img.save(rollout_paths[k])

            # Evaluate ALL K rollouts strictly against the ORIGINAL coarse_prompt!
            scores = reward_engine.score_batch(
                [(p, coarse_prompt) for p in rollout_paths],
                max_workers=args.workers,
                ignore_errors=True,
            )

            valid_indices = [k for k, s in enumerate(scores) if s is not None]
            if len(valid_indices) < 2:
                consecutive_api_failures += 1
                print(
                    f"  [API Warn] {pid}: only {len(valid_indices)} valid scores "
                    f"(NOT blacklisted; consecutive_api_failures={consecutive_api_failures}/3)",
                    flush=True,
                )
                if consecutive_api_failures >= 3:
                    raise RuntimeError(
                        "Aborting rollout generation after 3 consecutive Gemini API scoring failures "
                        "(check billing/quota/key). Existing PNGs were kept and NOT added to skipped.txt."
                    )
                continue
            consecutive_api_failures = 0

            # C2F Dual Reward Gates for fine-expanded trajectories (k >= n_coarse)
            coarse_scores = sorted(
                scores[k].composite_reward for k in valid_indices if k < n_coarse
            )
            coarse_median = coarse_scores[len(coarse_scores) // 2] if coarse_scores else 0.0

            kept_indices: List[int] = []
            for k in valid_indices:
                s = scores[k]
                if k < n_coarse:
                    kept_indices.append(k)
                else:
                    adherence = s.scores.get("prompt_adherence", 0.0)
                    p25d = s.defects.get("is_25d_or_3d_plastic", 0.0)
                    # Gate 1 (beats coarse median & pure 2D) + Gate 2 (faithful to original coarse prompt)
                    if (
                        s.composite_reward >= coarse_median
                        and p25d <= 0.25
                        and adherence >= args.c2f_min_adherence
                    ):
                        kept_indices.append(k)
                        total_c2f_accepted += 1

            if len(kept_indices) < 2:
                _record_skipped(pid, f"only {len(kept_indices)} kept after C2F gates")
                continue

            raw_rewards = [scores[k].composite_reward for k in kept_indices]
            p25ds = [scores[k].defects.get("is_25d_or_3d_plastic", 0.0) for k in kept_indices]

            if div_engine is not None:
                try:
                    vecs = div_engine.embed_batch(
                        [rollout_paths[k] for k in kept_indices], max_workers=args.workers
                    )
                    div_scores = div_engine.group_diversity_scores(vecs)
                    raw_rewards = [r + args.diversity_weight * d for r, d in zip(raw_rewards, div_scores)]
                except Exception as e:
                    print(f"  [Diversity] Embedding-2 fallback (skipping diversity bonus for {pid}: {e})", flush=True)

            mean_r = sum(raw_rewards) / len(raw_rewards)
            std_r = math.sqrt(sum((x - mean_r) ** 2 for x in raw_rewards) / len(raw_rewards))
            if std_r < args.min_group_std:
                _record_skipped(pid, f"low group std={std_r:.4f} < {args.min_group_std}")
                continue

            nft_rs = normalize_group_nft_rewards(raw_rewards, p25ds)
            for k, raw_r, r_nft in zip(kept_indices, raw_rewards, nft_rs):
                s = scores[k]
                rec = {
                    "prompt_id": pid,
                    "k": k,
                    "source_mode": "fine_c2f" if k >= n_coarse else "coarse",
                    # Always store under coarse_prompt so DiffusionNFT transfers diverse modes to short prompts!
                    "prompt": coarse_prompt,
                    "gen_prompt": gen_prompts[k],
                    "width": w,
                    "height": h,
                    "image_path": str(rollout_paths[k]),
                    "raw_reward": raw_r,
                    "nft_r": r_nft,
                    "is_25d": s.defects.get("is_25d_or_3d_plastic", 0.0),
                    "scores": s.scores,
                    "defects": s.defects,
                }
                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_written += 1
            f_out.flush()
            processed_since_sync += 1
            if args.sync_every > 0 and processed_since_sync >= args.sync_every:
                f_out.close()
                f_out = jsonl_path.open("a", encoding="utf-8")
                processed_since_sync = 0
                print(f"  [Sync] Closed & reopened {jsonl_path.name} ({total_written:,} rows written this session)", flush=True)
            c2f_in_group = sum(1 for k in kept_indices if k >= n_coarse)
            print(
                f"[{idx}/{len(prompts)}] {pid}: +{len(kept_indices)} NFT rollouts (C2F kept={c2f_in_group}/{n_fine}) | "
                f"raw=[{min(raw_rewards):+.2f}..{max(raw_rewards):+.2f}] | {time.time()-t0:.1f}s",
                flush=True,
            )
    finally:
        f_out.close()

    reward_engine.close()
    print(
        f"Done! Wrote {total_written:,} C2F-DiffusionNFT rollouts ({total_c2f_accepted:,} gated fine transfers) -> {jsonl_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
