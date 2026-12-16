"""Generate ALL K=6 on-policy rollouts per prompt and assign continuous DiffusionNFT rewards r in [0, 1].

Unlike DPO (which discards 4 of 6 rollouts), DiffusionNFT (ICLR 2026 Oral, arXiv:2509.16117)
learns from EVERY single rollout using continuous group-normalized + absolute rewards from
`gemini-decision-2` (anti-2.5D + hands + eyes + prompt adherence) + `gemini-embedding-2` diversity!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.run_eval import DEFAULT_NEGATIVE
from reward.decision_reward import DecisionRewardEngine
from reward.embedding_diversity import MultimodalDiversityEngine
from train.common_anima import load_anima_pipeline


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def normalize_group_nft_rewards(
    raw_rewards: List[float],
    is_25d_probs: List[float],
    temp: float = 1.5,
) -> List[float]:
    """Map group rewards into smooth calibrated r in [0.02, 0.98] for DiffusionNFT.

    Combines group-relative z-score (strong contrast within each prompt) with hard
    anti-2.5D suppression (any rollout with P(2.5D) > 0.35 is forced into negative branch r <= 0.10!).
    """
    n = len(raw_rewards)
    mean_r = sum(raw_rewards) / max(n, 1)
    var_r = sum((x - mean_r) ** 2 for x in raw_rewards) / max(n, 1)
    std_r = math.sqrt(var_r) + 1e-4

    out: List[float] = []
    for raw, p25d in zip(raw_rewards, is_25d_probs):
        z = (raw - mean_r) / std_r
        r = _sigmoid(z * temp)
        # Hard negative-aware suppression for 2.5D / plastic generations!
        if p25d > 0.35:
            r = min(r, max(0.02, 0.15 * (1.0 - p25d)))
        out.append(max(0.02, min(0.98, r)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DiffusionNFT rollouts with Gemini Decision-2 continuous rewards.")
    parser.add_argument("--prompts", required=True, help="JSON list of diverse Pixiv 2D prompts")
    parser.add_argument("--out-dir", required=True, help="Output dir for rollouts & nft_rollouts.jsonl")
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--prev-ckpt", default=None, help="Previous checkpoint (Stage 1 SFT or prior NFT iter)")
    parser.add_argument("--k-rollouts", type=int, default=6)
    parser.add_argument("--steps", type=int, default=26)
    parser.add_argument("--use-diversity", action="store_true", help="Add Embedding-2 diversity bonus")
    parser.add_argument("--diversity-weight", type=float, default=0.12)
    parser.add_argument("--min-group-std", type=float, default=0.03, help="Skip zero-variance groups")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    img_root = out_dir / "rollouts"
    img_root.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "nft_rollouts.jsonl"

    prompts: List[Dict[str, Any]] = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    if args.limit > 0:
        prompts = prompts[: args.limit]

    done_ids = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["prompt_id"])

    pipe = load_anima_pipeline(
        model_id=args.model_id,
        lora_path=args.prev_ckpt,
        merge_lora=bool(args.prev_ckpt),
        dtype=torch.bfloat16,
    )
    reward_engine = DecisionRewardEngine(cache_path=out_dir / "nft_decision_cache.sqlite")
    div_engine = MultimodalDiversityEngine() if args.use_diversity else None

    # Mix normal CFG and slightly lower CFG so DiffusionNFT also learns cleaner low-CFG trajectories
    cfg_schedule = [4.0, 4.5, 5.0, 3.5, 4.2, 4.8]
    total_written = 0

    with jsonl_path.open("a", encoding="utf-8") as f_out:
        for idx, item in enumerate(prompts, 1):
            pid = item["id"]
            if pid in done_ids:
                continue

            prompt = item["prompt"]
            w = int(item.get("width", 896))
            h = int(item.get("height", 1152))
            p_dir = img_root / pid
            p_dir.mkdir(parents=True, exist_ok=True)

            rollout_paths: List[Path] = []
            t0 = time.time()
            for k in range(args.k_rollouts):
                rp = p_dir / f"k{k}.png"
                rollout_paths.append(rp)
                if rp.exists():
                    continue
                seed = abs(hash((pid, k, args.prev_ckpt or "base"))) % (2**31 - 1)
                gen = torch.Generator(device="cuda").manual_seed(seed)
                cfg = cfg_schedule[k % len(cfg_schedule)]
                out = pipe(
                    prompt=prompt,
                    negative_prompt=DEFAULT_NEGATIVE,
                    width=w,
                    height=h,
                    num_inference_steps=args.steps,
                    guidance_scale=cfg,
                    generator=gen,
                )
                out.images[0].save(rp)

            scores = reward_engine.score_batch([(p, prompt) for p in rollout_paths], max_workers=args.workers)
            raw_rewards = [s.composite_reward for s in scores]
            p25ds = [s.defects.get("is_25d_or_3d_plastic", 0.0) for s in scores]

            if div_engine is not None and len(rollout_paths) > 1:
                vecs = div_engine.embed_batch(rollout_paths, max_workers=args.workers)
                div_scores = div_engine.group_diversity_scores(vecs)
                raw_rewards = [r + args.diversity_weight * d for r, d in zip(raw_rewards, div_scores)]

            mean_r = sum(raw_rewards) / len(raw_rewards)
            std_r = math.sqrt(sum((x - mean_r) ** 2 for x in raw_rewards) / len(raw_rewards))
            if std_r < args.min_group_std:
                print(f"[{idx}/{len(prompts)}] {pid}: skipped low-variance group (std={std_r:.4f})", flush=True)
                continue

            nft_rs = normalize_group_nft_rewards(raw_rewards, p25ds)
            for k, (rp, s, raw_r, r_nft) in enumerate(zip(rollout_paths, scores, raw_rewards, nft_rs)):
                rec = {
                    "prompt_id": pid,
                    "k": k,
                    "prompt": prompt,
                    "width": w,
                    "height": h,
                    "image_path": str(rp),
                    "raw_reward": raw_r,
                    "nft_r": r_nft,
                    "is_25d": s.defects.get("is_25d_or_3d_plastic", 0.0),
                    "scores": s.scores,
                    "defects": s.defects,
                }
                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_written += 1
            f_out.flush()
            print(
                f"[{idx}/{len(prompts)}] {pid}: +{len(rollout_paths)} NFT rollouts | "
                f"raw=[{min(raw_rewards):+.2f}..{max(raw_rewards):+.2f}] | "
                f"r=[{min(nft_rs):.2f}..{max(nft_rs):.2f}] | {time.time()-t0:.1f}s",
                flush=True,
            )

    reward_engine.close()
    print(f"Done! Wrote {total_written:,} continuous-reward DiffusionNFT rollouts -> {jsonl_path}", flush=True)


if __name__ == "__main__":
    main()
