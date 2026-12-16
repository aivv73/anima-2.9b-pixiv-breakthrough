"""Generate K=6 on-policy rollouts per prompt with Anima-2.9B and build calibrated Flow-DPO pairs.

Uses:
  - Gemini Decision-2 multi-axis continuous scoring (anti-2.5D + hands + eyes + prompt adherence)
  - Optional Gemini Decision-2 position-debiased pairwise confirmation on (top, bottom)
  - Optional Gemini Embedding-2 diversity weighting to discourage mode collapse
"""

from __future__ import annotations

import argparse
import json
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate on-policy rollouts and Decision-2 preference pairs.")
    parser.add_argument("--prompts", required=True, help="JSON list of diverse DPO prompts")
    parser.add_argument("--out-dir", required=True, help="Output directory for rollouts & dpo_pairs.jsonl")
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--stage1-ckpt", default=None, help="Stage 1 harmonized checkpoint (merged before sampling)")
    parser.add_argument("--k-rollouts", type=int, default=6)
    parser.add_argument("--steps", type=int, default=26)
    parser.add_argument("--min-reward-gap", type=float, default=0.08)
    parser.add_argument("--pairwise-confirm", action="store_true", help="Run debiased pairwise Decision-2 confirmation")
    parser.add_argument("--use-diversity", action="store_true", help="Add Embedding-2 diversity bonus to winner selection")
    parser.add_argument("--diversity-weight", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    img_root = out_dir / "rollouts"
    img_root.mkdir(parents=True, exist_ok=True)
    pairs_path = out_dir / "dpo_pairs.jsonl"

    prompts: List[Dict[str, Any]] = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    if args.limit > 0:
        prompts = prompts[: args.limit]

    # Resume support: skip prompt IDs already written to pairs_path
    done_ids = set()
    if pairs_path.exists():
        for line in pairs_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["prompt_id"])

    pipe = load_anima_pipeline(
        model_id=args.model_id,
        lora_path=args.stage1_ckpt,
        merge_lora=bool(args.stage1_ckpt),
        dtype=torch.bfloat16,
    )
    reward_engine = DecisionRewardEngine(cache_path=out_dir / "dpo_decision_cache.sqlite")
    div_engine = MultimodalDiversityEngine() if args.use_diversity else None

    # Slight CFG exploration across the K rollouts yields richer preference contrast
    cfg_schedule = [4.0, 4.5, 5.0, 4.2, 4.8, 5.2]
    accepted = 0

    with pairs_path.open("a", encoding="utf-8") as f_pairs:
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
                seed = abs(hash((pid, k))) % (2**31 - 1)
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

            # Score all K candidates concurrently via Gemini Decision-2
            scores = reward_engine.score_batch([(p, prompt) for p in rollout_paths], max_workers=args.workers)
            effective_rewards = [s.composite_reward for s in scores]

            if div_engine is not None and len(rollout_paths) > 1:
                vecs = div_engine.embed_batch(rollout_paths, max_workers=args.workers)
                div_scores = div_engine.group_diversity_scores(vecs)
                effective_rewards = [
                    r + args.diversity_weight * d for r, d in zip(effective_rewards, div_scores)
                ]

            best_idx = max(range(len(effective_rewards)), key=lambda i: effective_rewards[i])
            worst_idx = min(range(len(effective_rewards)), key=lambda i: effective_rewards[i])
            gap = effective_rewards[best_idx] - effective_rewards[worst_idx]

            # Reject pairs where winner itself looks 2.5D/plastic or gap is too noisy
            win_25d = scores[best_idx].defects.get("is_25d_or_3d_plastic", 0.0)
            if gap < args.min_reward_gap or win_25d > 0.30:
                print(
                    f"[{idx}/{len(prompts)}] {pid}: skipped (gap={gap:.3f}, win_25d={win_25d:.2f}) in {time.time()-t0:.1f}s"
                )
                continue

            pair_weight = min(2.0, max(0.35, gap * 3.0))
            pw_margin = None
            if args.pairwise_confirm:
                pw = reward_engine.compare_pair(
                    rollout_paths[best_idx],
                    rollout_paths[worst_idx],
                    prompt,
                    debiased_swap=True,
                )
                pw_margin = pw.margin
                if pw.margin < 0.12 or pw.confidence < 0.55:
                    print(
                        f"[{idx}/{len(prompts)}] {pid}: skipped pairwise (margin={pw.margin:+.2f}, conf={pw.confidence:.2f})"
                    )
                    continue
                pair_weight = min(2.0, max(0.4, pw.margin * 2.0 * pw.confidence))

            record = {
                "prompt_id": pid,
                "prompt": prompt,
                "width": w,
                "height": h,
                "winner_path": str(rollout_paths[best_idx]),
                "loser_path": str(rollout_paths[worst_idx]),
                "winner_reward": scores[best_idx].composite_reward,
                "loser_reward": scores[worst_idx].composite_reward,
                "reward_gap": gap,
                "pairwise_margin": pw_margin,
                "pair_weight": pair_weight,
            }
            f_pairs.write(json.dumps(record, ensure_ascii=False) + "\n")
            f_pairs.flush()
            accepted += 1
            print(
                f"[{idx}/{len(prompts)}] {pid}: ACCEPTED (win={record['winner_reward']:.3f}, "
                f"lose={record['loser_reward']:.3f}, gap={gap:.3f}, w={pair_weight:.2f}) in {time.time()-t0:.1f}s"
            )

    reward_engine.close()
    print(f"Done! Accepted {accepted} high-confidence Flow-DPO pairs -> {pairs_path}")


if __name__ == "__main__":
    main()
