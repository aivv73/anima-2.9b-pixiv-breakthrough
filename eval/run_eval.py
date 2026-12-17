"""Run Anima-2.9B on the Pixiv 2D benchmark and score via Gemini Decision-2.

Supports:
  1. Generating benchmark images for base Anima-2.9B or a LoRA/DoRA checkpoint.
  2. Scoring all images with Gemini Decision-2 multi-axis Pixiv 2D rubric.
  3. Optional blind position-debiased pairwise A/B comparison against a baseline run.
  4. Exporting summary JSON + an interactive side-by-side HTML visual report.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reward.decision_reward import DecisionRewardEngine

DEFAULT_NEGATIVE = (
    "worst quality, low quality, blurry, jpeg artifacts, watermark, signature, text, "
    "3d, cgi, 2.5d, semi-realistic, photorealistic, plastic skin, bad anatomy, bad hands, "
    "extra fingers, fused fingers, missing fingers, mutated hands, deformed eyes"
)


def generate_images_with_pipeline(
    pipe,
    prompts: List[Dict[str, Any]],
    out_dir: Path,
    steps: int,
    guidance_scale: float,
    negative_prompt: str,
    batch_size: int = 4,
    skip_existing: bool = True,
) -> Dict[str, Path]:
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    pending_by_size: Dict[tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    for item in prompts:
        img_path = out_dir / f"{item['id']}.png"
        paths[item["id"]] = img_path
        if skip_existing and img_path.exists():
            continue
        pending_by_size[(int(item["width"]), int(item["height"]))].append(item)

    done_count = len(prompts) - sum(len(v) for v in pending_by_size.values())
    if done_count == len(prompts):
        print(f"All {len(prompts)} images already exist in {out_dir} — skipping generation.", flush=True)
        return paths

    for (w, h), bucket in pending_by_size.items():
        for start in range(0, len(bucket), batch_size):
            chunk = bucket[start : start + batch_size]
            gens = [torch.Generator(device="cuda").manual_seed(int(it["seed"])) for it in chunk]
            t0 = time.time()
            out = pipe(
                prompt=[it["prompt"] for it in chunk],
                negative_prompt=[negative_prompt] * len(chunk),
                width=w,
                height=h,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=gens,
            )
            for it, img in zip(chunk, out.images):
                img.save(out_dir / f"{it['id']}.png")
            done_count += len(chunk)
            ids_str = ",".join(it["id"] for it in chunk)
            print(
                f"[{done_count}/{len(prompts)}] Generated batch ({ids_str}) {w}x{h} "
                f"in {time.time()-t0:.1f}s ({(time.time()-t0)/len(chunk):.1f}s/img)",
                flush=True,
            )

    return paths


def generate_benchmark_images(
    prompts: List[Dict[str, Any]],
    out_dir: Path,
    model_id: str,
    lora_path: Optional[str],
    steps: int,
    guidance_scale: float,
    negative_prompt: str,
    batch_size: int = 4,
    skip_existing: bool = True,
    keep_base_llm_adapter: bool = False,
    comfy_ckpt: Optional[str] = None,
    llm_adapter_pt: Optional[str] = None,
) -> Dict[str, Path]:
    import torch
    from train.common_anima import load_anima_pipeline

    out_dir.mkdir(parents=True, exist_ok=True)
    if skip_existing and all((out_dir / f"{it['id']}.png").exists() for it in prompts):
        print(f"All {len(prompts)} images already exist in {out_dir} — skipping pipeline load.", flush=True)
        return {it["id"]: out_dir / f"{it['id']}.png" for it in prompts}

    pipe = load_anima_pipeline(
        model_id=model_id,
        lora_path=lora_path,
        comfy_ckpt=comfy_ckpt,
        llm_adapter_pt=llm_adapter_pt,
        keep_base_llm_adapter=keep_base_llm_adapter,
        dtype=torch.bfloat16,
    )
    return generate_images_with_pipeline(
        pipe=pipe,
        prompts=prompts,
        out_dir=out_dir,
        steps=steps,
        guidance_scale=guidance_scale,
        negative_prompt=negative_prompt,
        batch_size=batch_size,
        skip_existing=skip_existing,
    )


def write_html_report(
    report_path: Path,
    run_name: str,
    prompts: List[Dict[str, Any]],
    per_item: Dict[str, Dict[str, Any]],
    summary: Dict[str, Any],
    baseline_dir: Optional[Path] = None,
) -> None:
    rows = []
    for p in prompts:
        pid = p["id"]
        info = per_item.get(pid, {})
        cand_rel = f"images/{pid}.png"
        base_cell = ""
        if baseline_dir is not None and (baseline_dir / "images" / f"{pid}.png").exists():
            base_abs = (baseline_dir / "images" / f"{pid}.png").resolve()
            base_cell = f'<td><img src="file://{html.escape(str(base_abs))}" loading="lazy"></td>'
        pw_txt = ""
        if "pairwise" in info:
            pw = info["pairwise"]
            pw_txt = (
                f"<br><b>Pairwise vs baseline:</b> "
                f"P(cand)={pw['p_a_wins']:.2f}, P(tie)={pw['p_tie']:.2f}, P(base)={pw['p_b_wins']:.2f} "
                f"(margin {pw['margin']:+.2f})"
            )
        scores_str = ", ".join(f"{k}:{v:.2f}" for k, v in info.get("scores", {}).items())
        defects_str = ", ".join(f"{k}:{v:.2f}" for k, v in info.get("defects", {}).items())
        rows.append(
            f"<tr>"
            f"<td><b>{html.escape(pid)}</b><br><small>{html.escape(p['category'])}</small>"
            f"<br><small>{html.escape(p['prompt'][:220])}...</small>"
            f"<br><b>Composite: {info.get('composite_reward', 0.0):.3f}</b>"
            f"<br><small>Scores: {html.escape(scores_str)}</small>"
            f"<br><small>Defects: {html.escape(defects_str)}</small>{pw_txt}</td>"
            f"{base_cell}"
            f'<td><img src="{html.escape(cand_rel)}" loading="lazy"></td>'
            f"</tr>"
        )

    base_th = "<th>Baseline</th>" if baseline_dir is not None else ""
    doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Eval Report: {html.escape(run_name)}</title>
<style>
body {{ font-family: system-ui, sans-serif; background: #111; color: #eee; margin: 20px; }}
pre {{ background: #1c1c1c; padding: 12px; border-radius: 8px; overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
th, td {{ border: 1px solid #333; padding: 10px; vertical-align: top; }}
img {{ max-width: 380px; border-radius: 6px; display: block; }}
</style></head><body>
<h1>Anima-2.9B Pixiv 2D Benchmark — {html.escape(run_name)}</h1>
<pre>{html.escape(json.dumps(summary, indent=2))}</pre>
<table><tr><th>Prompt & Decision-2 Metrics</th>{base_th}<th>Candidate</th></tr>
{"".join(rows)}
</table></body></html>"""
    report_path.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Anima-2.9B on Pixiv 2D benchmark.")
    parser.add_argument("--prompts", default=str(ROOT / "eval" / "prompts_pixiv_v1.json"))
    parser.add_argument("--out-dir", required=True, help="Output directory for images & metrics")
    parser.add_argument("--run-name", default="anima-2.9b-run")
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--comfy-ckpt", default=None, help="Optional ComfyUI/Forge-Neo single-file .safetensors checkpoint")
    parser.add_argument("--llm-adapter-pt", default=None, help="Optional explicit llm_adapter .pt/.safetensors override")
    parser.add_argument("--lora-path", default=None, help="Optional LoRA/DoRA adapter dir or safetensors")
    parser.add_argument("--keep-base-llm-adapter", action="store_true", help="Keep base Anima llm_adapter (for character/artist A/B testing)")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=4, help="GPU batch size for eval generation (4-6 on A100/H100)")
    parser.add_argument("--guidance-scale", type=float, default=4.5)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE)
    parser.add_argument("--baseline-dir", default=None, help="Optional baseline run dir for blind pairwise eval")
    parser.add_argument("--score-only", action="store_true", help="Skip generation; score existing images/")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of prompts (0 = all)")
    parser.add_argument("--cache-db", default=None, help="SQLite cache path for Decision-2")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    if args.limit > 0:
        prompts = prompts[: args.limit]

    if not args.score_only:
        generate_benchmark_images(
            prompts=prompts,
            out_dir=img_dir,
            model_id=args.model_id,
            lora_path=args.lora_path,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            negative_prompt=args.negative_prompt,
            batch_size=args.batch_size,
            keep_base_llm_adapter=args.keep_base_llm_adapter,
            comfy_ckpt=args.comfy_ckpt,
            llm_adapter_pt=args.llm_adapter_pt,
        )

    engine = DecisionRewardEngine(
        cache_path=args.cache_db or (out_dir / "decision_cache.sqlite"),
    )

    items = [(img_dir / f"{p['id']}.png", p["prompt"]) for p in prompts]
    results = engine.score_batch(items, max_workers=args.workers, ignore_errors=True)

    per_item: Dict[str, Dict[str, Any]] = {}
    cat_rewards: Dict[str, List[float]] = defaultdict(list)
    axis_totals: Dict[str, List[float]] = defaultdict(list)
    defect_totals: Dict[str, List[float]] = defaultdict(list)
    total_tokens = 0
    blocked_count = 0

    for p, r in zip(prompts, results):
        if r is None:
            blocked_count += 1
            per_item[p["id"]] = {
                "category": p["category"],
                "blocked": True,
                "composite_reward": 0.0,
                "mean_confidence": 0.0,
                "scores": {},
                "defects": {"api_blocked": 1.0},
                "input_tokens": 0,
            }
            continue
        per_item[p["id"]] = {
            "category": p["category"],
            "composite_reward": r.composite_reward,
            "mean_confidence": r.mean_confidence,
            "scores": r.scores,
            "defects": r.defects,
            "input_tokens": r.input_tokens,
        }
        cat_rewards[p["category"]].append(r.composite_reward)
        for k, v in r.scores.items():
            axis_totals[k].append(v)
        for k, v in r.defects.items():
            defect_totals[k].append(v)
        total_tokens += r.input_tokens

    baseline_dir = Path(args.baseline_dir) if args.baseline_dir else None
    pairwise_margins: List[float] = []
    pairwise_wins = 0
    if baseline_dir is not None:
        for p in prompts:
            cand_img = img_dir / f"{p['id']}.png"
            base_img = baseline_dir / "images" / f"{p['id']}.png"
            if cand_img.exists() and base_img.exists():
                try:
                    pw = engine.compare_pair(cand_img, base_img, p["prompt"], debiased_swap=True)
                except Exception:
                    continue
                per_item[p["id"]]["pairwise"] = {
                    "p_a_wins": pw.p_a_wins,
                    "p_tie": pw.p_tie,
                    "p_b_wins": pw.p_b_wins,
                    "margin": pw.margin,
                    "confidence": pw.confidence,
                    "sub_winners": pw.sub_winners,
                }
                pairwise_margins.append(pw.margin)
                if pw.margin > 0.0:
                    pairwise_wins += 1
                total_tokens += pw.input_tokens

    scored_items = [x for x in per_item.values() if not x.get("blocked")]
    summary: Dict[str, Any] = {
        "run_name": args.run_name,
        "num_prompts": len(prompts),
        "num_scored": len(scored_items),
        "num_api_blocked": blocked_count,
        "mean_composite_reward": sum(x["composite_reward"] for x in scored_items) / max(len(scored_items), 1),
        "by_category": {k: sum(v) / len(v) for k, v in cat_rewards.items()},
        "mean_scores": {k: sum(v) / len(v) for k, v in axis_totals.items()},
        "mean_defects": {k: sum(v) / len(v) for k, v in defect_totals.items()},
        "total_decision_input_tokens": total_tokens,
        "est_decision_cost_usd": round(total_tokens * 0.10 / 1_000_000, 4),
    }
    if pairwise_margins:
        summary["pairwise_vs_baseline"] = {
            "compared": len(pairwise_margins),
            "win_rate": pairwise_wins / len(pairwise_margins),
            "mean_margin": sum(pairwise_margins) / len(pairwise_margins),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps({"summary": summary, "per_item": per_item}, indent=2), encoding="utf-8"
    )
    write_html_report(out_dir / "report.html", args.run_name, prompts, per_item, summary, baseline_dir)
    engine.close()

    print("\n=== EVAL SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved report to: {out_dir / 'report.html'}")


if __name__ == "__main__":
    main()
