"""Final pre-v2 verification gate for `silvermoon_la2b_0.75`:
  1. `knowledge_silv_la2b_0.75` — 24 held-out @artist + character prompts (`prompts_anima_knowledge.json`),
     Euler, steps=28, cfg=4.5, default negative; pairwise vs `knowledge_final_v1` & `knowledge_baseline`.
  2. `civitai_eulera_cfg3_noneg` — `prompts_civitai_anima_24.json` with `silvermoong`'s exact 2.9B recipe:
     Euler a (`stochastic_sampling=True`), CFG=3.0, empty negative; pairwise vs `nova_orange_am_v7`.
  3. `civitai_dpmpp2m_sde` — `prompts_civitai_anima_24.json` with CircleStone-recommended SDE solver
     (`sde-dpmsolver++` with flow sigmas `shift=3.0`, fallback to `FlowMatchEulerDiscreteScheduler` if
     the custom pipeline rejects it), CFG=4.5, default negative; pairwise vs `nova_orange_am_v7`.
  *(Note: `er_sde` is ComfyUI-native rather than a built-in Diffusers scheduler; test it directly in ComfyUI
    or Forge Neo after exporting `v2`.)*

Also saves the ~200 MB blended `la2b_0.75_adapter.pt` to `--out-root` for instant reuse in `v2` training.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CIRCLESTONE_BASE_2B = "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-base-v1.0.safetensors"
SILVERMOON_URL = "https://huggingface.co/silvermoong/SilvermoonMix-Anima-Evolved/resolve/main/SilvermoonMix-Anima29B-Evolved-V2.3.safetensors"


def _summarize_pw(metrics_data: dict) -> Optional[dict]:
    per = metrics_data.get("per_item", {})
    margins = [v["pairwise"]["margin"] for v in per.values() if "pairwise" in v]
    if not margins:
        return None
    n = len(margins)
    wins = sum(1 for x in margins if x > 0.0)
    by_cat: Dict[str, List[float]] = {}
    for v in per.values():
        if "pairwise" in v:
            by_cat.setdefault(v["category"], []).append(v["pairwise"]["margin"])
    subs = {}
    for axis in ("overall_winner", "anatomy_winner", "aesthetic_2d_winner"):
        am = [
            v["pairwise"]["sub_winners"][axis]["p_a"] - v["pairwise"]["sub_winners"][axis]["p_b"]
            for v in per.values()
            if axis in v.get("pairwise", {}).get("sub_winners", {})
        ]
        if am:
            subs[axis] = {
                "wins": sum(1 for x in am if x > 0.0),
                "win_rate": round(sum(1 for x in am if x > 0.0) / len(am), 4),
                "mean_margin": round(sum(am) / len(am), 4),
            }
    return {
        "wins": wins,
        "compared": n,
        "win_rate": round(wins / n, 4),
        "mean_margin": round(sum(margins) / n, 4),
        "by_category": {
            k: {"wins": sum(1 for x in vs if x > 0.0), "n": len(vs), "margin": round(sum(vs) / len(vs), 4)}
            for k, vs in by_cat.items()
        },
        "sub_winners": subs,
    }


def _score_vs_extra(prompts_path: Path, run_dir: Path, tag: str, anchor_dir: Path, cache_db: Path, workers: int) -> dict:
    from eval.bench_civitai_rivals import run_scoring

    tmp_dir = Path("/tmp/silv_verify_pw") / tag
    tmp_dir.mkdir(parents=True, exist_ok=True)
    link = tmp_dir / "images"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(run_dir / "images")
    m = run_scoring(prompts_path, tmp_dir, tag, anchor_dir, cache_db, workers)
    shutil.copy2(tmp_dir / "metrics.json", run_dir.parent / f"{tag}_metrics.json")
    return m


def _set_scheduler(pipe, base_sched_cfg: dict, kind: str) -> str:
    from diffusers import DPMSolverMultistepScheduler, FlowMatchEulerDiscreteScheduler

    if kind == "euler":
        pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(base_sched_cfg, stochastic_sampling=False)
        return "euler"
    if kind == "euler_a":
        try:
            pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(base_sched_cfg, stochastic_sampling=True)
            return "euler_a (stochastic_sampling=True)"
        except Exception as e:
            print(f"[Warn] euler_a unsupported ({e}); falling back to euler.", flush=True)
            pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(base_sched_cfg)
            return "euler_fallback"
    if kind == "dpmpp_2m_sde":
        try:
            shift = float(base_sched_cfg.get("shift", 3.0))
            pipe.scheduler = DPMSolverMultistepScheduler(
                num_train_timesteps=int(base_sched_cfg.get("num_train_timesteps", 1000)),
                prediction_type="flow_prediction",
                use_flow_sigmas=True,
                flow_shift=shift,
                algorithm_type="sde-dpmsolver++",
                solver_order=2,
            )
            return f"sde-dpmsolver++ (shift={shift})"
        except Exception as e:
            print(f"[Warn] dpmpp_2m_sde unsupported ({e}); falling back to euler_a.", flush=True)
            return _set_scheduler(pipe, base_sched_cfg, "euler_a")
    raise ValueError(f"Unknown scheduler kind: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify silvermoon_la2b_0.75 on knowledge_24 + Euler a / DPM++ 2M SDE.")
    parser.add_argument("--out-root", required=True, help="Output root (e.g. $DRIVE/eval/silv_la2b_verify)")
    parser.add_argument("--eval-root", required=True, help="Parent eval dir on Drive (contains knowledge_final_v1, civitai_24, ...)")
    parser.add_argument("--cache-dir", default="/content/rivals_verify")
    parser.add_argument("--cache-db", default="/tmp/silv_verify_decision_cache.sqlite")
    parser.add_argument("--model-id", default="CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--keep-ckpts", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    eval_root = Path(args.eval_root).resolve()
    cache_dir = Path(args.cache_dir)
    cache_db = Path(args.cache_db)
    cache_db.parent.mkdir(parents=True, exist_ok=True)

    p_know = ROOT / "eval" / "prompts_anima_knowledge.json"
    p_civ = ROOT / "eval" / "prompts_civitai_anima_24.json"
    know_prompts = json.loads(p_know.read_text(encoding="utf-8"))
    civ_prompts = json.loads(p_civ.read_text(encoding="utf-8"))

    from eval.bench_civitai_rivals import download_checkpoint, run_scoring
    from eval.run_eval import DEFAULT_NEGATIVE, generate_images_with_pipeline

    jobs = [
        ("knowledge_silv_la2b_0.75", p_know, know_prompts, "euler", 4.5, DEFAULT_NEGATIVE),
        ("civitai_eulera_cfg3_noneg", p_civ, civ_prompts, "euler_a", 3.0, ""),
        ("civitai_dpmpp2m_sde", p_civ, civ_prompts, "dpmpp_2m_sde", 4.5, DEFAULT_NEGATIVE),
    ]
    used_sched: Dict[str, str] = {}

    if not args.score_only:
        need = [j for j in jobs if not all((out_root / j[0] / "images" / f"{p['id']}.png").exists() for p in j[2])]
        if need:
            import torch
            from safetensors.torch import load_file
            from train.common_anima import load_anima_pipeline
            from train.convert_to_comfyui import (
                convert_comfyui_state_dict_to_diffusers,
                load_comfyui_into_anima_pipeline,
            )

            adapter_saved = out_root / "la2b_0.75_adapter.pt"
            pipe = load_anima_pipeline(model_id=args.model_id, dtype=torch.bfloat16, device="cuda")
            base_sched_cfg = dict(pipe.scheduler.config)

            f_silv = cache_dir / "silvermoon.safetensors"
            download_checkpoint(SILVERMOON_URL, f_silv)
            load_comfyui_into_anima_pipeline(pipe, f_silv, dtype=torch.bfloat16)
            if not args.keep_ckpts and f_silv.exists():
                f_silv.unlink()

            if adapter_saved.exists():
                print(f"Loading cached blended adapter from {adapter_saved}", flush=True)
                blended = torch.load(adapter_saved, map_location="cpu", weights_only=True)
            else:
                orig_la = {k: v.detach().cpu().to(torch.bfloat16).clone() for k, v in pipe.llm_adapter.state_dict().items()}
                f_base2b = cache_dir / "anima-base-v1.0.safetensors"
                download_checkpoint(CIRCLESTONE_BASE_2B, f_base2b)
                raw2b = load_file(str(f_base2b), device="cpu")
                _, base2b_la, _ = convert_comfyui_state_dict_to_diffusers(raw2b, dtype=torch.bfloat16, expected_layers=28)
                blended = {
                    k: (0.25 * orig_la[k].float() + 0.75 * base2b_la[k].float()).to(torch.bfloat16).contiguous()
                    for k in orig_la
                }
                del raw2b, base2b_la, orig_la
                gc.collect()
                if not args.keep_ckpts and f_base2b.exists():
                    f_base2b.unlink()
                torch.save(blended, adapter_saved)
                print(f"Saved reusable blended llm_adapter -> {adapter_saved} ({adapter_saved.stat().st_size/1e6:.1f} MB)", flush=True)

            pipe.llm_adapter.load_state_dict(blended, strict=True)
            del blended
            gc.collect()

            for name, _, plist, sched_kind, cfg, neg in need:
                print(f"\n--- [{name}] sched={sched_kind} cfg={cfg} neg_len={len(neg)} ---", flush=True)
                used = _set_scheduler(pipe, base_sched_cfg, sched_kind)
                used_sched[name] = used
                t0 = time.time()
                try:
                    generate_images_with_pipeline(
                        pipe=pipe,
                        prompts=plist,
                        out_dir=out_root / name / "images",
                        steps=args.steps,
                        guidance_scale=cfg,
                        negative_prompt=neg,
                        batch_size=args.batch_size,
                        skip_existing=True,
                    )
                except Exception as e:
                    print(f"[Warn] {name} failed with {used}: {e}", flush=True)
                    if sched_kind != "euler":
                        # Retry once with Euler a (if dpmpp failed) or skip
                        used_sched[name] = f"FAILED ({used}): {e}"
                        continue
                    raise
                print(f"[{name}] Done in {time.time()-t0:.1f}s ({used})", flush=True)

            del pipe
            gc.collect()
            torch.cuda.empty_cache()

    print("\n=== Phase 2: Scoring with Decision-2 ===", flush=True)
    summary = {"schedulers": used_sched, "runs": {}}
    total_cost = 0.0

    # 1. Knowledge vs v1 & base
    k_dir = out_root / "knowledge_silv_la2b_0.75"
    if all((k_dir / "images" / f"{p['id']}.png").exists() for p in know_prompts):
        m_kv1 = run_scoring(p_know, k_dir, "knowledge_silv_la2b_0.75", eval_root / "knowledge_final_v1", cache_db, args.workers)
        sm = m_kv1["summary"]
        total_cost += sm.get("est_decision_cost_usd", 0.0)
        entry = {
            "composite": round(sm["mean_composite_reward"], 4),
            "by_category": {k: round(v, 4) for k, v in sm["by_category"].items()},
            "scores": {k: round(v, 4) for k, v in sm["mean_scores"].items()},
            "defects": {k: round(v, 4) for k, v in sm["mean_defects"].items()},
            "vs_knowledge_v1": _summarize_pw(m_kv1),
        }
        if (eval_root / "knowledge_baseline").exists():
            m_kb = _score_vs_extra(p_know, k_dir, "knowledge_silv_vs_base", eval_root / "knowledge_baseline", cache_db, args.workers)
            entry["vs_knowledge_base"] = _summarize_pw(m_kb)
            total_cost += m_kb["summary"].get("est_decision_cost_usd", 0.0)
        summary["runs"]["knowledge_silv_la2b_0.75"] = entry

    # 2 & 3. Civitai sampler ablations vs Nova Orange AM v7
    nova_dir = eval_root / "civitai_24" / "nova_orange_am_v7"
    for name in ("civitai_eulera_cfg3_noneg", "civitai_dpmpp2m_sde"):
        r_dir = out_root / name
        if not all((r_dir / "images" / f"{p['id']}.png").exists() for p in civ_prompts):
            continue
        m = run_scoring(p_civ, r_dir, name, nova_dir, cache_db, args.workers)
        sm = m["summary"]
        bc = sm["by_category"]
        total_cost += sm.get("est_decision_cost_usd", 0.0)
        summary["runs"][name] = {
            "composite": round(sm["mean_composite_reward"], 4),
            "excl_nl": round(sum(v for k, v in bc.items() if k != "natural_language") / 5, 4),
            "nl": round(bc["natural_language"], 4),
            "by_category": {k: round(v, 4) for k, v in bc.items()},
            "scores": {k: round(v, 4) for k, v in sm["mean_scores"].items()},
            "defects": {k: round(v, 4) for k, v in sm["mean_defects"].items()},
            "vs_nova_orange": _summarize_pw(m),
        }

    summary["total_est_cost_usd"] = round(total_cost, 4)
    out_json = out_root / "verify_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== VERIFY SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
