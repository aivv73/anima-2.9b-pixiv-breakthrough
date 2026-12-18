"""Run the 32-prompt unseen stress test on Anima-Gem-2.9B v2 (or any Anima-2.9B checkpoint).

Generates 8 categories x 4 prompts (characters, artist_steering, artist_mix, multi_character,
pure_nl, hands_props_text, hard_poses_camera, lighting_no_artist), embeds A1111 `parameters`
PNGInfo, stitches one labeled 1x4 sheet per category plus a compact master `overview_grid.jpg`,
and optionally scores every image with `gemini-decision-2` (`--score`).

100% resumable per image. Uses local `/tmp` SQLite cache when scoring (never Drive FUSE).
Note: On Colab, call `google.colab.runtime.unassign()` from the notebook cell directly after
`!python3 ...` (it cannot unassign from inside a subprocess).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.run_eval import DEFAULT_NEGATIVE

BASE_MODEL_ID = "CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers"
DEFAULT_DRIVE_CKPT = "/content/drive/MyDrive/anima_waifu_breakthrough/v2_run/export_v2_soup50/Anima-Gem-2.9B-v2-soup50.safetensors"
DEFAULT_HF_URL = "https://huggingface.co/zamay/Anima-Gem-2.9B/resolve/main/Anima-Gem-2.9B-v2.safetensors"
DEFAULT_LOCAL_CKPT = "/content/Anima-Gem-2.9B-v2.safetensors"
DEFAULT_OUT_DIR = "/content/drive/MyDrive/anima_waifu_breakthrough/eval/stress_test_v2"
DEFAULT_MODEL_NAME = "Anima-Gem-2.9B-v2"
DEFAULT_MODEL_HASH = "14f39e6446"

CATEGORY_ORDER = [
    "characters",
    "artist_steering",
    "artist_mix",
    "multi_character",
    "pure_nl",
    "hands_props_text",
    "hard_poses_camera",
    "lighting_no_artist",
]

CATEGORY_TITLES = {
    "characters": "01 · Characters (unseen canon)",
    "artist_steering": "02 · @Artist Steering (same prompt & seed)",
    "artist_mix": "03 · @Artist Mix & Mediums",
    "multi_character": "04 · Multi-Character & Spatial Binding",
    "pure_nl": "05 · Pure Natural Language (zero tags)",
    "hands_props_text": "06 · Hands, Props, Mirror & Text",
    "hard_poses_camera": "07 · Hard Poses & Extreme Camera",
    "lighting_no_artist": "08 · Dim Lighting & Aspect Ratios (no @artist)",
}


def build_a1111_parameters(
    prompt: str,
    negative_prompt: str,
    steps: int,
    sampler: str,
    cfg: float,
    seed: int,
    width: int,
    height: int,
    model_name: str,
    model_hash: str,
) -> str:
    sampler_label = {"euler": "Euler", "euler_a": "Euler a", "dpmpp_2m_sde": "DPM++ 2M SDE"}.get(sampler, sampler)
    lines = [prompt]
    if negative_prompt:
        lines.append(f"Negative prompt: {negative_prompt}")
    meta = (
        f"Steps: {steps}, Sampler: {sampler_label}, Schedule type: SGM Uniform, "
        f"CFG scale: {cfg}, Seed: {seed}, Size: {width}x{height}, Model: {model_name}"
    )
    if model_hash:
        meta += f", Model hash: {model_hash}"
    lines.append(meta)
    return "\n".join(lines)


def _load_font(size: int):
    from PIL import ImageFont

    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/nix/store/fa2vzgw2pds7gjb9671n9fbphfw65sk3-dejavu-fonts-2.37/share/fonts/truetype/DejaVuSans-Bold.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_contact_sheets(
    prompts: Sequence[Dict[str, Any]],
    img_dir: Path,
    sheets_dir: Path,
    scores: Optional[Dict[str, Dict[str, Any]]] = None,
    tile_w: int = 440,
    overview_tile_w: int = 260,
) -> List[Path]:
    """Build one horizontal sheet per category + one master overview_grid.jpg."""
    from PIL import Image, ImageDraw

    sheets_dir.mkdir(parents=True, exist_ok=True)
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in prompts:
        if (img_dir / f"{it['id']}.png").exists():
            by_cat[it["category"]].append(it)

    ordered_cats = [c for c in CATEGORY_ORDER if c in by_cat] + [
        c for c in sorted(by_cat) if c not in CATEGORY_ORDER
    ]
    if not ordered_cats:
        return []

    font_hdr = _load_font(20)
    font_lbl = _load_font(15)
    font_ov_hdr = _load_font(16)
    font_ov_lbl = _load_font(12)
    written: List[Path] = []
    overview_rows: List[Image.Image] = []

    def _render_row(cat: str, items: List[Dict[str, Any]], tw: int, f_hdr, f_lbl, pad: int = 10, gap: int = 8):
        hdr_h = f_hdr.size + 14 if hasattr(f_hdr, "size") else 28
        lbl_h = f_lbl.size + 12 if hasattr(f_lbl, "size") else 22
        tiles: List[Image.Image] = []
        for it in items:
            pid = it["id"]
            im = Image.open(img_dir / f"{pid}.png").convert("RGB")
            th = max(1, int(round(im.size[1] * tw / im.size[0])))
            im = im.resize((tw, th), Image.Resampling.LANCZOS)
            card = Image.new("RGB", (tw, th + lbl_h), (26, 26, 32))
            card.paste(im, (0, lbl_h))
            label = f"{pid} · {it.get('label', pid)}"
            color = (238, 240, 245)
            if scores and pid in scores and not scores[pid].get("blocked"):
                comp = float(scores[pid]["composite_reward"])
                label += f" ({comp:.3f})"
                if comp >= 0.50:
                    color = (120, 235, 170)
                elif comp < 0.30:
                    color = (248, 130, 130)
            ImageDraw.Draw(card).text((6, 5), label[:48], fill=color, font=f_lbl)
            tiles.append(card)
        max_th = max(t.size[1] for t in tiles)
        row_w = pad * 2 + sum(t.size[0] for t in tiles) + gap * (len(tiles) - 1)
        row = Image.new("RGB", (row_w, pad * 2 + hdr_h + max_th), (16, 16, 20))
        title = CATEGORY_TITLES.get(cat, cat)
        if scores:
            vals = [scores[it["id"]]["composite_reward"] for it in items if it["id"] in scores and not scores[it["id"]].get("blocked")]
            if vals:
                title += f"   |   mean {sum(vals) / len(vals):.3f}"
        ImageDraw.Draw(row).text((pad, pad + 2), title, fill=(245, 245, 248), font=f_hdr)
        x = pad
        for t in tiles:
            row.paste(t, (x, pad + hdr_h))
            x += t.size[0] + gap
        return row

    for idx, cat in enumerate(ordered_cats, 1):
        items = by_cat[cat]
        row = _render_row(cat, items, tile_w, font_hdr, font_lbl)
        out_p = sheets_dir / f"{idx:02d}_{cat}.jpg"
        row.save(out_p, format="JPEG", quality=92, optimize=True, progressive=True)
        written.append(out_p)
        overview_rows.append(_render_row(cat, items, overview_tile_w, font_ov_hdr, font_ov_lbl, pad=6, gap=6))

    if overview_rows:
        max_w = max(r.size[0] for r in overview_rows)
        total_h = sum(r.size[1] for r in overview_rows) + 6 * (len(overview_rows) - 1)
        ov = Image.new("RGB", (max_w, total_h), (10, 10, 14))
        y = 0
        for r in overview_rows:
            ov.paste(r, (0, y))
            y += r.size[1] + 6
        ov_p = sheets_dir.parent / "overview_grid.jpg"
        ov.save(ov_p, format="JPEG", quality=90, optimize=True, progressive=True)
        written.append(ov_p)

    return written


def score_stress_images(
    engine: Any,
    prompts: Sequence[Dict[str, Any]],
    img_dir: Path,
    workers: int = 8,
) -> Dict[str, Any]:
    existing = [it for it in prompts if (img_dir / f"{it['id']}.png").exists()]
    items = [(img_dir / f"{it['id']}.png", it["prompt"]) for it in existing]
    results = engine.score_batch(items, max_workers=workers, ignore_errors=True)

    per_item: Dict[str, Dict[str, Any]] = {}
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    total_tokens = 0
    blocked = 0
    for it, r in zip(existing, results):
        pid = it["id"]
        if r is None:
            blocked += 1
            rec = {"category": it["category"], "label": it.get("label", pid), "blocked": True, "composite_reward": 0.0, "scores": {}, "defects": {}}
        else:
            rec = {
                "category": it["category"],
                "label": it.get("label", pid),
                "composite_reward": r.composite_reward,
                "scores": r.scores,
                "defects": r.defects,
                "input_tokens": r.input_tokens,
            }
            by_cat[it["category"]].append(rec)
            total_tokens += int(r.input_tokens)
        per_item[pid] = rec

    scored = [v for v in per_item.values() if not v.get("blocked")]
    def _avg(recs: List[Dict[str, Any]], group: str, key: str) -> float:
        vals = [r[group][key] for r in recs if key in r.get(group, {})]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    cat_summary: Dict[str, Dict[str, Any]] = {}
    for cat in [c for c in CATEGORY_ORDER if c in by_cat] + [c for c in sorted(by_cat) if c not in CATEGORY_ORDER]:
        recs = by_cat[cat]
        cat_summary[cat] = {
            "n": len(recs),
            "composite": round(sum(r["composite_reward"] for r in recs) / len(recs), 4),
            "2D": _avg(recs, "scores", "pixiv_2d_aesthetic"),
            "face": _avg(recs, "scores", "face_eyes_craft"),
            "hand": _avg(recs, "scores", "hands_anatomy"),
            "adhr": _avg(recs, "scores", "prompt_adherence"),
            "anat": _avg(recs, "defects", "has_anatomy_or_hand_defect"),
            "artf": _avg(recs, "defects", "has_artifacts_or_text"),
            "2.5D": _avg(recs, "defects", "is_25d_or_3d_plastic"),
        }

    summary = {
        "num_prompts": len(existing),
        "num_scored": len(scored),
        "num_blocked": blocked,
        "mean_composite": round(sum(r["composite_reward"] for r in scored) / max(len(scored), 1), 4),
        "by_category": cat_summary,
        "total_tokens": total_tokens,
        "est_cost_usd": round(total_tokens * 0.10 / 1_000_000, 4),
    }
    return {"summary": summary, "per_item": per_item}


def print_score_table(metrics: Dict[str, Any]) -> None:
    sm = metrics["summary"]
    print(f"\n=== STRESS TEST SCORES (mean={sm['mean_composite']:.4f}, scored={sm['num_scored']}/{sm['num_prompts']}, ~${sm['est_cost_usd']:.4f}) ===")
    hdr = f"{'Category':20s} | {'n':>2s} | {'Comp':>6s} | {'2D':>5s} | {'Face':>5s} | {'Hand':>5s} | {'Adhr':>5s} | {'Anat↓':>5s} | {'Artf↓':>5s} | {'2.5D↓':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for cat, v in sm["by_category"].items():
        print(
            f"{cat:20s} | {v['n']:2d} | {v['composite']:6.4f} | "
            f"{v['2D']:5.3f} | {v['face']:5.3f} | {v['hand']:5.3f} | {v['adhr']:5.3f} | "
            f"{v['anat']:5.3f} | {v['artf']:5.3f} | {v['2.5D']:5.3f}"
        )
    ranked = sorted(
        ((pid, r) for pid, r in metrics["per_item"].items() if not r.get("blocked")),
        key=lambda kv: kv[1]["composite_reward"],
    )
    if ranked:
        print("Worst 5:", "  ".join(f"{k}({r['label'][:14]}:{r['composite_reward']:.3f})" for k, r in ranked[:5]))
        print("Best  5:", "  ".join(f"{k}({r['label'][:14]}:{r['composite_reward']:.3f})" for k, r in reversed(ranked[-5:])))


def _resolve_checkpoint(ckpt_arg: Optional[str], hf_url: str, local_fallback: Path) -> Path:
    if ckpt_arg:
        p = Path(ckpt_arg)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p
    drive_p = Path(DEFAULT_DRIVE_CKPT)
    if drive_p.exists() and drive_p.stat().st_size > 1_000_000_000:
        print(f"[Stress] Using local Drive checkpoint: {drive_p}", flush=True)
        return drive_p
    from eval.bench_civitai_rivals import download_checkpoint

    print(f"[Stress] Drive checkpoint not found; downloading from {hf_url} ...", flush=True)
    download_checkpoint(hf_url, local_fallback)
    return local_fallback


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 32-prompt stress test on Anima-Gem-2.9B v2.")
    parser.add_argument("--prompts", default=str(ROOT / "eval" / "prompts_stress_32.json"))
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--ckpt", default=None, help="Path to single-file .safetensors (auto: Drive v2 -> HF download)")
    parser.add_argument("--hf-url", default=DEFAULT_HF_URL)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--model-hash", default=DEFAULT_MODEL_HASH)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--sampler", choices=("euler", "euler_a", "dpmpp_2m_sde"), default="euler")
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE)
    parser.add_argument("--categories", nargs="+", default=None, choices=CATEGORY_ORDER, help="Subset of categories to run")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of prompts")
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto (6 on >=70GB, 4 on >=24GB, 2 otherwise)")
    parser.add_argument("--score", action="store_true", help="Also score all images with gemini-decision-2")
    parser.add_argument("--score-only", action="store_true", help="Skip generation; score & rebuild sheets")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-db", default="/tmp/stress_decision_cache.sqlite")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing PNGs")
    args = parser.parse_args()

    prompts: List[Dict[str, Any]] = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    if args.categories:
        wanted = set(args.categories)
        prompts = [p for p in prompts if p["category"] in wanted]
    if args.limit > 0:
        prompts = prompts[: args.limit]
    if not prompts:
        raise ValueError("No prompts selected.")

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    sheets_dir = out_dir / "sheets"
    img_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    pending = [p for p in prompts if args.overwrite or not (img_dir / f"{p['id']}.png").exists()]

    if not args.score_only and pending:
        import torch
        from PIL.PngImagePlugin import PngInfo
        from eval.ab_silv_la2b_verify import _set_scheduler
        from train.common_anima import load_anima_pipeline

        vram_gb = 16.0
        dtype = torch.bfloat16
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024 ** 3)
            if props.major < 8:
                print(f"[Warn] GPU {props.name} (sm_{props.major}{props.minor}) lacks native BF16; using float16.", flush=True)
                dtype = torch.float16
            print(f"[Stress] GPU: {props.name} ({vram_gb:.1f} GB VRAM, dtype={dtype})", flush=True)
        bs = args.batch_size if args.batch_size > 0 else (6 if vram_gb >= 70.0 else (4 if vram_gb >= 22.0 else 1))

        ckpt_path = _resolve_checkpoint(args.ckpt, args.hf_url, Path(DEFAULT_LOCAL_CKPT))
        pipe = load_anima_pipeline(
            model_id=BASE_MODEL_ID,
            comfy_ckpt=str(ckpt_path),
            dtype=dtype,
            device="cuda",
        )
        sched_label = _set_scheduler(pipe, dict(pipe.scheduler.config), args.sampler)
        print(f"[Stress] Generating {len(pending)}/{len(prompts)} images | {sched_label} | steps={args.steps} | cfg={args.cfg} | bs={bs}", flush=True)

        buckets: Dict[tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
        for it in pending:
            buckets[(int(it["width"]), int(it["height"]))].append(it)

        done = len(prompts) - len(pending)
        for (w, h), bucket in buckets.items():
            for start in range(0, len(bucket), bs):
                chunk = bucket[start : start + bs]
                gens = [torch.Generator(device="cuda").manual_seed(int(it["seed"])) for it in chunk]
                tb = time.time()
                out = pipe(
                    prompt=[it["prompt"] for it in chunk],
                    negative_prompt=[args.negative_prompt] * len(chunk),
                    width=w,
                    height=h,
                    num_inference_steps=args.steps,
                    guidance_scale=args.cfg,
                    generator=gens,
                )
                for it, img in zip(chunk, out.images):
                    info = PngInfo()
                    info.add_text(
                        "parameters",
                        build_a1111_parameters(
                            it["prompt"], args.negative_prompt, args.steps, args.sampler,
                            args.cfg, int(it["seed"]), w, h, args.model_name, args.model_hash,
                        ),
                    )
                    img.save(img_dir / f"{it['id']}.png", pnginfo=info)
                done += len(chunk)
                dt = time.time() - tb
                print(f"  [{done:2d}/{len(prompts)}] {','.join(it['id'] for it in chunk)} {w}x{h} in {dt:.1f}s ({dt/len(chunk):.1f}s/img)", flush=True)

        del pipe
        torch.cuda.empty_cache()
    elif not args.score_only:
        print(f"[Stress] All {len(prompts)} images already exist in {img_dir} — skipping generation.", flush=True)

    scores_map: Optional[Dict[str, Dict[str, Any]]] = None
    if args.score or args.score_only:
        if not os.environ.get("GEMINI_API_KEY", "").strip():
            print("[Stress] --score skipped: GEMINI_API_KEY is not set.", flush=True)
        else:
            from reward.decision_reward import DecisionRewardEngine

            engine = DecisionRewardEngine(cache_path=Path(args.cache_db))
            try:
                metrics = score_stress_images(engine, prompts, img_dir, workers=args.workers)
                (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                scores_map = metrics["per_item"]
                print_score_table(metrics)
            finally:
                engine.close()

    written = build_contact_sheets(prompts, img_dir, sheets_dir, scores=scores_map)
    print(f"\n[Stress] Built {len(written)} sheet(s) -> {out_dir / 'overview_grid.jpg'} & {sheets_dir}", flush=True)
    print(f"=== STRESS TEST DONE in {(time.time() - t0) / 60.0:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
