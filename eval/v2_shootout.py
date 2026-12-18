"""Final v2 shootout: purelora350_final vs purelora150_ep3 vs exact 50/50 weight-space soup.

Modes (`--mode`):
  - `h2h`:      100% CPU, zero torch/diffusers/peft import (~1 min, ~$0.025).
                Runs blind position-debiased head-to-head `pure350_final` vs `pure150_ep3`
                on all 48 already-generated images (`civitai_24` + `knowledge_24`).
  - `lizardon`: Single-load GPU pass (~3–4 min on A100):
                Computes exact FP32 deltas + cosine similarity, generates `prompts_lizardon_4.json`
                (4 PNGs + 1792x2304 2x2 grid, Seed: 1, tiny negative) for `pure150_ep3`,
                `pure350_final`, and `soup50` (and runs `h2h` if missing & key present).
  - `gpu`:      Full single-load A100 shootout (~18–20 min on A100 80GB):
                1) Runs `h2h` (`pure350_final` vs `pure150_ep3`, skipped if already saved).
                2) Computes exact FP32 weight-space deltas `d_ep3`, `d_p350` + cosine forensics.
                3) Generates `prompts_lizardon_4.json` (4 PNGs + 2x2 grid) for each model.
                4) Generates `soup50` (`W_base + w_ep3 * d_ep3 + w_p350 * d_p350`) on
                   `civitai_24` (24) and `knowledge_24` (24, skip with `--skip-soup-kn`).
                5) Optionally exports verified 928-key ComfyUI/Forge `.safetensors` (`--export-soup`).
                6) Scores `soup50` against Nova v7 / Silv+la2b / GEM v1 + direct 48-img H2H
                   vs `pure150_ep3` and vs `pure350_final`.

Notes:
  - Always merges LoRA deltas in weight space (`w1 * (B1@A1) + w2 * (B2@A2)`), never averaging
    `A` and `B` independently (which introduces spurious cross-terms).
  - Uses local `/tmp` SQLite cache and `/tmp` symlinks (safe on Google Drive FUSE).
  - 100% resumable per image, per metrics JSON, and per H2H JSON.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIZARDON_NEGATIVE = "worst quality, low quality, score_1"
DECISIVE_THR = 0.05
_BLOCK_IDX_RE = re.compile(r"transformer_blocks\.(\d+)\.")


def _soup_tag(w_ep3: float, w_p350: float) -> str:
    if abs(w_ep3 - 0.5) < 1e-6 and abs(w_p350 - 0.5) < 1e-6:
        return "soup50"
    return f"soup_{int(round(w_ep3 * 100))}_{int(round(w_p350 * 100))}"


def _resolve_adapter_dir(ckpt_dir: Path) -> Path:
    sub = ckpt_dir / "transformer_lora"
    return sub if sub.exists() else ckpt_dir


def _all_images_exist(img_dir: Path, prompts: Sequence[Dict[str, Any]]) -> bool:
    return all((img_dir / f"{p['id']}.png").exists() for p in prompts)


def _summarize_h2h_suite(
    per_item: Dict[str, Dict[str, Any]],
    a_name: str,
    b_name: str,
    decisive_thr: float = DECISIVE_THR,
) -> Dict[str, Any]:
    items = list(per_item.values())
    n = len(items)
    if n == 0:
        return {
            "n": 0,
            f"{a_name}_wins": 0,
            f"{b_name}_wins": 0,
            "ties_exact": 0,
            "decisive_W_T_L": [0, 0, 0],
            "mean_margin": 0.0,
            "sub": {},
            "by_category": {},
        }
    margins = [x["margin"] for x in items]
    a_wins = sum(1 for m in margins if m > 0.0)
    b_wins = sum(1 for m in margins if m < 0.0)
    ties_exact = n - a_wins - b_wins
    dw = sum(1 for m in margins if m > decisive_thr)
    dl = sum(1 for m in margins if m < -decisive_thr)
    dt = n - dw - dl

    sub_out: Dict[str, Dict[str, Any]] = {}
    for axis in ("overall_winner", "anatomy_winner", "aesthetic_2d_winner"):
        am = [
            x["sub"][axis]["p_a"] - x["sub"][axis]["p_b"]
            for x in items
            if axis in x.get("sub", {})
        ]
        if am:
            sub_out[axis] = {
                "wins": sum(1 for m in am if m > 0.0),
                "decisive_W_T_L": [
                    sum(1 for m in am if m > decisive_thr),
                    sum(1 for m in am if -decisive_thr <= m <= decisive_thr),
                    sum(1 for m in am if m < -decisive_thr),
                ],
                "margin": round(sum(am) / len(am), 4),
            }

    by_cat_vals: Dict[str, List[float]] = defaultdict(list)
    for x in items:
        by_cat_vals[x["category"]].append(x["margin"])
    by_cat = {
        cat: {
            "n": len(vals),
            "wins": sum(1 for m in vals if m > 0.0),
            "margin": round(sum(vals) / len(vals), 4),
        }
        for cat, vals in sorted(by_cat_vals.items())
    }

    return {
        "n": n,
        f"{a_name}_wins": a_wins,
        f"{b_name}_wins": b_wins,
        "ties_exact": ties_exact,
        "decisive_W_T_L": [dw, dt, dl],
        "mean_margin": round(sum(margins) / n, 4),
        "sub": sub_out,
        "by_category": by_cat,
    }


def run_h2h_48(
    engine: Any,
    a_name: str,
    b_name: str,
    suites: Dict[str, Tuple[Path, Path, Path]],
    out_json: Path,
    workers: int = 8,
    force: bool = False,
) -> Dict[str, Any]:
    """Run blind position-debiased pairwise A vs B across named suites.

    `suites[name] = (prompts_json, a_img_dir, b_img_dir)`.
    """
    if not force and out_json.exists():
        try:
            existing = json.loads(out_json.read_text(encoding="utf-8"))
            ok = all(
                s in existing
                and existing[s].get("summary", {}).get("n", 0)
                == len(json.loads(suites[s][0].read_text(encoding="utf-8")))
                for s in suites
            )
            if ok:
                print(f"[H2H] Using existing {out_json}", flush=True)
                _print_h2h_report(existing, list(suites.keys()))
                return existing
        except Exception:
            pass

    for sname, (p_path, a_dir, b_dir) in suites.items():
        prompts = json.loads(p_path.read_text(encoding="utf-8"))
        miss_a = [p["id"] for p in prompts if not (a_dir / f"{p['id']}.png").exists()]
        miss_b = [p["id"] for p in prompts if not (b_dir / f"{p['id']}.png").exists()]
        if miss_a:
            raise FileNotFoundError(f"[H2H {a_name} vs {b_name}] {sname} missing A ({a_name}) in {a_dir}: {miss_a[:5]}")
        if miss_b:
            raise FileNotFoundError(f"[H2H {a_name} vs {b_name}] {sname} missing B ({b_name}) in {b_dir}: {miss_b[:5]}")

    print(f"\n=== H2H: {a_name} (A) vs {b_name} (B) | workers={workers} ===", flush=True)
    t0 = time.time()
    result: Dict[str, Any] = {"a_name": a_name, "b_name": b_name}
    all_per_item: Dict[str, Dict[str, Any]] = {}
    total_tokens = 0
    total_errors = 0

    for sname, (p_path, a_dir, b_dir) in suites.items():
        prompts = json.loads(p_path.read_text(encoding="utf-8"))
        per_item: Dict[str, Dict[str, Any]] = {}

        def _score_one(item: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
            pid = item["id"]
            try:
                pw = engine.compare_pair(
                    a_dir / f"{pid}.png",
                    b_dir / f"{pid}.png",
                    item["prompt"],
                    debiased_swap=True,
                )
                return (
                    pid,
                    {
                        "category": item["category"],
                        "margin": pw.margin,
                        "p_a": pw.p_a_wins,
                        "p_tie": pw.p_tie,
                        "p_b": pw.p_b_wins,
                        "sub": pw.sub_winners,
                        "tokens": pw.input_tokens,
                    },
                    None,
                )
            except Exception as exc:
                return pid, None, str(exc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_score_one, it) for it in prompts]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                pid, rec, err = fut.result()
                done += 1
                if err is not None or rec is None:
                    total_errors += 1
                    print(f"  [{sname} {done:2d}/{len(prompts)}] {pid} ERROR: {err}", flush=True)
                else:
                    per_item[pid] = rec
                    total_tokens += int(rec["tokens"])
                    if done % 8 == 0 or done == len(prompts):
                        print(f"  [{sname} {done:2d}/{len(prompts)}] {pid} margin={rec['margin']:+.3f}", flush=True)

        ordered = {k: per_item[k] for k in sorted(per_item)}
        summary = _summarize_h2h_suite(ordered, a_name, b_name)
        result[sname] = {"summary": summary, "per_item": ordered}
        for k, v in ordered.items():
            all_per_item[f"{sname}:{k}"] = v

    result["combined"] = _summarize_h2h_suite(all_per_item, a_name, b_name)
    result["total_tokens"] = total_tokens
    result["errors"] = total_errors
    result["est_cost_usd"] = round(total_tokens * 0.10 / 1_000_000, 4)
    result["elapsed_sec"] = round(time.time() - t0, 1)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _print_h2h_report(result, list(suites.keys()))
    print(f"[H2H] Saved -> {out_json} ({result['elapsed_sec']}s, ~${result['est_cost_usd']:.4f})", flush=True)
    return result


def _print_h2h_report(res: Dict[str, Any], suite_names: Sequence[str]) -> None:
    a, b = res["a_name"], res["b_name"]
    for sname in list(suite_names) + ["combined"]:
        sm = res["combined"] if sname == "combined" else res[sname]["summary"]
        dw, dt, dl = sm["decisive_W_T_L"]
        sub = sm.get("sub", {})
        an = sub.get("anatomy_winner", {})
        d2 = sub.get("aesthetic_2d_winner", {})
        print(
            f"  {sname:13s} | {a} {sm[f'{a}_wins']:2d}/{sm['n']} (dec {dw}W/{dt}T/{dl}L) "
            f"margin={sm['mean_margin']:+.4f} | "
            f"anat {an.get('wins', 0):2d}/{sm['n']} ({an.get('margin', 0.0):+.4f}) | "
            f"2D {d2.get('wins', 0):2d}/{sm['n']} ({d2.get('margin', 0.0):+.4f})",
            flush=True,
        )
        if sname != "combined" and sm.get("by_category"):
            cats = "  ".join(
                f"{c[:8]}:{v['wins']}/{v['n']}({v['margin']:+.3f})"
                for c, v in sm["by_category"].items()
            )
            print(f"    cats: {cats}", flush=True)
            items = list(res[sname].get("per_item", {}).items())
            top_w = sorted((x for x in items if x[1]["margin"] > DECISIVE_THR), key=lambda x: -x[1]["margin"])[:5]
            top_l = sorted((x for x in items if x[1]["margin"] < -DECISIVE_THR), key=lambda x: x[1]["margin"])[:5]
            if top_w:
                print("    top+: " + "  ".join(f"{k}({v['margin']:+.2f})" for k, v in top_w), flush=True)
            if top_l:
                print("    top-: " + "  ".join(f"{k}({v['margin']:+.2f})" for k, v in top_l), flush=True)


def save_grid_2x2(img_dir: Path, prompts: Sequence[Dict[str, Any]], out_path: Path) -> Path:
    """Stitch the 4 Lizardon prompts into an exact 2x2 grid (1792x2304)."""
    from PIL import Image

    if len(prompts) != 4:
        raise ValueError(f"Expected 4 prompts for 2x2 grid, got {len(prompts)}")
    tiles = [Image.open(img_dir / f"{p['id']}.png").convert("RGB") for p in prompts]
    w, h = tiles[0].size
    grid = Image.new("RGB", (w * 2, h * 2))
    coords = [(0, 0), (w, 0), (0, h), (w, h)]
    for tile, (x, y) in zip(tiles, coords):
        if tile.size != (w, h):
            tile = tile.resize((w, h), Image.Resampling.LANCZOS)
        grid.paste(tile, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)
    return out_path


def _delta_group(name: str, late_blocks_start: int = 30) -> str:
    if ".attn2.to_v." in name:
        m = _BLOCK_IDX_RE.search(name)
        if m and int(m.group(1)) >= late_blocks_start:
            return "late_cv"
        return "attn"
    if ".attn1." in name or ".attn2." in name:
        return "attn"
    if ".mlp." in name or ".ff." in name:
        return "mlp"
    return "other"


def compute_delta_forensics(
    d_a: Dict[str, Any],
    d_b: Dict[str, Any],
    base_sd: Dict[str, Any],
    w_a: float,
    w_b: float,
    label_a: str = "ep3",
    label_b: str = "p350",
) -> Dict[str, Any]:
    """Compute cosine similarity & relative L2 norms between two FP32 CPU weight deltas."""
    import math
    import torch

    keys = sorted(set(d_a) | set(d_b))
    buckets: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {"dot": 0.0, "na2": 0.0, "nb2": 0.0, "ns2": 0.0, "nbase2": 0.0, "count": 0.0}
    )
    with torch.no_grad():
        for k in keys:
            grp = _delta_group(k)
            a = d_a.get(k)
            b = d_b.get(k)
            af = a.float() if a is not None else torch.zeros_like(b, dtype=torch.float32)
            bf = b.float() if b is not None else torch.zeros_like(a, dtype=torch.float32)
            sf = w_a * af + w_b * bf
            dot = float((af * bf).sum().item())
            na2 = float((af * af).sum().item())
            nb2 = float((bf * bf).sum().item())
            ns2 = float((sf * sf).sum().item())
            nbase2 = float((base_sd[k].float() ** 2).sum().item()) if k in base_sd else 0.0
            for g in ("all", grp):
                st = buckets[g]
                st["dot"] += dot
                st["na2"] += na2
                st["nb2"] += nb2
                st["ns2"] += ns2
                st["nbase2"] += nbase2
                st["count"] += 1.0

    report: Dict[str, Any] = {
        "label_a": label_a,
        "label_b": label_b,
        "w_a": w_a,
        "w_b": w_b,
        "num_tensors": len(keys),
        "groups": {},
    }
    for g, st in sorted(buckets.items()):
        na = math.sqrt(max(st["na2"], 0.0))
        nb = math.sqrt(max(st["nb2"], 0.0))
        ns = math.sqrt(max(st["ns2"], 0.0))
        nbase = math.sqrt(max(st["nbase2"], 0.0))
        cos = st["dot"] / (na * nb) if (na > 0 and nb > 0) else 0.0
        report["groups"][g] = {
            "count": int(st["count"]),
            "cos": round(cos, 5),
            f"rel_l2_{label_a}": round(na / nbase, 6) if nbase > 0 else 0.0,
            f"rel_l2_{label_b}": round(nb / nbase, 6) if nbase > 0 else 0.0,
            "rel_l2_soup": round(ns / nbase, 6) if nbase > 0 else 0.0,
            "soup_over_b": round(ns / nb, 4) if nb > 0 else 0.0,
        }
    return report


def apply_weighted_deltas(
    transformer: Any,
    base_tf_sd: Dict[str, Any],
    d_a: Dict[str, Any],
    d_b: Dict[str, Any],
    w_a: float,
    w_b: float,
) -> None:
    """Set `transformer` weights to `base + w_a * d_a + w_b * d_b` (computed in FP32, cast to base dtype)."""
    import torch

    with torch.no_grad():
        for name, param in transformer.named_parameters():
            src = base_tf_sd[name]
            da = d_a.get(name) if w_a != 0.0 else None
            db = d_b.get(name) if w_b != 0.0 else None
            if da is None and db is None:
                param.copy_(src.to(device=param.device, dtype=param.dtype))
                continue
            acc = src.to(device=param.device, dtype=torch.float32)
            if da is not None:
                acc = acc + float(w_a) * da.to(device=param.device, dtype=torch.float32)
            if db is not None:
                acc = acc + float(w_b) * db.to(device=param.device, dtype=torch.float32)
            param.copy_(acc.to(dtype=src.dtype))


def export_single_file_verified(
    transformer: Any,
    llm_adapter: Any,
    out_st: Path,
    ref_schema_json: Optional[Path] = None,
) -> Path:
    """Export current merged pipeline weights to a verified 928-key BF16 ComfyUI/Forge safetensors."""
    import torch
    from safetensors.torch import save_file
    from train.convert_to_comfyui import convert_state_dicts_to_comfyui

    comfy_sd = convert_state_dicts_to_comfyui(
        transformer.state_dict(),
        llm_adapter.state_dict(),
        dtype=torch.bfloat16,
    )
    if ref_schema_json is None:
        default_ref = ROOT / "release_v1" / "ref_keys_928.json"
        if default_ref.exists():
            ref_schema_json = default_ref
    if ref_schema_json is not None and ref_schema_json.exists():
        ref = json.loads(ref_schema_json.read_text(encoding="utf-8"))
        got = {k: ["BF16", list(v.shape)] for k, v in comfy_sd.items()}
        if got != ref:
            raise AssertionError(
                f"Exported checkpoint schema mismatch vs {ref_schema_json}: "
                f"missing={len(set(ref) - set(got))}, extra={len(set(got) - set(ref))}"
            )
        print(f"[Export] Verified all {len(ref)} keys, shapes, and BF16 dtypes vs {ref_schema_json.name}", flush=True)

    # Write locally then move to Drive to avoid partial files on FUSE disconnect
    out_st.parent.mkdir(parents=True, exist_ok=True)
    tmp_st = Path("/tmp") / out_st.name
    if tmp_st.exists():
        tmp_st.unlink()
    save_file(comfy_sd, str(tmp_st), metadata={"format": "pt"})
    shutil.move(str(tmp_st), str(out_st))
    print(f"[Export] Saved {out_st} ({out_st.stat().st_size:,} bytes)", flush=True)
    return out_st


def main() -> None:
    parser = argparse.ArgumentParser(description="Final v2 shootout: H2H + Lizardon-4 + 50/50 weight-space soup.")
    parser.add_argument("--mode", choices=("h2h", "lizardon", "gpu"), default="h2h")
    parser.add_argument("--drive-root", default="/content/drive/MyDrive/anima_waifu_breakthrough")
    parser.add_argument("--v2-dir", default=None, help="Default <drive-root>/v2_run")
    parser.add_argument("--out-dir", default=None, help="Default <v2-dir>/v2_shootout")
    parser.add_argument("--silvermoon-ckpt", default="/content/rivals_v2/SilvermoonMix-Anima29B-Evolved-V2.3.safetensors")
    parser.add_argument("--llm-adapter-pt", default=None, help="Default <drive-root>/eval/silv_la2b_verify/la2b_0.75_adapter.pt")
    parser.add_argument("--ep3-ckpt", default=None, help="Default <v2-dir>/ckpt_stage2_purelora/final")
    parser.add_argument("--p350-ckpt", default=None, help="Default <v2-dir>/ckpt_stage2_nft_purelora350/final")
    parser.add_argument("--w-ep3", type=float, default=0.5, help="Weight for pure150_ep3 delta in soup")
    parser.add_argument("--w-p350", type=float, default=0.5, help="Weight for pure350_final delta in soup")
    parser.add_argument("--steps", type=int, default=28, help="Eval steps for civitai_24 / knowledge_24")
    parser.add_argument("--guidance-scale", type=float, default=4.5)
    parser.add_argument("--lizardon-steps", type=int, default=28, help="Steps for prompts_lizardon_4.json (matches v1.1 recommended 28)")
    parser.add_argument("--lizardon-cfg", type=float, default=4.5)
    parser.add_argument(
        "--lizardon-models",
        nargs="+",
        default=["pure150_ep3", "pure350_final", "soup"],
        choices=("silv_la2b", "pure150_ep3", "pure350_final", "soup"),
    )
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto (6 on >=70GB, 4 otherwise)")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent Decision-2 API workers")
    parser.add_argument("--cache-db", default="/tmp/v2_shootout_decision_cache.sqlite")
    parser.add_argument("--skip-soup-kn", action="store_true", help="Skip knowledge_24 for soup in gpu mode")
    parser.add_argument("--no-score", action="store_true", help="Skip Decision-2 scoring in lizardon/gpu mode")
    parser.add_argument("--export-soup", action="store_true", help="Export verified 928-key soup .safetensors")
    parser.add_argument("--force-h2h", action="store_true", help="Re-run existing H2H JSONs")
    parser.add_argument("--unassign-when-done", action="store_true")
    args = parser.parse_args()

    drive_root = Path(args.drive_root)
    v2_dir = Path(args.v2_dir) if args.v2_dir else (drive_root / "v2_run")
    out_dir = Path(args.out_dir) if args.out_dir else (v2_dir / "v2_shootout")
    out_dir.mkdir(parents=True, exist_ok=True)

    soup_name = _soup_tag(args.w_ep3, args.w_p350)
    prompts_civ = ROOT / "eval" / "prompts_civitai_anima_24.json"
    prompts_kn = ROOT / "eval" / "prompts_anima_knowledge.json"
    prompts_liz = ROOT / "eval" / "prompts_lizardon_4.json"

    ep3_civ_imgs = v2_dir / "v2_quick_ab" / "purelora_ep3_civ24" / "images"
    ep3_kn_imgs = v2_dir / "v2_quick_ab" / "purelora_ep3_knowledge24" / "images"
    p350_civ_imgs = v2_dir / "eval" / "v2_purelora350_final_civ24" / "images"
    p350_kn_imgs = v2_dir / "eval" / "v2_purelora350_final_knowledge24" / "images"

    cache_db = Path(args.cache_db)
    cache_db.parent.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "shootout_summary.json"
    summary: Dict[str, Any] = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    def _save_summary() -> None:
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    has_key = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    if args.mode == "h2h" and not has_key:
        raise RuntimeError("GEMINI_API_KEY env var is required for --mode h2h.")
    if args.mode == "gpu" and not args.no_score and not has_key:
        raise RuntimeError("GEMINI_API_KEY env var is required for --mode gpu (or pass --no-score).")

    t_all = time.time()

    # ---------------- 1. DIRECT 48-IMG H2H: pure350_final vs pure150_ep3 ----------------
    if args.mode == "h2h" or (has_key and not args.no_score):
        from reward.decision_reward import DecisionRewardEngine

        engine = DecisionRewardEngine(cache_path=cache_db)
        try:
            h2h_res = run_h2h_48(
                engine=engine,
                a_name="p350",
                b_name="ep3",
                suites={
                    "civitai_24": (prompts_civ, p350_civ_imgs, ep3_civ_imgs),
                    "knowledge_24": (prompts_kn, p350_kn_imgs, ep3_kn_imgs),
                },
                out_json=out_dir / "h2h_p350_vs_ep3.json",
                workers=args.workers,
                force=args.force_h2h,
            )
            summary["h2h_p350_vs_ep3"] = {
                "civitai_24": h2h_res["civitai_24"]["summary"],
                "knowledge_24": h2h_res["knowledge_24"]["summary"],
                "combined": h2h_res["combined"],
                "est_cost_usd": h2h_res["est_cost_usd"],
            }
            _save_summary()
        finally:
            engine.close()

    if args.mode == "h2h":
        print(f"\n=== H2H COMPLETE in {time.time() - t_all:.1f}s ===", flush=True)
        return

    # ---------------- 2. GPU SINGLE-LOAD: DELTAS + LIZARDON-4 + SOUP ----------------
    liz_prompts = json.loads(prompts_liz.read_text(encoding="utf-8"))
    liz_weight_map = {
        "silv_la2b": ("silv_la2b", 0.0, 0.0),
        "pure150_ep3": ("pure150_ep3", 1.0, 0.0),
        "pure350_final": ("pure350_final", 0.0, 1.0),
        "soup": (soup_name, args.w_ep3, args.w_p350),
    }
    soup_civ_dir = out_dir / f"{soup_name}_civ24"
    soup_kn_dir = out_dir / f"{soup_name}_knowledge24"
    export_st = v2_dir / f"export_v2_{soup_name}" / f"Anima-Gem-2.9B-v2-{soup_name}.safetensors"
    civ_list = json.loads(prompts_civ.read_text(encoding="utf-8")) if args.mode == "gpu" else []
    kn_list = json.loads(prompts_kn.read_text(encoding="utf-8")) if (args.mode == "gpu" and not args.skip_soup_kn) else []

    need_any_liz = any(
        not _all_images_exist(out_dir / "lizardon_4" / liz_weight_map[k][0] / "images", liz_prompts)
        for k in args.lizardon_models
    )
    need_civ = args.mode == "gpu" and not _all_images_exist(soup_civ_dir / "images", civ_list)
    need_kn = args.mode == "gpu" and (not args.skip_soup_kn) and not _all_images_exist(soup_kn_dir / "images", kn_list)
    need_export = args.export_soup and not export_st.exists()
    need_forensics = "delta_forensics" not in summary
    need_gpu = need_any_liz or need_civ or need_kn or need_export or need_forensics

    from eval.ab_v2_quick import _score_with_two_anchors

    if need_gpu:
        import torch
        from eval.ab_v2_quick import _compute_merged_delta_fp32
        from eval.run_eval import DEFAULT_NEGATIVE, generate_images_with_pipeline
        from train.common_anima import load_anima_pipeline
        from train.run_v2 import BASE_MODEL_ID, detect_gpu_vram_gb, ensure_silvermoon

        la_pt = Path(args.llm_adapter_pt) if args.llm_adapter_pt else (
            drive_root / "eval" / "silv_la2b_verify" / "la2b_0.75_adapter.pt"
        )
        ep3_ckpt = _resolve_adapter_dir(Path(args.ep3_ckpt) if args.ep3_ckpt else (v2_dir / "ckpt_stage2_purelora" / "final"))
        p350_ckpt = _resolve_adapter_dir(Path(args.p350_ckpt) if args.p350_ckpt else (v2_dir / "ckpt_stage2_nft_purelora350" / "final"))
        for p in (la_pt, ep3_ckpt, p350_ckpt):
            if not p.exists():
                raise FileNotFoundError(f"Missing required artifact: {p}")

        vram_gb = detect_gpu_vram_gb()
        eval_bs = args.batch_size if args.batch_size > 0 else (6 if vram_gb >= 70.0 else 4)
        print(
            f"[shootout] mode={args.mode} | soup={soup_name} ({args.w_ep3:.2f}*ep3 + {args.w_p350:.2f}*p350) | eval_bs={eval_bs}",
            flush=True,
        )

        silvermoon = ensure_silvermoon(Path(args.silvermoon_ckpt))
        print("\n=== Loading Anima-2.9B pipeline ONCE (SilvermoonMix V2.3 + la2b_0.75) ===", flush=True)
        pipe = load_anima_pipeline(
            model_id=BASE_MODEL_ID,
            comfy_ckpt=str(silvermoon),
            llm_adapter_pt=str(la_pt),
            dtype=torch.bfloat16,
            device="cuda",
        )
        base_tf_sd = {k: v.detach().cpu().clone() for k, v in pipe.transformer.state_dict().items()}
        la_checksum = float(next(iter(pipe.llm_adapter.parameters())).detach().float().sum().item())
        print(f"[shootout] Cached {len(base_tf_sd)} base tensors on CPU (la2b_0.75 checksum={la_checksum:.4f}).", flush=True)

        def _check_la() -> None:
            cur = float(next(iter(pipe.llm_adapter.parameters())).detach().float().sum().item())
            if abs(cur - la_checksum) > 1e-2:
                raise AssertionError(f"llm_adapter drifted unexpectedly: {la_checksum:.4f} -> {cur:.4f}")

        d_ep3 = _compute_merged_delta_fp32(pipe, base_tf_sd, ep3_ckpt)
        d_p350 = _compute_merged_delta_fp32(pipe, base_tf_sd, p350_ckpt)
        forensics = compute_delta_forensics(d_ep3, d_p350, base_tf_sd, args.w_ep3, args.w_p350)
        print("\n=== Delta Cosine & Norm Forensics ===", flush=True)
        print(json.dumps(forensics, indent=2), flush=True)
        summary["delta_forensics"] = forensics
        _save_summary()

        # ---------------- 3. LIZARDON-4 (Seed: 1, tiny negative) ----------------
        print(
            f"\n=== Lizardon-4 (steps={args.lizardon_steps}, cfg={args.lizardon_cfg}, neg='{LIZARDON_NEGATIVE}') ===",
            flush=True,
        )
        for mkey in args.lizardon_models:
            mname, wa, wb = liz_weight_map[mkey]
            img_dir = out_dir / "lizardon_4" / mname / "images"
            if not _all_images_exist(img_dir, liz_prompts):
                apply_weighted_deltas(pipe.transformer, base_tf_sd, d_ep3, d_p350, wa, wb)
                generate_images_with_pipeline(
                    pipe=pipe,
                    prompts=liz_prompts,
                    out_dir=img_dir,
                    steps=args.lizardon_steps,
                    guidance_scale=args.lizardon_cfg,
                    negative_prompt=LIZARDON_NEGATIVE,
                    batch_size=min(eval_bs, 4),
                    skip_existing=True,
                )
                _check_la()
            else:
                print(f"[Lizardon] {mname} already complete (4/4) — skipping gen.", flush=True)

        # ---------------- 4. SOUP FULL EVAL GENERATION + OPTIONAL EXPORT ----------------
        if need_civ or need_kn or need_export:
            apply_weighted_deltas(pipe.transformer, base_tf_sd, d_ep3, d_p350, args.w_ep3, args.w_p350)
            _check_la()

        if args.mode == "gpu":
            if need_civ:
                t0 = time.time()
                generate_images_with_pipeline(
                    pipe=pipe,
                    prompts=civ_list,
                    out_dir=soup_civ_dir / "images",
                    steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    negative_prompt=DEFAULT_NEGATIVE,
                    batch_size=eval_bs,
                    skip_existing=True,
                )
                print(f"[Gen] {soup_name}_civ24 finished in {time.time() - t0:.1f}s", flush=True)
            else:
                print(f"[Gen] {soup_name}_civ24 already complete (24/24) — skipping.", flush=True)

            if not args.skip_soup_kn:
                if need_kn:
                    t0 = time.time()
                    generate_images_with_pipeline(
                        pipe=pipe,
                        prompts=kn_list,
                        out_dir=soup_kn_dir / "images",
                        steps=args.steps,
                        guidance_scale=args.guidance_scale,
                        negative_prompt=DEFAULT_NEGATIVE,
                        batch_size=eval_bs,
                        skip_existing=True,
                    )
                    print(f"[Gen] {soup_name}_knowledge24 finished in {time.time() - t0:.1f}s", flush=True)
                else:
                    print(f"[Gen] {soup_name}_knowledge24 already complete (24/24) — skipping.", flush=True)

        if need_export:
            export_single_file_verified(pipe.transformer, pipe.llm_adapter, export_st)

        # Free GPU before API scoring
        del pipe, base_tf_sd, d_ep3, d_p350
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print("[shootout] All GPU outputs & forensics already exist — skipping pipeline load.", flush=True)

    # Ensure 2x2 Lizardon grids exist (CPU Pillow only)
    for mkey in args.lizardon_models:
        mname = liz_weight_map[mkey][0]
        mdir = out_dir / "lizardon_4" / mname
        grid_p = mdir / "grid_2x2.png"
        if not grid_p.exists() and _all_images_exist(mdir / "images", liz_prompts):
            save_grid_2x2(mdir / "images", liz_prompts, grid_p)
            print(f"[Lizardon] Saved 2x2 grid -> {grid_p}", flush=True)

    summary["lizardon_4"] = {
        "models": [liz_weight_map[k][0] for k in args.lizardon_models],
        "steps": args.lizardon_steps,
        "cfg": args.lizardon_cfg,
        "negative_prompt": LIZARDON_NEGATIVE,
    }
    if export_st.exists():
        summary[f"{soup_name}_export"] = {
            "path": str(export_st),
            "bytes": export_st.stat().st_size,
        }
    _save_summary()

    # ---------------- 5. SCORE SOUP + DIRECT H2H ----------------
    if args.mode == "gpu" and not args.no_score:
        anchor_nova = drive_root / "eval" / "civitai_24" / "nova_orange_am_v7"
        anchor_silv = drive_root / "eval" / "civitai_24_la2b" / "silvermoon_la2b_0.75"
        anchor_kn_silv = drive_root / "eval" / "silv_la2b_verify" / "knowledge_silv_la2b_0.75"
        anchor_kn_gem = drive_root / "eval" / "knowledge_final_v1"

        civ_sum = _score_with_two_anchors(
            run_name=f"v2s_{soup_name}_civ24",
            prompts_path=prompts_civ,
            run_dir=soup_civ_dir,
            primary_anchor=anchor_nova,
            primary_name="nova",
            secondary_anchor=anchor_silv,
            secondary_name="silv_la2b",
            cache_db=cache_db,
            workers=min(args.workers, 6),
        )
        summary[f"{soup_name}_civ24"] = civ_sum
        _save_summary()

        h2h_suites_ep3 = {"civitai_24": (prompts_civ, soup_civ_dir / "images", ep3_civ_imgs)}
        h2h_suites_p350 = {"civitai_24": (prompts_civ, soup_civ_dir / "images", p350_civ_imgs)}

        if not args.skip_soup_kn:
            kn_sum = _score_with_two_anchors(
                run_name=f"v2s_{soup_name}_knowledge24",
                prompts_path=prompts_kn,
                run_dir=soup_kn_dir,
                primary_anchor=anchor_kn_silv,
                primary_name="silv_la2b",
                secondary_anchor=anchor_kn_gem,
                secondary_name="gem_v1",
                cache_db=cache_db,
                workers=min(args.workers, 6),
            )
            summary[f"{soup_name}_knowledge24"] = kn_sum
            _save_summary()
            h2h_suites_ep3["knowledge_24"] = (prompts_kn, soup_kn_dir / "images", ep3_kn_imgs)
            h2h_suites_p350["knowledge_24"] = (prompts_kn, soup_kn_dir / "images", p350_kn_imgs)

        from reward.decision_reward import DecisionRewardEngine

        engine = DecisionRewardEngine(cache_path=cache_db)
        try:
            r1 = run_h2h_48(
                engine, soup_name, "ep3", h2h_suites_ep3,
                out_dir / f"h2h_{soup_name}_vs_ep3.json",
                workers=args.workers, force=args.force_h2h,
            )
            r2 = run_h2h_48(
                engine, soup_name, "p350", h2h_suites_p350,
                out_dir / f"h2h_{soup_name}_vs_p350.json",
                workers=args.workers, force=args.force_h2h,
            )
            summary[f"h2h_{soup_name}_vs_ep3"] = r1["combined"]
            summary[f"h2h_{soup_name}_vs_p350"] = r2["combined"]
        finally:
            engine.close()

    summary["elapsed_min"] = round((time.time() - t_all) / 60.0, 2)
    _save_summary()
    print(f"\n=== SHOOTOUT COMPLETE in {summary['elapsed_min']:.1f}m ===", flush=True)
    print(f"Summary -> {summary_path}", flush=True)

    if args.unassign_when_done:
        try:
            from google.colab import runtime  # type: ignore

            print("[shootout] Unassigning Colab runtime...", flush=True)
            runtime.unassign()
        except Exception as exc:
            print(f"[shootout] Could not unassign runtime: {exc}", flush=True)


if __name__ == "__main__":
    main()
