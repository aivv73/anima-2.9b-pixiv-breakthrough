"""10-Minute A/B Benchmark: Direct 40->52 Transplant of Anima-Gem-2.9B v3 into Official lylogummy/Anima-3.8B-v1.1.

Mathematical basis (verified from Anima-3.8B-v1.1.safetensors metadata + lilting.ch audit):
  - Official `Anima-3.8B-v1.1.safetensors` (8.81 GB, 1,358 keys) keeps ALL 40 original Anima-2.9B blocks
    UNMODIFIED in slots NON_G2_52 = [0..51] \\ {3,7,11,15,19,23,27,31,35,39,43,47}, while training ONLY
    the 12 inserted G2_52 blocks + the bundled 140h QualityAnchoredSemanticConnectorV2 (against frozen
    native llm_adapter sha256=b1fe0e73...).
  - Our `Anima-Gem-2.9B-v3.safetensors` is a 40-block pure-2D model built on that EXACT same Anima-2.9B base.
  - Transplanting ONLY the 40 non-G2_52 blocks with alpha in {0.00, 0.50, 0.75, 1.00} while keeping ALL 12
    G2_52 blocks, native llm_adapter, and bundled Semantic Connector v2 100% untouched tests whether we get
    instant pure-2D mastery + full Qwen3.5-4B spatial adherence in a single drop-in `anima.3-8B-v2` bundle!
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reward.decision_reward import DecisionRewardEngine
from train.connector_v2_bridge import load_anima38b_package
from train.run_38b_v1 import EVAL_PROMPTS_12, NICHE_ARTISTS_6, make_grid

G2_52 = frozenset((3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47))
NON_G2_52: List[int] = [i for i in range(52) if i not in G2_52]
assert len(NON_G2_52) == 40
MAP_40_TO_52: Dict[int, int] = {i40: i52 for i40, i52 in enumerate(NON_G2_52)}
# Verify against official insertion_positions table:
assert MAP_40_TO_52[0] == 0 and MAP_40_TO_52[2] == 2 and MAP_40_TO_52[3] == 4
assert MAP_40_TO_52[20] == 26 and MAP_40_TO_52[21] == 28 and MAP_40_TO_52[36] == 48 and MAP_40_TO_52[39] == 51

_BLK_RE = re.compile(r"^(?:model\.diffusion_model\.|diffusion_model\.|net\.)?blocks\.(\d+)\.(.+)$")


def build_v3_mapped_52_blocks(v3_ckpt: Path) -> Dict[str, torch.Tensor]:
    """Read Anima-Gem-2.9B-v3 40 blocks and remap keys to bare `blocks.{i52}.{suffix}` on CPU."""
    v3_sd = load_file(str(v3_ckpt), device="cpu")
    mapped: Dict[str, torch.Tensor] = {}
    for k, v in v3_sd.items():
        m = _BLK_RE.match(k)
        if not m:
            continue
        i40 = int(m.group(1))
        suffix = m.group(2)
        i52 = MAP_40_TO_52[i40]
        mapped[f"blocks.{i52}.{suffix}"] = v
    assert len(mapped) == 800, f"Expected 800 remapped 40-block tensors, got {len(mapped)}"
    return mapped


def main() -> None:
    t0_all = time.time()
    comfy_dir = Path("/content/ComfyUI")
    out_dir = Path("/content/drive/MyDrive/anima_waifu_breakthrough/v38b_v11_transplant")
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_bench_imgs = Path("/content/drive/MyDrive/anima_waifu_breakthrough/v3_run/bench_q35_4way/images")

    print("=== Downloading Official Anima-3.8B-v1.1, Anima-Gem-2.9B-v3, TEs & VAE from HF ===", flush=True)
    v11_path = Path(hf_hub_download("lylogummy/Anima-3.8B", "difussion_models/Anima-3.8B-v1.1.safetensors"))
    v3_path = Path(hf_hub_download("zamay/Anima-Gem-2.9B", "Anima-Gem-2.9B-v3.safetensors"))
    te06_path = Path(hf_hub_download("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors"))
    te4b_path = Path(hf_hub_download("lylogummy/Anima-3.8B", "text_encoders/qwen35_4b.safetensors"))
    vae_path = Path(hf_hub_download("circlestone-labs/Anima", "split_files/vae/qwen_image_vae.safetensors"))

    dm_dir = comfy_dir / "models" / "diffusion_models"
    te_dir = comfy_dir / "models" / "text_encoders"
    vae_dir = comfy_dir / "models" / "vae"
    for d in (dm_dir, te_dir, vae_dir):
        d.mkdir(parents=True, exist_ok=True)

    def _link(src: Path, dst: Path):
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src)

    _link(v11_path, dm_dir / "Anima-3.8B-v1.1.safetensors")
    _link(te06_path, te_dir / "qwen_3_06b_base.safetensors")
    _link(te4b_path, te_dir / "qwen35_4b.safetensors")
    _link(vae_path, vae_dir / "qwen_image_vae.safetensors")

    # Remap Anima-Gem-2.9B v3 40 blocks -> 52-layer non-G2 slots
    v3_blocks_52 = build_v3_mapped_52_blocks(v3_path)
    print(f"Remapped {len(v3_blocks_52)} Anima-Gem-2.9B-v3 tensors -> 40 non-G2_52 slots.", flush=True)

    os.chdir(comfy_dir)
    pkg = load_anima38b_package(comfy_dir)
    import comfy.model_management as mm
    import nodes

    v2_mod = sys.modules[f"{pkg.__name__}.v2"]
    prompt_mod = sys.modules[f"{pkg.__name__}.prompt"]
    runtime_mod = sys.modules[f"{pkg.__name__}.semantic_v2_runtime"]
    AnimaQwen35Loader = pkg.NODE_CLASS_MAPPINGS["AnimaQwen35Loader"]

    # Load official bundled Anima-3.8B-v1.1 ONCE (disable_dynamic=True so in-place weight swaps are 100% live!)
    model = v2_mod.load_bundled_v2_model(str(dm_dir / "Anima-3.8B-v1.1.safetensors"), disable_dynamic=True)
    clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
    clip4b = AnimaQwen35Loader().load_clip("qwen35_4b.safetensors")[0]
    vae = nodes.VAELoader().load_vae("qwen_image_vae.safetensors")[0]

    dm = model.model.diffusion_model
    na = dm.llm_adapter
    conn = dm.anima_v2_connector

    # Snapshot original v1.1 non-G2_52 block weights on CPU for exact FP32 blending & rel_l2 audit
    orig_40_cpu: Dict[str, torch.Tensor] = {}
    dm_params = dict(dm.named_parameters())
    num_sq = den_sq = 0.0
    for bare_k, v3_t in v3_blocks_52.items():
        assert bare_k in dm_params, f"Missing key {bare_k} in ComfyUI Anima diffusion_model!"
        orig_t = dm_params[bare_k].detach().cpu().clone()
        orig_40_cpu[bare_k] = orig_t
        diff = v3_t.float() - orig_t.float()
        num_sq += float((diff * diff).sum().item())
        den_sq += float((orig_t.float() ** 2).sum().item())
    full_rel_l2 = (num_sq / max(den_sq, 1e-12)) ** 0.5
    print(f"[Audit] Full v3 vs Anima-3.8B-v1.1 (40 non-G2 blocks) rel_l2 = {full_rel_l2:.5f}", flush=True)

    # Snapshot G2_52 checksum to assert ZERO modification
    g2_ref = {k: p.detach().cpu().clone() for k, p in dm_params.items() if any(k.startswith(f"blocks.{b}.") for b in G2_52)}

    @torch.no_grad()
    def set_alpha(alpha: float) -> None:
        mm.unload_all_models()
        for bare_k, orig_t in orig_40_cpu.items():
            p = dm_params[bare_k]
            if alpha == 0.0:
                new_t = orig_t.to(device=p.device, dtype=p.dtype)
            elif alpha == 1.0:
                new_t = v3_blocks_52[bare_k].to(device=p.device, dtype=p.dtype)
            else:
                blended = (1.0 - alpha) * orig_t.float() + alpha * v3_blocks_52[bare_k].float()
                new_t = blended.to(device=p.device, dtype=p.dtype)
            p.data.copy_(new_t)
        # Assert G2_52 untouched
        for k, ref_t in g2_ref.items():
            assert torch.equal(dm_params[k].detach().cpu(), ref_t), f"G2_52 key {k} mutated!"

    # Fast resident V2 prompt encoder (keep clips resident on Blackwell 96 GB)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    keep_clips = vram_gb >= 48.0
    ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()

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
            checkpoint_path="Anima-3.8B-v1.1.safetensors",
        )
        return expanded

    arms = [
        ("v11_raw_a000", 0.00),
        ("gem38b_a050", 0.50),
        ("gem38b_a075", 0.75),
        ("gem38b_a100", 1.00),
    ]
    all_prompts = EVAL_PROMPTS_12 + NICHE_ARTISTS_6

    # Generate all 4 arms x 18 prompts (resumable per image!)
    for arm_name, alpha in arms:
        img_dir = out_dir / "images" / arm_name
        img_dir.mkdir(parents=True, exist_ok=True)
        pending = [it for it in all_prompts if not (img_dir / f"{it['id']}.png").exists()]
        if not pending:
            print(f"[{arm_name}] All {len(all_prompts)} images exist — skipping.", flush=True)
            continue

        set_alpha(alpha)
        print(f"\n=== Generating [{arm_name}] (alpha={alpha:.2f}, {len(pending)} imgs) ===", flush=True)
        t0 = time.time()
        with torch.inference_mode():
            for idx, it in enumerate(pending, 1):
                pos = encode_v2_fast(it["prompt"])
                neg = ce.encode(clip06, it["neg"])[0]
                lat = {"samples": torch.zeros([1, 16, it["h"] // 8, it["w"] // 8])}
                samp = ks.sample(model, it["seed"], 30, 5.0, "res_multistep", "beta", pos, neg, lat, denoise=1.0)[0]
                im_t = vd.decode(vae, samp)[0]
                arr = (im_t[0].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                Image.fromarray(arr).save(img_dir / f"{it['id']}.png")
        print(f"  [{arm_name}] Done {len(pending)} imgs in {time.time()-t0:.1f}s ({(time.time()-t0)/len(pending):.2f}s/img)", flush=True)

    # Free GPU before scoring & export
    del model, clip06, clip4b, vae, orig_40_cpu, g2_ref
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    # Score pointwise + blind order-debiased H2H vs v11_raw AND vs v6_clean_base!
    print("\n=== Scoring Pointwise + Blind H2H via Gemini Decision-2 ===", flush=True)
    engine = DecisionRewardEngine(cache_path=Path("/tmp/ab38b_v11_decision_cache.sqlite"))
    summary: Dict[str, Any] = {
        "arms": [a[0] for a in arms],
        "full_v3_vs_v11_rel_l2": round(full_rel_l2, 5),
        "pointwise": {},
        "h2h": {},
    }

    for arm_name, _ in arms:
        img_dir = out_dir / "images" / arm_name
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
        summary["pointwise"][arm_name] = pw_grp
        print(
            f"  [PW] {arm_name:14s} | ALL={pw_grp['all']['composite']:.4f} | "
            f"A={pw_grp['A_38b_hard']['composite']:.4f} (adh={pw_grp['A_38b_hard']['adh']:.3f}, 2D={pw_grp['A_38b_hard']['2d']:.3f}) | "
            f"B={pw_grp['B_daily_2d']['composite']:.4f} (2D={pw_grp['B_daily_2d']['2d']:.3f}, 2.5D={pw_grp['B_daily_2d']['d25_d']:.3f}, Anat={pw_grp['B_daily_2d']['anat_d']:.3f})",
            flush=True,
        )

    def _run_h2h(tag_a: str, dir_a: Path, tag_b: str, dir_b: Path):
        rows = {}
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
        grp_stats = {}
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

    raw_dir = out_dir / "images" / "v11_raw_a000"
    for arm_name, _ in arms[1:]:
        _run_h2h(arm_name, out_dir / "images" / arm_name, "v11_raw_a000", raw_dir)

    # Pick best transplanted arm and also run blind H2H vs v6_clean_base and gem_v3_29b!
    best_arm, best_alpha = max(
        arms[1:],
        key=lambda a: summary["pointwise"][a[0]]["all"]["composite"] + 0.5 * summary["h2h"][f"{a[0]}_vs_v11_raw_a000"]["all"]["mean_margin"],
    )
    summary["best_arm"] = best_arm
    summary["best_alpha"] = best_alpha

    v6c_dir = prev_bench_imgs / "v6_clean_base"
    v3_29_dir = prev_bench_imgs / "gem_v3_29b"
    if v6c_dir.exists():
        _run_h2h(best_arm, out_dir / "images" / best_arm, "v6_clean_base", v6c_dir)
    if v3_29_dir.exists():
        _run_h2h(best_arm, out_dir / "images" / best_arm, "gem_v3_29b", v3_29_dir)

    # Build 5-column visual grids: gem_v3_29b | v11_raw | a050 | a075 | a100
    cols_A_B = []
    if v3_29_dir.exists():
        cols_A_B.append(("gem_v3_29b", v3_29_dir))
    for arm_name, _ in arms:
        cols_A_B.append((arm_name, out_dir / "images" / arm_name))

    for grp_key, gname in (("A_38b_hard", "grid_v11_transplant_groupA.jpg"), ("B_daily_2d", "grid_v11_transplant_groupB.jpg")):
        rows_spec = [
            (it["id"], [(lbl, d / f"{it['id']}.png") for lbl, d in cols_A_B])
            for it in EVAL_PROMPTS_12 if it["group"] == grp_key
        ]
        make_grid(rows_spec, out_dir / gname, cell_w=340, cell_h=410)

    make_grid(
        [(it["id"], [(arm_name, out_dir / "images" / arm_name / f"{it['id']}.png") for arm_name, _ in arms]) for it in NICHE_ARTISTS_6],
        out_dir / "grid_v11_transplant_niche.jpg",
        cell_w=360,
        cell_h=440,
    )

    # Export winning single-file 8.81 GB bundle (exact 1,358 keys + metadata preserved -> ComfyUI & Forge Neo drop-in!)
    print(f"\n=== Exporting winning bundle [{best_arm} alpha={best_alpha:.2f}] ===", flush=True)
    with safe_open(str(v11_path), framework="pt", device="cpu") as f:
        v11_meta = dict(f.metadata() or {})
    v11_sd = load_file(str(v11_path), device="cpu")
    swapped = 0
    for k in list(v11_sd.keys()):
        m = _BLK_RE.match(k)
        if not m:
            continue
        i52 = int(m.group(1))
        if i52 in G2_52:
            continue
        bare_k = f"blocks.{i52}.{m.group(2)}"
        v3_t = v3_blocks_52[bare_k]
        if best_alpha == 1.0:
            v11_sd[k] = v3_t.to(dtype=v11_sd[k].dtype).contiguous()
        else:
            v11_sd[k] = ((1.0 - best_alpha) * v11_sd[k].float() + best_alpha * v3_t.float()).to(dtype=v11_sd[k].dtype).contiguous()
        swapped += 1
    assert swapped == 800, f"Expected 800 swapped tensors, got {swapped}"
    v11_meta["anima_gem_transplant_source"] = "zamay/Anima-Gem-2.9B-v3.safetensors"
    v11_meta["anima_gem_transplant_alpha"] = f"{best_alpha:.2f}"

    export_p = out_dir / "export" / f"Anima-Gem-3.8B-v1.1-{best_arm}.safetensors"
    export_p.parent.mkdir(parents=True, exist_ok=True)
    save_file(v11_sd, str(export_p), metadata=v11_meta)
    summary["exported_bundle"] = str(export_p)
    summary["exported_bytes"] = export_p.stat().st_size
    summary["elapsed_min"] = round((time.time() - t0_all) / 60.0, 2)

    (out_dir / "ab_v11_transplant_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE in {summary['elapsed_min']}m! Exported {export_p} ({export_p.stat().st_size/1e9:.2f} GB, 1,358 keys)", flush=True)


if __name__ == "__main__":
    main()
