"""Targeted 4-Arm Micro-Sweep around winning `task_add_55_55` (Anima-Gem-2.9B v3 x DeltaMix V6_clean -> anima.3-8B-v2).

Builds directly on `ab_38b_gem_x_deltamix.py` findings:
  - Champion `task_add_55_55` (v1.1 + 0.55*dGem + 0.55*dV6 on 40 non-G2, G2=100% V6) swept ALL 3 baselines:
      vs V6_clean: 7W/5T/0L (+0.1614) | vs gem38b_a050: 6W/4T/2L (+0.1255) | vs Gem-2.9B v3: 6W/5T/1L (+0.2178)
  - Weight audit showed V6_clean kept llm_adapter=0.0 & non_block=0.0, rebuilt G2_52 (rel_l2=1.2674),
    and Gem-v3 concentrated its 2D power in G1_52 (rel_l2=0.0508 vs 0.0142 in STEM_52).

4 Surgical Micro-Sweep Arms (all keep llm_adapter & Semantic Connector v2 = 100% native v1.1):
  1. `ta_60_60`        : STEM=0.60/0.60/-0.20, G1=0.60/0.60/-0.20, G2=1.00 V6 (stronger additive deltas)
  2. `ta_gem65_v645`   : STEM=0.65/0.45/-0.10, G1=0.65/0.45/-0.10, G2=1.00 V6 (same 1.10 budget, +10% Gem)
  3. `ta_shelf_g1_70`  : STEM=0.55/0.55/-0.10, G1=0.70/0.45/-0.15, G2=1.00 V6 (shelf-boost Gem in G1_52)
  4. `ta_55_55_g2_85v6`: STEM=0.55/0.55/-0.10, G1=0.55/0.55/-0.10, G2=0.85 V6 + 0.15 v1.1 (soften G2_52 bias)

Evaluates all 4 arms pointwise + blind H2H vs reigning champion `task_add_55_55`, plus best arm vs `v6_clean_base`
and `gem_v3_29b`, builds 5-column visual grids (Col 1 = `task_add_55_55`), and exports best new single-file 8.81 GB bundle.
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.ab_38b_gem_x_deltamix import (
    NON_G2_52,
    build_v3_mapped_52_blocks,
    load_bare_state_dict,
    strip_prefix,
)
from reward.decision_reward import DecisionRewardEngine
from train.connector_v2_bridge import load_anima38b_package
from train.riemannion import G1_52_BLOCKS, G2_52_BLOCKS, STEM_52_BLOCKS
from train.run_38b_v1 import EVAL_PROMPTS_12, NICHE_ARTISTS_6, make_grid

_BLK_BARE_RE = re.compile(r"^blocks\.(\d+)\.(.+)$")


@dataclass(frozen=True)
class MicroArm:
    name: str
    desc: str
    # (w_gem, w_v6, w_v11) for STEM_52 and G1_52; sum == 1.0
    stem_w: Tuple[float, float, float]
    g1_w: Tuple[float, float, float]
    # (w_v6, w_v11) for G2_52; sum == 1.0
    g2_w: Tuple[float, float] = (1.00, 0.00)


MICRO_ARMS: List[MicroArm] = [
    MicroArm(
        name="ta_60_60",
        desc="STEM & G1: 0.60*Gem + 0.60*V6 - 0.20*v1.1 | G2: 100% V6",
        stem_w=(0.60, 0.60, -0.20),
        g1_w=(0.60, 0.60, -0.20),
        g2_w=(1.00, 0.00),
    ),
    MicroArm(
        name="ta_gem65_v645",
        desc="STEM & G1: 0.65*Gem + 0.45*V6 - 0.10*v1.1 | G2: 100% V6",
        stem_w=(0.65, 0.45, -0.10),
        g1_w=(0.65, 0.45, -0.10),
        g2_w=(1.00, 0.00),
    ),
    MicroArm(
        name="ta_shelf_g1_70",
        desc="STEM: 0.55/0.55/-0.10 | G1: 0.70*Gem + 0.45*V6 - 0.15*v1.1 | G2: 100% V6",
        stem_w=(0.55, 0.55, -0.10),
        g1_w=(0.70, 0.45, -0.15),
        g2_w=(1.00, 0.00),
    ),
    MicroArm(
        name="ta_55_55_g2_85v6",
        desc="STEM & G1: 0.55/0.55/-0.10 | G2: 0.85*V6 + 0.15*v1.1",
        stem_w=(0.55, 0.55, -0.10),
        g1_w=(0.55, 0.55, -0.10),
        g2_w=(0.85, 0.15),
    ),
]


def blend_non_g2(
    arm: MicroArm,
    block_idx: int,
    t_gem: torch.Tensor,
    t_v6: torch.Tensor,
    t_v11: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    w_gem, w_v6, w_v11 = arm.stem_w if block_idx in STEM_52_BLOCKS else arm.g1_w
    out = w_gem * t_gem.float() + w_v6 * t_v6.float() + w_v11 * t_v11.float()
    return out.to(dtype=dtype)


def blend_g2(
    arm: MicroArm,
    t_v6: torch.Tensor,
    t_v11: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    w_v6, w_v11 = arm.g2_w
    if w_v11 == 0.0:
        return t_v6.to(dtype=dtype)
    return (w_v6 * t_v6.float() + w_v11 * t_v11.float()).to(dtype=dtype)


def main() -> None:
    t0_all = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)

    comfy_dir = Path("/content/ComfyUI")
    drive_root = Path("/content/drive/MyDrive/anima_waifu_breakthrough")
    out_dir = drive_root / "v38b_gem_x_deltamix_micro"
    out_dir.mkdir(parents=True, exist_ok=True)

    champ_dir = drive_root / "v38b_gem_x_deltamix" / "images" / "task_add_55_55"
    champ_summary_p = drive_root / "v38b_gem_x_deltamix" / "ab_gem_x_deltamix_summary.json"
    prev_bench_imgs = drive_root / "v3_run" / "bench_q35_4way" / "images"
    v6c_dir = prev_bench_imgs / "v6_clean_base"
    v3_29_dir = prev_bench_imgs / "gem_v3_29b"

    assert champ_dir.exists(), f"Missing champion images dir: {champ_dir}"

    drive_v6_path = drive_root / "v38b_base" / "DeltaMix_3.8B_Q35_V6_clean.safetensors"
    assert drive_v6_path.exists(), f"Missing V6_clean on Drive: {drive_v6_path}"
    v6_local = Path("/tmp/DeltaMix_3.8B_Q35_V6_clean.safetensors")
    if not v6_local.exists() or v6_local.stat().st_size != drive_v6_path.stat().st_size:
        print(f"Staging {drive_v6_path.name} -> {v6_local} ...", flush=True)
        shutil.copy2(drive_v6_path, v6_local)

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

    def _link(src: Path, dst: Path) -> None:
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src)

    _link(v11_path, dm_dir / "Anima-3.8B-v1.1.safetensors")
    _link(te06_path, te_dir / "qwen_3_06b_base.safetensors")
    _link(te4b_path, te_dir / "qwen35_4b.safetensors")
    _link(vae_path, vae_dir / "qwen_image_vae.safetensors")

    print("Loading Gem-v3 (40->52) & V6_clean bare weights on CPU...", flush=True)
    v3_blocks_52 = build_v3_mapped_52_blocks(v3_path)
    v6_bare = load_bare_state_dict(v6_local)

    os.chdir(comfy_dir)
    pkg = load_anima38b_package(comfy_dir)
    import comfy.model_management as mm
    import nodes

    v2_mod = sys.modules[f"{pkg.__name__}.v2"]
    prompt_mod = sys.modules[f"{pkg.__name__}.prompt"]
    runtime_mod = sys.modules[f"{pkg.__name__}.semantic_v2_runtime"]
    AnimaQwen35Loader = pkg.NODE_CLASS_MAPPINGS["AnimaQwen35Loader"]

    model = v2_mod.load_bundled_v2_model(str(dm_dir / "Anima-3.8B-v1.1.safetensors"), disable_dynamic=True)
    clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
    clip4b = AnimaQwen35Loader().load_clip("qwen35_4b.safetensors")[0]
    vae = nodes.VAELoader().load_vae("qwen_image_vae.safetensors")[0]

    dm = model.model.diffusion_model
    na = dm.llm_adapter
    conn = dm.anima_v2_connector
    dm_params = dict(dm.named_parameters())
    conn_params = dict(conn.named_parameters())

    v11_bare_cpu: Dict[str, torch.Tensor] = {k: p.detach().cpu().clone() for k, p in dm_params.items()}
    stem_keys = sorted(k for k in v3_blocks_52 if int(_BLK_BARE_RE.match(k).group(1)) in STEM_52_BLOCKS)
    g1_keys = sorted(k for k in v3_blocks_52 if int(_BLK_BARE_RE.match(k).group(1)) in G1_52_BLOCKS)
    g2_keys = sorted(k for k in dm_params if (_BLK_BARE_RE.match(k) and int(_BLK_BARE_RE.match(k).group(1)) in G2_52_BLOCKS))
    non_block_keys = sorted(
        k
        for k in dm_params
        if not k.startswith("blocks.")
        and not k.startswith("llm_adapter.")
        and not k.startswith("anima_v2_connector.")
        and not k.startswith("pos_embedder.")
        and k in v6_bare
        and v6_bare[k].shape == dm_params[k].shape
    )
    assert len(stem_keys) == 560 and len(g1_keys) == 240 and len(g2_keys) == 240

    llm_ref = {k: v11_bare_cpu[k] for k in dm_params if k.startswith("llm_adapter.")}
    conn_ref = {k: p.detach().cpu().clone() for k, p in conn_params.items()}

    # Non-block weights (rel_l2 == 0.0 vs v1.1, still copy cleanly once)
    mm.unload_all_models()
    with torch.no_grad():
        for k in non_block_keys:
            p = dm_params[k]
            p.data.copy_(v6_bare[k].to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def apply_arm(arm: MicroArm) -> None:
        mm.unload_all_models()
        for bare_k in stem_keys + g1_keys:
            p = dm_params[bare_k]
            blk_idx = int(_BLK_BARE_RE.match(bare_k).group(1))
            blended = blend_non_g2(arm, blk_idx, v3_blocks_52[bare_k], v6_bare[bare_k], v11_bare_cpu[bare_k], p.dtype)
            p.data.copy_(blended.to(device=p.device))
        for bare_k in g2_keys:
            p = dm_params[bare_k]
            blended = blend_g2(arm, v6_bare[bare_k], v11_bare_cpu[bare_k], p.dtype)
            p.data.copy_(blended.to(device=p.device))

        # Strict invariant: native llm_adapter & Semantic Connector v2 untouched
        for k, ref_t in llm_ref.items():
            assert torch.equal(dm_params[k].detach().cpu(), ref_t), f"llm_adapter key {k} mutated!"
        for k, ref_t in conn_ref.items():
            assert torch.equal(conn_params[k].detach().cpu(), ref_t), f"connector key {k} mutated!"

    # Keep clips resident on >= 36 GB GPUs (A100 40GB / Blackwell 96GB fit ~20 GB total easily)
    keep_clips = vram_gb >= 36.0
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

    all_prompts = EVAL_PROMPTS_12 + NICHE_ARTISTS_6

    for arm in MICRO_ARMS:
        img_dir = out_dir / "images" / arm.name
        img_dir.mkdir(parents=True, exist_ok=True)
        pending = [it for it in all_prompts if not (img_dir / f"{it['id']}.png").exists()]
        if not pending:
            print(f"[{arm.name}] All {len(all_prompts)} images exist — skipping.", flush=True)
            continue

        apply_arm(arm)
        print(f"\n=== Generating [{arm.name}] ({arm.desc}; {len(pending)} imgs) ===", flush=True)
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
        print(f"  [{arm.name}] Done {len(pending)} imgs in {dt:.1f}s ({dt/len(pending):.2f}s/img)", flush=True)

    del model, clip06, clip4b, vae, dm, na, conn, dm_params, conn_params, v11_bare_cpu, llm_ref, conn_ref
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Scoring Pointwise + Blind H2H vs Champion `task_add_55_55` ===", flush=True)
    engine = DecisionRewardEngine(cache_path=Path("/tmp/ab38b_task_add_micro_cache.sqlite"))
    summary: Dict[str, Any] = {
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "champion_ref": "task_add_55_55",
        "arms": [
            {"name": a.name, "desc": a.desc, "stem_w": list(a.stem_w), "g1_w": list(a.g1_w), "g2_w": list(a.g2_w)}
            for a in MICRO_ARMS
        ],
        "pointwise": {},
        "h2h": {},
    }

    if champ_summary_p.exists():
        champ_sum = json.loads(champ_summary_p.read_text(encoding="utf-8"))
        if "task_add_55_55" in champ_sum.get("pointwise", {}):
            summary["pointwise"]["task_add_55_55"] = champ_sum["pointwise"]["task_add_55_55"]
            pw = summary["pointwise"]["task_add_55_55"]
            liz02_d25 = pw["per_item"]["b02_liz02_portrait"]["defects"]["is_25d_or_3d_plastic"]
            print(
                f"  [REF] {'task_add_55_55':18s} | ALL={pw['all']['composite']:.4f} | "
                f"A={pw['A_38b_hard']['composite']:.4f} (adh={pw['A_38b_hard']['adh']:.3f}) | "
                f"B={pw['B_daily_2d']['composite']:.4f} (2D={pw['B_daily_2d']['2d']:.3f}, 2.5D={pw['B_daily_2d']['d25_d']:.3f}, liz02_2.5D={liz02_d25:.3f}, Anat={pw['B_daily_2d']['anat_d']:.3f})",
                flush=True,
            )

    for arm in MICRO_ARMS:
        img_dir = out_dir / "images" / arm.name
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
        summary["pointwise"][arm.name] = pw_grp
        liz02_d25 = per_item["b02_liz02_portrait"]["defects"]["is_25d_or_3d_plastic"]
        print(
            f"  [PW]  {arm.name:18s} | ALL={pw_grp['all']['composite']:.4f} | "
            f"A={pw_grp['A_38b_hard']['composite']:.4f} (adh={pw_grp['A_38b_hard']['adh']:.3f}) | "
            f"B={pw_grp['B_daily_2d']['composite']:.4f} (2D={pw_grp['B_daily_2d']['2d']:.3f}, 2.5D={pw_grp['B_daily_2d']['d25_d']:.3f}, liz02_2.5D={liz02_d25:.3f}, Anat={pw_grp['B_daily_2d']['anat_d']:.3f})",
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
                rows[it["id"]] = {
                    "group": it["group"],
                    "margin": round(r.margin, 4),
                    "p_a": round(r.p_a_wins, 4),
                    "p_b": round(r.p_b_wins, 4),
                }
        grp_stats: Dict[str, Any] = {}
        for g in ("all", "A_38b_hard", "B_daily_2d"):
            sub = [v for v in rows.values() if g == "all" or v["group"] == g]
            W = sum(1 for v in sub if v["margin"] > 0.15)
            L = sum(1 for v in sub if v["margin"] < -0.15)
            grp_stats[g] = {
                "W": W,
                "T": len(sub) - W - L,
                "L": L,
                "mean_margin": round(sum(v["margin"] for v in sub) / len(sub), 4),
            }
        grp_stats["per_item"] = rows
        key = f"{tag_a}_vs_{tag_b}"
        summary["h2h"][key] = grp_stats
        print(
            f"  [H2H] {key:36s} | ALL {grp_stats['all']['W']}W/{grp_stats['all']['T']}T/{grp_stats['all']['L']}L "
            f"({grp_stats['all']['mean_margin']:+.4f}) | A ({grp_stats['A_38b_hard']['mean_margin']:+.3f}) | "
            f"B ({grp_stats['B_daily_2d']['mean_margin']:+.3f})",
            flush=True,
        )
        return grp_stats

    # Blind H2H of ALL 4 micro-sweep arms directly against reigning champion `task_add_55_55`!
    for arm in MICRO_ARMS:
        _run_h2h(arm.name, out_dir / "images" / arm.name, "task_add_55_55", champ_dir)

    def _rank_score(a: MicroArm) -> float:
        pw = summary["pointwise"][a.name]["all"]["composite"]
        margin = summary["h2h"][f"{a.name}_vs_task_add_55_55"]["all"]["mean_margin"]
        return pw + 0.6 * margin

    best_arm = max(MICRO_ARMS, key=_rank_score)
    best_vs_champ = summary["h2h"][f"{best_arm.name}_vs_task_add_55_55"]["all"]["mean_margin"]
    summary["best_micro_arm"] = best_arm.name
    summary["best_micro_desc"] = best_arm.desc
    summary["beats_champion_h2h"] = best_vs_champ > 0.0

    # Also run blind H2H of best micro arm vs v6_clean_base and gem_v3_29b for full apples-to-apples table
    if v6c_dir.exists():
        _run_h2h(best_arm.name, out_dir / "images" / best_arm.name, "v6_clean_base", v6c_dir)
    if v3_29_dir.exists():
        _run_h2h(best_arm.name, out_dir / "images" / best_arm.name, "gem_v3_29b", v3_29_dir)

    # Build 5-column visual grids: Col 1 = task_add_55_55 (champion), Cols 2..5 = 4 micro-sweep arms
    cols: List[Tuple[str, Path]] = [("task_add_55_55", champ_dir)] + [
        (arm.name, out_dir / "images" / arm.name) for arm in MICRO_ARMS
    ]
    for grp_key, gname in (("A_38b_hard", "grid_micro_groupA.jpg"), ("B_daily_2d", "grid_micro_groupB.jpg")):
        rows_spec = [
            (it["id"], [(lbl, d / f"{it['id']}.png") for lbl, d in cols])
            for it in EVAL_PROMPTS_12
            if it["group"] == grp_key
        ]
        make_grid(rows_spec, out_dir / gname, cell_w=340, cell_h=410)

    make_grid(
        [(it["id"], [(lbl, d / f"{it['id']}.png") for lbl, d in cols]) for it in NICHE_ARTISTS_6],
        out_dir / "grid_micro_niche.jpg",
        cell_w=340,
        cell_h=410,
    )

    # Export best micro arm as drop-in single-file 8.81 GB `anima.3-8B-v2` bundle (1,358 keys)
    print(f"\n=== Exporting best micro bundle [{best_arm.name}] (vs champ: {best_vs_champ:+.4f}) ===", flush=True)
    with safe_open(str(v11_path), framework="pt", device="cpu") as f:
        v11_meta = dict(f.metadata() or {})
    v11_sd = load_file(str(v11_path), device="cpu")

    swapped_40 = 0
    swapped_g2 = 0
    copied_nonblk = 0
    for k in list(v11_sd.keys()):
        bare_k = strip_prefix(k)
        if bare_k.startswith("llm_adapter.") or bare_k.startswith("anima_v2_connector.") or bare_k.startswith("pos_embedder."):
            continue
        m = _BLK_BARE_RE.match(bare_k)
        if m:
            i52 = int(m.group(1))
            if i52 in G2_52_BLOCKS:
                v11_sd[k] = blend_g2(best_arm, v6_bare[bare_k], v11_sd[k], v11_sd[k].dtype).contiguous()
                swapped_g2 += 1
            else:
                v11_sd[k] = blend_non_g2(
                    best_arm, i52, v3_blocks_52[bare_k], v6_bare[bare_k], v11_sd[k], v11_sd[k].dtype
                ).contiguous()
                swapped_40 += 1
        elif bare_k in v6_bare:
            v11_sd[k] = v6_bare[bare_k].to(dtype=v11_sd[k].dtype).contiguous()
            copied_nonblk += 1

    assert swapped_40 == 800 and swapped_g2 == 240 and len(v11_sd) == 1358

    v11_meta["anima_gem_mix_arm"] = best_arm.name
    v11_meta["anima_gem_mix_desc"] = best_arm.desc
    v11_meta["anima_gem_mix_stem_w"] = json.dumps(list(best_arm.stem_w))
    v11_meta["anima_gem_mix_g1_w"] = json.dumps(list(best_arm.g1_w))
    v11_meta["anima_gem_mix_g2_w"] = json.dumps(list(best_arm.g2_w))
    v11_meta["anima_gem_mix_sources"] = (
        "zamay/Anima-Gem-2.9B-v3 + _Luner_ (Ajax) DeltaMix 3.8 1.1 V6_clean + lylogummy/Anima-3.8B-v1.1"
    )

    export_p = out_dir / "export" / f"Anima-Gem-3.8B-v1-{best_arm.name}.safetensors"
    export_p.parent.mkdir(parents=True, exist_ok=True)
    save_file(v11_sd, str(export_p), metadata=v11_meta)

    summary["exported_bundle"] = str(export_p)
    summary["exported_bytes"] = export_p.stat().st_size
    summary["elapsed_min"] = round((time.time() - t0_all) / 60.0, 2)

    (out_dir / "ab_task_add_micro_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"DONE in {summary['elapsed_min']}m! Best micro: {best_arm.name} (vs task_add_55_55: {best_vs_champ:+.4f}) -> "
        f"{export_p} ({export_p.stat().st_size / 1e9:.2f} GB, {len(v11_sd)} keys)",
        flush=True,
    )


if __name__ == "__main__":
    main()
