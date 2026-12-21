"""13-Minute 5-Arm Shelf-Aware Mix A/B: Anima-Gem-2.9B v3 x DeltaMix 3.8B Q35 V6_clean -> anima.3-8B-v2 bundle.

Combines:
  - `zamay/Anima-Gem-2.9B-v3` (pure 2D Japanese Pixiv style, warm lighting, full-proportion 4-panel, @artist fidelity)
  - `_Luner_` / `Ajax`'s `DeltaMix_3.8B_Q35_V6_clean` (sharp anatomy, readable signs, crisp multi-char framing)
  - `lylogummy/Anima-3.8B-v1.1` (single-file 8.81 GB `anima.3-8B-v2` container: frozen native `llm_adapter`
    sha256=b1fe0e73 + bundled 140h QualityAnchoredSemanticConnectorV2 + base reference for task arithmetic)

5 Arms (all keep G2_52 = 100% V6_clean, llm_adapter = 100% v1.1, Semantic Connector v2 = 100% v1.1):
  1. `mix_50_50`        : 50% Gem-v3 + 50% V6_clean on all 40 non-G2_52 blocks
  2. `mix_35gem_65v6`   : 35% Gem-v3 + 65% V6_clean on all 40 non-G2_52 blocks
  3. `shelf_stem65_g125`: STEM_52 (28) = 65% Gem / 35% V6, G1_52 (12) = 25% Gem / 75% V6
  4. `shelf_stem35_g165`: STEM_52 (28) = 35% Gem / 65% V6, G1_52 (12) = 65% Gem / 35% V6
  5. `task_add_55_55`   : v1.1 + 0.55*(Gem - v1.1) + 0.55*(V6 - v1.1) on all 40 non-G2_52 blocks

Winner is exported as a drop-in single-file 8.81 GB `anima.3-8B-v2` safetensors bundle (1,358 keys).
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

from reward.decision_reward import DecisionRewardEngine
from train.connector_v2_bridge import load_anima38b_package
from train.riemannion import G1_52_BLOCKS, G2_52_BLOCKS, STEM_52_BLOCKS
from train.run_38b_v1 import EVAL_PROMPTS_12, NICHE_ARTISTS_6, make_grid

NON_G2_52: List[int] = [i for i in range(52) if i not in G2_52_BLOCKS]
assert len(NON_G2_52) == 40
MAP_40_TO_52: Dict[int, int] = {i40: i52 for i40, i52 in enumerate(NON_G2_52)}
assert MAP_40_TO_52[0] == 0 and MAP_40_TO_52[2] == 2 and MAP_40_TO_52[3] == 4
assert MAP_40_TO_52[20] == 26 and MAP_40_TO_52[21] == 28 and MAP_40_TO_52[36] == 48 and MAP_40_TO_52[39] == 51

_PREFIX_RE = re.compile(r"^(?:model\.diffusion_model\.|diffusion_model\.|net\.)")
_BLK_BARE_RE = re.compile(r"^blocks\.(\d+)\.(.+)$")


def strip_prefix(key: str) -> str:
    return _PREFIX_RE.sub("", key)


def load_bare_state_dict(ckpt: Path) -> Dict[str, torch.Tensor]:
    raw = load_file(str(ckpt), device="cpu")
    return {strip_prefix(k): v for k, v in raw.items()}


def build_v3_mapped_52_blocks(v3_ckpt: Path) -> Dict[str, torch.Tensor]:
    """Read Anima-Gem-2.9B-v3 40 blocks and remap keys to bare `blocks.{i52}.{suffix}` on CPU."""
    v3_sd = load_bare_state_dict(v3_ckpt)
    mapped: Dict[str, torch.Tensor] = {}
    for k, v in v3_sd.items():
        m = _BLK_BARE_RE.match(k)
        if not m:
            continue
        i40 = int(m.group(1))
        suffix = m.group(2)
        i52 = MAP_40_TO_52[i40]
        mapped[f"blocks.{i52}.{suffix}"] = v
    assert len(mapped) == 800, f"Expected 800 remapped 40-block tensors, got {len(mapped)}"
    return mapped


def rel_l2_dict(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor], keys: List[str]) -> float:
    num_sq = 0.0
    den_sq = 0.0
    for k in keys:
        ta = a[k].float()
        tb = b[k].float()
        diff = ta - tb
        num_sq += float((diff * diff).sum().item())
        den_sq += float((tb * tb).sum().item())
    return (num_sq / max(den_sq, 1e-12)) ** 0.5


@dataclass(frozen=True)
class MixArm:
    name: str
    desc: str
    # (w_gem, w_v6, w_v11) for STEM_52 and G1_52; must sum to 1.0
    stem_w: Tuple[float, float, float]
    g1_w: Tuple[float, float, float]


ARMS: List[MixArm] = [
    MixArm(
        name="mix_50_50",
        desc="50% Gem-v3 + 50% V6_clean (uniform 40 non-G2 blocks)",
        stem_w=(0.50, 0.50, 0.00),
        g1_w=(0.50, 0.50, 0.00),
    ),
    MixArm(
        name="mix_35gem_65v6",
        desc="35% Gem-v3 + 65% V6_clean (uniform 40 non-G2 blocks)",
        stem_w=(0.35, 0.65, 0.00),
        g1_w=(0.35, 0.65, 0.00),
    ),
    MixArm(
        name="shelf_stem65_g125",
        desc="STEM_52=65% Gem/35% V6, G1_52=25% Gem/75% V6 (Gem style + V6 framing/signs)",
        stem_w=(0.65, 0.35, 0.00),
        g1_w=(0.25, 0.75, 0.00),
    ),
    MixArm(
        name="shelf_stem35_g165",
        desc="STEM_52=35% Gem/65% V6, G1_52=65% Gem/35% V6 (reverse shelf test)",
        stem_w=(0.35, 0.65, 0.00),
        g1_w=(0.65, 0.35, 0.00),
    ),
    MixArm(
        name="task_add_55_55",
        desc="v1.1 + 0.55*(Gem-v1.1) + 0.55*(V6-v1.1) = 0.55*Gem + 0.55*V6 - 0.10*v1.1",
        stem_w=(0.55, 0.55, -0.10),
        g1_w=(0.55, 0.55, -0.10),
    ),
]


def blend_tensor(
    arm: MixArm,
    block_idx: int,
    t_gem: torch.Tensor,
    t_v6: torch.Tensor,
    t_v11: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    w_gem, w_v6, w_v11 = arm.stem_w if block_idx in STEM_52_BLOCKS else arm.g1_w
    out = w_gem * t_gem.float() + w_v6 * t_v6.float()
    if w_v11 != 0.0:
        out = out + w_v11 * t_v11.float()
    return out.to(dtype=dtype)


def main() -> None:
    t0_all = time.time()
    comfy_dir = Path("/content/ComfyUI")
    drive_root = Path("/content/drive/MyDrive/anima_waifu_breakthrough")
    out_dir = drive_root / "v38b_gem_x_deltamix"
    out_dir.mkdir(parents=True, exist_ok=True)

    prev_bench_imgs = drive_root / "v3_run" / "bench_q35_4way" / "images"
    prev_v11_imgs = drive_root / "v38b_v11_transplant" / "images"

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

    # Load Gem-v3 (40->52 mapped) and V6_clean bare dicts on CPU
    print("Loading Gem-v3 (40->52) & V6_clean weights on CPU...", flush=True)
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

    # Load official bundled Anima-3.8B-v1.1 ONCE (disable_dynamic=True -> live in-place weight swaps!)
    model = v2_mod.load_bundled_v2_model(str(dm_dir / "Anima-3.8B-v1.1.safetensors"), disable_dynamic=True)
    clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
    clip4b = AnimaQwen35Loader().load_clip("qwen35_4b.safetensors")[0]
    vae = nodes.VAELoader().load_vae("qwen_image_vae.safetensors")[0]

    dm = model.model.diffusion_model
    na = dm.llm_adapter
    conn = dm.anima_v2_connector
    dm_params = dict(dm.named_parameters())

    # Snapshot original v1.1 weights on CPU for exact audit + task-arithmetic reference
    v11_bare_cpu: Dict[str, torch.Tensor] = {k: p.detach().cpu().clone() for k, p in dm_params.items()}

    # Partition keys for exact shelf-by-shelf audit
    stem_keys = sorted(k for k in v3_blocks_52 if int(_BLK_BARE_RE.match(k).group(1)) in STEM_52_BLOCKS)
    g1_keys = sorted(k for k in v3_blocks_52 if int(_BLK_BARE_RE.match(k).group(1)) in G1_52_BLOCKS)
    g2_keys = sorted(k for k in dm_params if (_BLK_BARE_RE.match(k) and int(_BLK_BARE_RE.match(k).group(1)) in G2_52_BLOCKS))
    conn_params = dict(conn.named_parameters())
    llm_keys = sorted(k for k in dm_params if k.startswith("llm_adapter.") and k in v6_bare)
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
    assert all(k in v6_bare for k in stem_keys + g1_keys + g2_keys), "Missing block keys in V6_clean!"

    audit = {
        "counts": {
            "stem_52": len(stem_keys),
            "g1_52": len(g1_keys),
            "g2_52": len(g2_keys),
            "non_block_shared": len(non_block_keys),
            "llm_adapter_shared": len(llm_keys),
            "connector_v2": len(conn_params),
        },
        "v6_vs_v11_rel_l2": {
            "stem_52": round(rel_l2_dict(v6_bare, v11_bare_cpu, stem_keys), 6),
            "g1_52": round(rel_l2_dict(v6_bare, v11_bare_cpu, g1_keys), 6),
            "g2_52": round(rel_l2_dict(v6_bare, v11_bare_cpu, g2_keys), 6),
            "non_block": round(rel_l2_dict(v6_bare, v11_bare_cpu, non_block_keys), 6) if non_block_keys else 0.0,
            "llm_adapter": round(rel_l2_dict(v6_bare, v11_bare_cpu, llm_keys), 6) if llm_keys else 0.0,
        },
        "gem_vs_v11_rel_l2": {
            "stem_52": round(rel_l2_dict(v3_blocks_52, v11_bare_cpu, stem_keys), 6),
            "g1_52": round(rel_l2_dict(v3_blocks_52, v11_bare_cpu, g1_keys), 6),
        },
        "gem_vs_v6_rel_l2": {
            "stem_52": round(rel_l2_dict(v3_blocks_52, v6_bare, stem_keys), 6),
            "g1_52": round(rel_l2_dict(v3_blocks_52, v6_bare, g1_keys), 6),
        },
    }
    print("\n=== Shelf-by-Shelf Weight Audit (rel_l2) ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)

    # Immutable snapshots for strict invariant checks: llm_adapter & anima_v2_connector MUST NEVER CHANGE!
    llm_ref = {k: v11_bare_cpu[k] for k in dm_params if k.startswith("llm_adapter.")}
    conn_ref = {k: p.detach().cpu().clone() for k, p in conn_params.items()}

    # Copy V6_clean's G2_52 and shared non-block DiT weights ONCE into dm (untouched across all 5 mix arms)
    mm.unload_all_models()
    with torch.no_grad():
        for k in g2_keys + non_block_keys:
            p = dm_params[k]
            p.data.copy_(v6_bare[k].to(device=p.device, dtype=p.dtype))
    g2_ref = {k: dm_params[k].detach().cpu().clone() for k in g2_keys}

    @torch.no_grad()
    def apply_arm(arm: MixArm) -> None:
        mm.unload_all_models()
        for bare_k in stem_keys + g1_keys:
            p = dm_params[bare_k]
            blk_idx = int(_BLK_BARE_RE.match(bare_k).group(1))
            blended = blend_tensor(
                arm,
                blk_idx,
                v3_blocks_52[bare_k],
                v6_bare[bare_k],
                v11_bare_cpu[bare_k],
                dtype=p.dtype,
            )
            p.data.copy_(blended.to(device=p.device))

        # Verify G2_52 == V6_clean, llm_adapter == v1.1, connector == v1.1
        for k, ref_t in g2_ref.items():
            assert torch.equal(dm_params[k].detach().cpu(), ref_t), f"G2_52 key {k} mutated!"
        for k, ref_t in llm_ref.items():
            assert torch.equal(dm_params[k].detach().cpu(), ref_t), f"llm_adapter key {k} mutated!"
        for k, ref_t in conn_ref.items():
            assert torch.equal(conn_params[k].detach().cpu(), ref_t), f"connector key {k} mutated!"

    # Fast resident V2 prompt encoder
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

    all_prompts = EVAL_PROMPTS_12 + NICHE_ARTISTS_6

    # Generate all 5 arms x 18 prompts (resumable per image)
    for arm in ARMS:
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

    # Free GPU memory before scoring & bundle export
    del model, clip06, clip4b, vae, dm, na, conn, dm_params, conn_params, v11_bare_cpu, g2_ref, llm_ref, conn_ref
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    # Score pointwise + blind order-debiased H2H vs v6_clean_base (all 5 arms), plus best vs gem38b_a050 & gem_v3_29b
    print("\n=== Scoring Pointwise + Blind H2H via Gemini Decision-2 ===", flush=True)
    engine = DecisionRewardEngine(cache_path=Path("/tmp/ab38b_gem_x_deltamix_cache.sqlite"))
    summary: Dict[str, Any] = {
        "arms": [{"name": a.name, "desc": a.desc, "stem_w": list(a.stem_w), "g1_w": list(a.g1_w)} for a in ARMS],
        "audit": audit,
        "pointwise": {},
        "h2h": {},
    }

    for arm in ARMS:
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
        print(
            f"  [PW] {arm.name:18s} | ALL={pw_grp['all']['composite']:.4f} | "
            f"A={pw_grp['A_38b_hard']['composite']:.4f} (adh={pw_grp['A_38b_hard']['adh']:.3f}, 2D={pw_grp['A_38b_hard']['2d']:.3f}) | "
            f"B={pw_grp['B_daily_2d']['composite']:.4f} (2D={pw_grp['B_daily_2d']['2d']:.3f}, 2.5D={pw_grp['B_daily_2d']['d25_d']:.3f}, Anat={pw_grp['B_daily_2d']['anat_d']:.3f})",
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

    v6c_dir = prev_bench_imgs / "v6_clean_base"
    v3_29_dir = prev_bench_imgs / "gem_v3_29b"
    a050_dir = prev_v11_imgs / "gem38b_a050"

    if v6c_dir.exists():
        for arm in ARMS:
            _run_h2h(arm.name, out_dir / "images" / arm.name, "v6_clean_base", v6c_dir)

    # Pick winning arm by pointwise + 0.5 * H2H vs v6_clean_base
    def _rank_score(a: MixArm) -> float:
        pw = summary["pointwise"][a.name]["all"]["composite"]
        h2h_key = f"{a.name}_vs_v6_clean_base"
        margin = summary["h2h"][h2h_key]["all"]["mean_margin"] if h2h_key in summary["h2h"] else 0.0
        return pw + 0.5 * margin

    best_arm = max(ARMS, key=_rank_score)
    summary["best_arm"] = best_arm.name
    summary["best_arm_desc"] = best_arm.desc

    if a050_dir.exists():
        _run_h2h(best_arm.name, out_dir / "images" / best_arm.name, "gem38b_a050", a050_dir)
    if v3_29_dir.exists():
        _run_h2h(best_arm.name, out_dir / "images" / best_arm.name, "gem_v3_29b", v3_29_dir)

    # Build visual comparison grids: Col 1 = v6_clean_base (or gem38b_a050 on niche), Cols 2..6 = 5 mix arms
    cols_ab: List[Tuple[str, Path]] = []
    if v6c_dir.exists():
        cols_ab.append(("v6_clean_base", v6c_dir))
    for arm in ARMS:
        cols_ab.append((arm.name, out_dir / "images" / arm.name))

    for grp_key, gname in (("A_38b_hard", "grid_mix_groupA.jpg"), ("B_daily_2d", "grid_mix_groupB.jpg")):
        rows_spec = [
            (it["id"], [(lbl, d / f"{it['id']}.png") for lbl, d in cols_ab])
            for it in EVAL_PROMPTS_12
            if it["group"] == grp_key
        ]
        make_grid(rows_spec, out_dir / gname, cell_w=320, cell_h=390)

    cols_niche: List[Tuple[str, Path]] = []
    if a050_dir.exists() and (a050_dir / f"{NICHE_ARTISTS_6[0]['id']}.png").exists():
        cols_niche.append(("gem38b_a050", a050_dir))
    for arm in ARMS:
        cols_niche.append((arm.name, out_dir / "images" / arm.name))

    make_grid(
        [(it["id"], [(lbl, d / f"{it['id']}.png") for lbl, d in cols_niche]) for it in NICHE_ARTISTS_6],
        out_dir / "grid_mix_niche.jpg",
        cell_w=320,
        cell_h=390,
    )

    # Export winning single-file 8.81 GB `anima.3-8B-v2` bundle (exact 1,358 keys + metadata preserved)
    print(f"\n=== Exporting winning single-file bundle [{best_arm.name}] ===", flush=True)
    with safe_open(str(v11_path), framework="pt", device="cpu") as f:
        v11_meta = dict(f.metadata() or {})
    v11_sd = load_file(str(v11_path), device="cpu")

    swapped_40 = 0
    copied_g2 = 0
    copied_nonblk = 0
    for k in list(v11_sd.keys()):
        bare_k = strip_prefix(k)
        if bare_k.startswith("llm_adapter.") or bare_k.startswith("anima_v2_connector.") or bare_k.startswith("pos_embedder."):
            continue
        m = _BLK_BARE_RE.match(bare_k)
        if m:
            i52 = int(m.group(1))
            if i52 in G2_52_BLOCKS:
                v11_sd[k] = v6_bare[bare_k].to(dtype=v11_sd[k].dtype).contiguous()
                copied_g2 += 1
            else:
                v11_sd[k] = blend_tensor(
                    best_arm,
                    i52,
                    v3_blocks_52[bare_k],
                    v6_bare[bare_k],
                    v11_sd[k],
                    dtype=v11_sd[k].dtype,
                ).contiguous()
                swapped_40 += 1
        elif bare_k in v6_bare:
            v11_sd[k] = v6_bare[bare_k].to(dtype=v11_sd[k].dtype).contiguous()
            copied_nonblk += 1

    assert swapped_40 == 800, f"Expected 800 mixed non-G2 tensors, got {swapped_40}"
    assert copied_g2 == 240, f"Expected 240 G2 tensors from V6_clean, got {copied_g2}"
    assert len(v11_sd) == 1358, f"Expected 1,358 bundle keys, got {len(v11_sd)}"

    v11_meta["anima_gem_mix_arm"] = best_arm.name
    v11_meta["anima_gem_mix_desc"] = best_arm.desc
    v11_meta["anima_gem_mix_stem_w"] = json.dumps(list(best_arm.stem_w))
    v11_meta["anima_gem_mix_g1_w"] = json.dumps(list(best_arm.g1_w))
    v11_meta["anima_gem_mix_sources"] = (
        "zamay/Anima-Gem-2.9B-v3 + _Luner_ (Ajax) DeltaMix 3.8 1.1 V6_clean + lylogummy/Anima-3.8B-v1.1"
    )

    export_p = out_dir / "export" / f"Anima-Gem-3.8B-v1-{best_arm.name}.safetensors"
    export_p.parent.mkdir(parents=True, exist_ok=True)
    save_file(v11_sd, str(export_p), metadata=v11_meta)

    summary["exported_bundle"] = str(export_p)
    summary["exported_bytes"] = export_p.stat().st_size
    summary["exported_counts"] = {
        "total_keys": len(v11_sd),
        "mixed_non_g2": swapped_40,
        "copied_g2_v6": copied_g2,
        "copied_non_block_v6": copied_nonblk,
    }
    summary["elapsed_min"] = round((time.time() - t0_all) / 60.0, 2)

    (out_dir / "ab_gem_x_deltamix_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"DONE in {summary['elapsed_min']}m! Winner: {best_arm.name} -> {export_p} "
        f"({export_p.stat().st_size / 1e9:.2f} GB, {len(v11_sd)} keys)",
        flush=True,
    )


if __name__ == "__main__":
    main()
