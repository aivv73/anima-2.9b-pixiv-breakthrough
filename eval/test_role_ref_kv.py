"""End-to-end ComfyUI test of `AnticPan/Anima-Role-Ref-KV` (v2.0 & v3.1) on:
  1. `Anima-Gem-2.9B-v3-int8.safetensors` (stock 40-block + native INT8 support)
  2. `Anima-Gem-3.8B-v1.safetensors` (52-block `BASE_TO_38B` patch + Semantic Connector v2)

Tests:
  - Character-only (2 official cases: C01_cafe, C02_hoodie) with BOTH `v2.0` and `v3.1`
  - Character + Pose (2 official cases: E01_lineart, E03_illustration) with `v3.1`

Saves individual PNGs, `grid_char_only.jpg`, `grid_pose_ref.jpg`, and `role_ref_kv_summary.json`
to `--out-dir` (default: `/content/drive/MyDrive/anima_waifu_breakthrough/role_ref_kv_test`).
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.connector_v2_bridge import load_anima38b_package

ROLE_REF_REPO = "AnticPan/Anima-Role-Ref-KV"

# Verified 28 -> 40 -> 52 block expansion mapping (Anima 2B stem inside 52-layer Anima 3.8B)
BASE_TO_38B: Tuple[int, ...] = (
    0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25,
    26, 29, 30, 33, 34, 37, 38, 41, 42, 45, 46, 49, 50, 51,
)

NEG_PROMPT = (
    "worst quality, low quality, score_1, score_2, score_3, "
    "artist name, blurry, jpeg artifacts, chromatic aberration"
)

CHAR_CASES: List[Dict[str, Any]] = [
    {
        "id": "C01_cafe",
        "ref_file": "assets/v2.0/references/N01.jpg",
        "w": 832,
        "h": 1216,
        "seed": 20261106,
        "prompt": (
            "highres, safe, 1girl, solo, upper body, sitting, looking at viewer, "
            "indoors, cafe, table, holding cup, warm lighting"
        ),
    },
    {
        "id": "C02_hoodie",
        "ref_file": "assets/v2.0/references/N05.jpg",
        "w": 832,
        "h": 1216,
        "seed": 20261106,
        "prompt": (
            "highres, safe, 1girl, solo, upper body, standing, looking at viewer, "
            "hoodie, outdoors, city, street, building, day"
        ),
    },
]

POSE_CASES: List[Dict[str, Any]] = [
    {
        "id": "E01_lineart",
        "ref_file": "assets/v3.0/references/E01-lineart-character.jpg",
        "pose_file": "assets/v3.0/poses/E01-lineart-pose.png",
        "w": 768,
        "h": 1344,
        "seed": 8,
        "prompt": (
            "highres, safe, 1girl, solo, medium breasts, dress, black dress, gloves, "
            "fishnet thighhighs, thighhighs, black gloves, off-shoulder dress, bow, "
            "black bow, asymmetrical legwear, hair bow, corset, grin, looking at viewer, "
            "outdoors, city, street, day, full body, standing, arms up"
        ),
    },
    {
        "id": "E03_illustration",
        "ref_file": "assets/v3.0/references/E03-illustration-character.jpg",
        "pose_file": "assets/v3.0/poses/E03-illustration-pose.png",
        "w": 832,
        "h": 1216,
        "seed": 8,
        "prompt": (
            "highres, safe, 1girl, solo, medium breasts, thighhighs, shorts, black shorts, "
            "hair bow, black bow, high-waist shorts, bow, hairband, black thighhighs, "
            "shoes, torn thighhighs, high heels, smile, looking at viewer, outdoors, "
            "city, street, day, full body, standing, arms up"
        ),
    },
]


def pil_to_comfy_image(im: Image.Image) -> torch.Tensor:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


def tensor_to_pil(img_t: torch.Tensor) -> Image.Image:
    arr = (img_t[0].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr[:, :, :3])


def ensure_shared_comfy_files(comfy_dir: Path) -> Dict[str, Path]:
    te_dir = comfy_dir / "models" / "text_encoders"
    vae_dir = comfy_dir / "models" / "vae"
    lora_dir = comfy_dir / "models" / "loras"
    dm_dir = comfy_dir / "models" / "diffusion_models"
    for d in (te_dir, vae_dir, lora_dir, dm_dir):
        d.mkdir(parents=True, exist_ok=True)

    def _link(repo: str, filename: str, dst_dir: Path, dst_name: Optional[str] = None) -> Path:
        dst = dst_dir / (dst_name or Path(filename).name)
        if dst.exists() and dst.stat().st_size > 1000:
            return dst
        src = Path(hf_hub_download(repo, filename))
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src)
        return dst

    paths = {
        "qwen06": _link("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors", te_dir),
        "qwen4b": _link("lylogummy/Anima-3.8B", "text_encoders/qwen35_4b.safetensors", te_dir),
        "vae": _link("circlestone-labs/Anima", "split_files/vae/qwen_image_vae.safetensors", vae_dir),
        "kv_v2": _link(ROLE_REF_REPO, "comfy/anima-role-ref-kv-v2.0.safetensors", lora_dir),
        "kv_v31": _link(ROLE_REF_REPO, "comfy/anima-role-ref-kv-v3.1.safetensors", lora_dir),
        "m29b": _link("zamay/Anima-Gem-2.9B", "Anima-Gem-2.9B-v3-int8.safetensors", dm_dir),
        "m38b": _link("zamay/Anima-Gem-3.8B", "Anima-Gem-3.8B-v1.safetensors", dm_dir),
    }

    # Download Role-Ref-KV ComfyUI node files
    node_dir = comfy_dir / "custom_nodes" / "anima-role-ref-kv"
    snap = Path(snapshot_download(ROLE_REF_REPO, allow_patterns=["comfyui/*"]))
    if node_dir.exists():
        shutil.rmtree(node_dir)
    shutil.copytree(snap / "comfyui", node_dir)
    paths["role_ref_node_dir"] = node_dir
    return paths


def load_role_ref_package_with_38b_patch(node_dir: Path):
    """Import `anima-role-ref-kv` and patch `native.py` + `apply.py` to support 52-block Anima 3.8B."""
    pkg_name = "anima_role_ref_kv_custom"
    if pkg_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            str(node_dir / "__init__.py"),
            submodule_search_locations=[str(node_dir)],
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = mod
        spec.loader.exec_module(mod)
    else:
        mod = sys.modules[pkg_name]

    native_mod = sys.modules[f"{pkg_name}.native"]
    apply_mod = sys.modules[f"{pkg_name}.apply"]

    orig_validate_model = native_mod.validate_model
    orig_adapt_block_layout = native_mod.adapt_block_layout

    def patched_validate_model(net):
        if hasattr(net, "llm_adapter") and len(getattr(net, "blocks", ())) == 52:
            return
        return orig_validate_model(net)

    def patched_adapt_block_layout(weights, block_count):
        if block_count != 52:
            return orig_adapt_block_layout(weights, block_count)
        blocks = {int(m.group(1)) for key in weights if (m := native_mod._COMFY_BLOCK.match(key))}
        if blocks == set(range(28)):
            mapped = {}
            for key, value in weights.items():
                match = native_mod._COMFY_BLOCK.match(key)
                if match is not None:
                    key = f"diffusion_model.blocks.{BASE_TO_38B[int(match.group(1))]}." + key[match.end():]
                mapped[key] = value
            return mapped, BASE_TO_38B
        if blocks == set(BASE_TO_38B):
            return weights, BASE_TO_38B
        if blocks == set(range(52)):
            return weights, range(52)
        raise ValueError(f"Unsupported 52-block adapter layout: {sorted(blocks)[:8]}...")

    native_mod.validate_model = patched_validate_model
    apply_mod.validate_model = patched_validate_model
    native_mod.adapt_block_layout = patched_adapt_block_layout
    return apply_mod.AnimaRoleRefKVApply


def load_ref_images() -> Dict[str, Image.Image]:
    out: Dict[str, Image.Image] = {}
    for c in CHAR_CASES + POSE_CASES:
        for k in ("ref_file", "pose_file"):
            rel = c.get(k)
            if rel and rel not in out:
                p = hf_hub_download(ROLE_REF_REPO, rel)
                out[rel] = Image.open(p).convert("RGB")
    return out


def build_grid(
    rows: List[Tuple[str, List[Tuple[str, Image.Image]]]],
    out_path: Path,
    col_w: int = 440,
) -> None:
    pad, hdr = 12, 34
    n_cols = len(rows[0][1])
    row_hs: List[int] = []
    resized_rows: List[List[Tuple[str, Image.Image]]] = []

    for row_title, cells in rows:
        # Target height determined by generated columns (last cell)
        ref_gen = cells[-1][1]
        target_h = int(round(ref_gen.height * (col_w / ref_gen.width)))
        row_hs.append(target_h)
        r_cells = []
        for lbl, im in cells:
            # Fit inside (col_w, target_h) preserving aspect ratio on dark canvas
            scale = min(col_w / im.width, target_h / im.height)
            nw, nh = int(round(im.width * scale)), int(round(im.height * scale))
            im_r = im.resize((nw, nh), Image.Resampling.LANCZOS)
            box = Image.new("RGB", (col_w, target_h), (20, 24, 32))
            box.paste(im_r, ((col_w - nw) // 2, (target_h - nh) // 2))
            r_cells.append((lbl, box))
        resized_rows.append(r_cells)

    total_w = pad + n_cols * (col_w + pad)
    total_h = pad + sum(hdr + h + pad for h in row_hs)
    canvas = Image.new("RGB", (total_w, total_h), (12, 15, 20))
    draw = ImageDraw.Draw(canvas)

    y = pad
    for (row_title, _), r_cells, h in zip(rows, resized_rows, row_hs):
        for c, (lbl, box) in enumerate(r_cells):
            x = pad + c * (col_w + pad)
            text = f"{row_title} | {lbl}" if c == 0 else lbl
            draw.text((x + 6, y + 9), text, fill=(235, 240, 248))
            canvas.paste(box, (x, y + hdr))
        y += hdr + h + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=93)
    print(f"  Saved grid -> {out_path}", flush=True)


def run_29b_suite(
    comfy_dir: Path,
    ApplyNodeCls: Any,
    refs: Dict[str, Image.Image],
    out_dir: Path,
) -> Tuple[Dict[str, Image.Image], Dict[str, Any]]:
    import comfy.model_management as mm
    import comfy.sd
    import nodes

    print("\n================ SUITE 1: Anima-Gem-2.9B-v3-int8 (40L Native) ================", flush=True)
    clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
    vae = nodes.VAELoader().load_vae("qwen_image_vae.safetensors")[0]
    ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()
    apply_node = ApplyNodeCls()

    conds = {}
    with torch.inference_mode():
        neg = ce.encode(clip06, NEG_PROMPT)[0]
        for c in CHAR_CASES + POSE_CASES:
            conds[c["id"]] = (ce.encode(clip06, c["prompt"])[0], neg)
    mm.unload_all_models()
    mm.soft_empty_cache()

    ckpt = comfy_dir / "models" / "diffusion_models" / "Anima-Gem-2.9B-v3-int8.safetensors"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = comfy.sd.load_diffusion_model(str(ckpt))
    n_qt = sum(1 for _, m in model.model.diffusion_model.named_modules() if hasattr(m, "quant_format") and m.quant_format)
    print(f"  Loaded 2.9B-v3-int8 | blocks={len(model.model.diffusion_model.blocks)} | quantized_modules={n_qt}", flush=True)

    results: Dict[str, Image.Image] = {}
    timings: Dict[str, Any] = {"quantized_modules": n_qt, "cases": {}}

    jobs = [
        ("C01_cafe", "v2.0", "anima-role-ref-kv-v2.0.safetensors", CHAR_CASES[0], False),
        ("C01_cafe", "v3.1", "anima-role-ref-kv-v3.1.safetensors", CHAR_CASES[0], False),
        ("C02_hoodie", "v2.0", "anima-role-ref-kv-v2.0.safetensors", CHAR_CASES[1], False),
        ("C02_hoodie", "v3.1", "anima-role-ref-kv-v3.1.safetensors", CHAR_CASES[1], False),
        ("E01_lineart", "v3.1", "anima-role-ref-kv-v3.1.safetensors", POSE_CASES[0], True),
        ("E03_illustration", "v3.1", "anima-role-ref-kv-v3.1.safetensors", POSE_CASES[1], True),
    ]

    with torch.inference_mode():
        for cid, ver, adapter_name, spec, use_pose in jobs:
            key = f"{cid}__{ver}"
            pos, neg_c = conds[cid]
            ref_t = pil_to_comfy_image(refs[spec["ref_file"]])
            pose_t = pil_to_comfy_image(refs[spec["pose_file"]]) if use_pose else None

            patched = apply_node.apply(
                model=model,
                vae=vae,
                image=ref_t,
                adapter=adapter_name,
                inject="cond only",
                ref_megapixels=0.5625,
                sigma="auto",
                strength=1.0,
                pose_image=pose_t,
                backend="native",
            )[0]

            lat = {"samples": torch.zeros([1, 16, spec["h"] // 8, spec["w"] // 8])}
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            samp = ks.sample(patched, spec["seed"], 28, 4.0, "euler", "simple", pos, neg_c, lat, denoise=1.0)[0]
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            im = tensor_to_pil(vd.decode(vae, samp)[0])
            results[key] = im
            save_p = out_dir / "images" / "29b_int8" / f"{key}.png"
            save_p.parent.mkdir(parents=True, exist_ok=True)
            im.save(save_p)
            timings["cases"][key] = round(dt, 2)
            print(f"  [2.9B-int8 | {key}] {dt:.2f}s -> {save_p.name}", flush=True)

    timings["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(f"  [2.9B-int8] peak_vram={timings['peak_vram_gb']:.2f} GB", flush=True)

    del model, clip06, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()
    gc.collect()
    return results, timings


def run_38b_suite(
    comfy_dir: Path,
    ApplyNodeCls: Any,
    refs: Dict[str, Image.Image],
    out_dir: Path,
) -> Tuple[Dict[str, Image.Image], Dict[str, Any]]:
    import comfy.model_management as mm
    import nodes

    print("\n================ SUITE 2: Anima-Gem-3.8B-v1 (52L BASE_TO_38B Patched) ================", flush=True)
    pkg = load_anima38b_package(comfy_dir)
    v2_mod = sys.modules[f"{pkg.__name__}.v2"]
    prompt_mod = sys.modules[f"{pkg.__name__}.prompt"]
    runtime_mod = sys.modules[f"{pkg.__name__}.semantic_v2_runtime"]
    AnimaQwen35Loader = pkg.NODE_CLASS_MAPPINGS["AnimaQwen35Loader"]

    clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
    clip4b = AnimaQwen35Loader().load_clip("qwen35_4b.safetensors")[0]
    vae = nodes.VAELoader().load_vae("qwen_image_vae.safetensors")[0]
    ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()
    apply_node = ApplyNodeCls()

    raw_cache = {}
    with torch.inference_mode():
        UnifiedPrompt = prompt_mod.AnimaQwen35UnifiedPrompt
        neg = ce.encode(clip06, NEG_PROMPT)[0]
        for c in CHAR_CASES + POSE_CASES:
            native = UnifiedPrompt._encode_native(clip06, c["prompt"])
            sem_states, sem_mask = UnifiedPrompt._encode_semantic_layers(clip4b, c["prompt"])
            sem_states_cpu = [t.cpu() if torch.is_tensor(t) else t for t in sem_states] if isinstance(sem_states, list) else sem_states.cpu()
            sem_mask_cpu = sem_mask.cpu() if torch.is_tensor(sem_mask) else sem_mask
            raw_cache[c["id"]] = (native, sem_states_cpu, sem_mask_cpu, neg)
    mm.unload_all_models()
    mm.soft_empty_cache()

    ckpt = comfy_dir / "models" / "diffusion_models" / "Anima-Gem-3.8B-v1.safetensors"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = v2_mod.load_bundled_v2_model(str(ckpt), disable_dynamic=True)
    dm = model.model.diffusion_model
    na, conn = dm.llm_adapter, dm.anima_v2_connector
    print(f"  Loaded 3.8B-v1 | blocks={len(dm.blocks)}", flush=True)

    conds = {}
    with torch.inference_mode():
        for c in CHAR_CASES + POSE_CASES:
            native, sem_states, sem_mask, neg_c = raw_cache[c["id"]]
            native_source, native_meta = native[0]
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
                checkpoint_path=ckpt.name,
            )
            conds[c["id"]] = (expanded, neg_c)

    results: Dict[str, Image.Image] = {}
    timings: Dict[str, Any] = {"blocks": len(dm.blocks), "cases": {}}

    jobs = [
        ("C01_cafe", "v2.0", "anima-role-ref-kv-v2.0.safetensors", CHAR_CASES[0], False),
        ("C01_cafe", "v3.1", "anima-role-ref-kv-v3.1.safetensors", CHAR_CASES[0], False),
        ("C02_hoodie", "v2.0", "anima-role-ref-kv-v2.0.safetensors", CHAR_CASES[1], False),
        ("C02_hoodie", "v3.1", "anima-role-ref-kv-v3.1.safetensors", CHAR_CASES[1], False),
        ("E01_lineart", "v3.1", "anima-role-ref-kv-v3.1.safetensors", POSE_CASES[0], True),
        ("E03_illustration", "v3.1", "anima-role-ref-kv-v3.1.safetensors", POSE_CASES[1], True),
    ]

    with torch.inference_mode():
        for cid, ver, adapter_name, spec, use_pose in jobs:
            key = f"{cid}__{ver}"
            pos, neg_c = conds[cid]
            ref_t = pil_to_comfy_image(refs[spec["ref_file"]])
            pose_t = pil_to_comfy_image(refs[spec["pose_file"]]) if use_pose else None

            patched = apply_node.apply(
                model=model,
                vae=vae,
                image=ref_t,
                adapter=adapter_name,
                inject="cond only",
                ref_megapixels=0.5625,
                sigma="auto",
                strength=1.0,
                pose_image=pose_t,
                backend="native",
            )[0]

            lat = {"samples": torch.zeros([1, 16, spec["h"] // 8, spec["w"] // 8])}
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            samp = ks.sample(patched, spec["seed"], 28, 4.0, "euler", "simple", pos, neg_c, lat, denoise=1.0)[0]
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            im = tensor_to_pil(vd.decode(vae, samp)[0])
            results[key] = im
            save_p = out_dir / "images" / "38b_v1" / f"{key}.png"
            save_p.parent.mkdir(parents=True, exist_ok=True)
            im.save(save_p)
            timings["cases"][key] = round(dt, 2)
            print(f"  [3.8B-v1 | {key}] {dt:.2f}s -> {save_p.name}", flush=True)

    timings["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(f"  [3.8B-v1] peak_vram={timings['peak_vram_gb']:.2f} GB", flush=True)

    del model, clip06, clip4b, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()
    gc.collect()
    return results, timings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-dir", type=str, default="/content/ComfyUI")
    ap.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/anima_waifu_breakthrough/role_ref_kv_test")
    args = ap.parse_args()

    comfy_dir = Path(args.comfy_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if str(comfy_dir) not in sys.path:
        sys.path.insert(0, str(comfy_dir))
    os.chdir(str(comfy_dir))

    print(f"[Setup] GPU: {torch.cuda.get_device_name(0)}", flush=True)
    paths = ensure_shared_comfy_files(comfy_dir)
    refs = load_ref_images()
    ApplyNodeCls = load_role_ref_package_with_38b_patch(paths["role_ref_node_dir"])

    t_all = time.perf_counter()
    res_29b, stats_29b = run_29b_suite(comfy_dir, ApplyNodeCls, refs, out_dir)
    res_38b, stats_38b = run_38b_suite(comfy_dir, ApplyNodeCls, refs, out_dir)

    # Build Grid 1: Character-only (2 rows x 5 cols)
    char_rows = []
    for c in CHAR_CASES:
        cid = c["id"]
        char_rows.append((
            cid,
            [
                ("Reference", refs[c["ref_file"]]),
                (f"2.9B-int8 + v2.0 ({stats_29b['cases'][cid + '__v2.0']}s)", res_29b[f"{cid}__v2.0"]),
                (f"2.9B-int8 + v3.1 ({stats_29b['cases'][cid + '__v3.1']}s)", res_29b[f"{cid}__v3.1"]),
                (f"3.8B-v1 + v2.0 ({stats_38b['cases'][cid + '__v2.0']}s)", res_38b[f"{cid}__v2.0"]),
                (f"3.8B-v1 + v3.1 ({stats_38b['cases'][cid + '__v3.1']}s)", res_38b[f"{cid}__v3.1"]),
            ],
        ))
    build_grid(char_rows, out_dir / "grid_char_only.jpg", col_w=440)

    # Build Grid 2: Character + Pose (2 rows x 4 cols)
    pose_rows = []
    for c in POSE_CASES:
        cid = c["id"]
        pose_rows.append((
            cid,
            [
                ("Char Ref", refs[c["ref_file"]]),
                ("Pose Ref", refs[c["pose_file"]]),
                (f"2.9B-int8 + v3.1 ({stats_29b['cases'][cid + '__v3.1']}s)", res_29b[f"{cid}__v3.1"]),
                (f"3.8B-v1 + v3.1 ({stats_38b['cases'][cid + '__v3.1']}s)", res_38b[f"{cid}__v3.1"]),
            ],
        ))
    build_grid(pose_rows, out_dir / "grid_pose_ref.jpg", col_w=460)

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "anima_gem_29b_v3_int8": stats_29b,
        "anima_gem_38b_v1": stats_38b,
    }
    (out_dir / "role_ref_kv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ DONE ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
