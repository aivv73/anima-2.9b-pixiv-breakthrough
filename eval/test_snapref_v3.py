"""End-to-end ComfyUI test of `ArcAnima/SnapRef` v3 (`0ppxnhximxr/snapref-v3`) on:
  1. `Anima-Gem-2.9B-v3-int8.safetensors` (stock 40-block + native INT8 support)
  2. `Anima-Gem-3.8B-v1.safetensors` (52-block `BASE_TO_38B` patch + Semantic Connector v2)

Tests all 4 signature SnapRef v3 modes:
  1. `C01_cafe`   (`cs` — Character & Style, same ref/prompt as Role-Ref-KV test)
  2. `C02_hoodie` (`char` — Character-only, letting Anima-Gem's pure 2D style lead)
  3. `TWO_CHARS`  (`cs` + `two_characters=True` — 2 distinct characters in 1 scene, zero masks)
  4. `STYLE_MIKU` (`style` — Starry watercolour art style transfer onto Hatsune Miku)

Saves individual PNGs, `grid_snapref_v3.jpg`, and `snapref_v3_summary.json`
to `--out-dir` (default: `/content/drive/MyDrive/anima_waifu_breakthrough/snapref_v3_test`).
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.connector_v2_bridge import load_anima38b_package

SNAPREF_WEIGHTS_REPO = "0ppxnhximxr/snapref-v3"
SNAPREF_ADAPTER_FILE = "snapref_v3.safetensors"
ROLE_REF_REPO = "AnticPan/Anima-Role-Ref-KV"

BASE_TO_38B: Tuple[int, ...] = (
    0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25,
    26, 29, 30, 33, 34, 37, 38, 41, 42, 45, 46, 49, 50, 51,
)

NEG_PROMPT = (
    "worst quality, low quality, score_1, score_2, score_3, "
    "blurry, jpeg artifacts, watermark, signature, bad anatomy, bad hands, extra fingers"
)

TEST_CASES: List[Dict[str, Any]] = [
    {
        "id": "C01_cafe_cs",
        "label": "1. Char+Style (cs)",
        "mode": "cs",
        "two_characters": False,
        "ref1": "assets/v2.0/references/N01.jpg",
        "ref2": None,
        "w": 832,
        "h": 1216,
        "seed": 20261106,
        "prompt": (
            "masterpiece, best quality, score_7, safe, 1girl, solo, upper body, "
            "sitting, looking at viewer, indoors, cafe, table, holding cup, warm lighting"
        ),
    },
    {
        "id": "C02_hoodie_char",
        "label": "2. Char-Only (char)",
        "mode": "char",
        "two_characters": False,
        "ref1": "assets/v2.0/references/N05.jpg",
        "ref2": None,
        "w": 832,
        "h": 1216,
        "seed": 20261106,
        "prompt": (
            "masterpiece, best quality, score_7, safe, 1girl, solo, upper body, "
            "standing, looking at viewer, blue hoodie, outdoors, sunny city street, buildings, day, crisp 2d anime"
        ),
    },
    {
        "id": "TWO_CHARS_winter",
        "label": "3. Two Characters (duo)",
        "mode": "cs",
        "two_characters": True,
        "ref1": "assets/v2.0/references/N01.jpg",
        "ref2": "assets/v3.0/references/E01-lineart-character.jpg",
        "w": 1152,
        "h": 896,
        "seed": 20261222,
        "prompt": (
            "masterpiece, best quality, score_7, safe, 2girls, cowboy shot, walking, "
            "side-by-side, looking at viewer, smile, snowing, winter, city street, lamppost, "
            "evening, twilight, warm lighting, depth of field"
        ),
    },
    {
        "id": "STYLE_miku",
        "label": "4. Style-Only (style)",
        "mode": "style",
        "two_characters": False,
        "ref1": "assets/v2.0/references/N05.jpg",
        "ref2": None,
        "w": 832,
        "h": 1216,
        "seed": 20261222,
        "prompt": (
            "masterpiece, best quality, score_7, safe, 1girl, solo, hatsune miku, "
            "long aqua twintails, aqua eyes, school uniform, white shirt, necktie, "
            "standing in a grand library, holding an open book, gentle smile, upper body"
        ),
    },
]


def pil_to_comfy_image(im: Image.Image) -> torch.Tensor:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


def tensor_to_pil(img_t: torch.Tensor) -> Image.Image:
    arr = (img_t[0].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr[:, :, :3])


def ensure_assets(comfy_dir: Path) -> Dict[str, Path]:
    te_dir = comfy_dir / "models" / "text_encoders"
    vae_dir = comfy_dir / "models" / "vae"
    lora_dir = comfy_dir / "models" / "loras"
    dm_dir = comfy_dir / "models" / "diffusion_models"
    for d in (te_dir, vae_dir, lora_dir, dm_dir):
        d.mkdir(parents=True, exist_ok=True)

    def _link(repo: str, filename: str, dst_dir: Path) -> Path:
        dst = dst_dir / Path(filename).name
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
        "snapref": _link(SNAPREF_WEIGHTS_REPO, SNAPREF_ADAPTER_FILE, lora_dir),
        "m29b": _link("zamay/Anima-Gem-2.9B", "Anima-Gem-2.9B-v3-int8.safetensors", dm_dir),
        "m38b": _link("zamay/Anima-Gem-3.8B", "Anima-Gem-3.8B-v1.safetensors", dm_dir),
    }

    # Sparse-clone only comfyui_nodes/snapref from ArcAnima/SnapRef (avoids downloading large repo assets)
    node_dir = comfy_dir / "custom_nodes" / "snapref"
    if not (node_dir / "__init__.py").exists():
        tmp_repo = Path("/tmp/snapref_sparse")
        if tmp_repo.exists():
            shutil.rmtree(tmp_repo)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
             "https://github.com/ArcAnima/SnapRef.git", str(tmp_repo)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(tmp_repo), "sparse-checkout", "set", "comfyui_nodes/snapref"],
            check=True,
        )
        if node_dir.exists():
            shutil.rmtree(node_dir)
        shutil.copytree(tmp_repo / "comfyui_nodes" / "snapref", node_dir)
        shutil.rmtree(tmp_repo)
    paths["snapref_node_dir"] = node_dir
    return paths


def load_snapref_with_38b_patch(node_dir: Path):
    """Import SnapRef ComfyUI node and patch `_adapter_block_map` for 52-block Anima 3.8B."""
    pkg_name = "snapref_custom_pkg"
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

    orig_map = mod._adapter_block_map

    def patched_map(indices, model):
        idx_set = set(indices)
        if isinstance(model, mod.AnimaModel) and len(model.blocks) == 52 and idx_set == set(range(28)):
            return BASE_TO_38B
        return orig_map(indices, model)

    mod._adapter_block_map = patched_map
    return mod.SnapRef


def load_ref_images() -> Dict[str, Image.Image]:
    out: Dict[str, Image.Image] = {}
    for c in TEST_CASES:
        for k in ("ref1", "ref2"):
            rel = c.get(k)
            if rel and rel not in out:
                out[rel] = Image.open(hf_hub_download(ROLE_REF_REPO, rel)).convert("RGB")
    return out


def make_ref_panel(im1: Image.Image, im2: Optional[Image.Image], box_w: int, box_h: int) -> Image.Image:
    box = Image.new("RGB", (box_w, box_h), (20, 24, 32))
    if im2 is None:
        s = min(box_w / im1.width, box_h / im1.height)
        nw, nh = int(round(im1.width * s)), int(round(im1.height * s))
        box.paste(im1.resize((nw, nh), Image.Resampling.LANCZOS), ((box_w - nw) // 2, (box_h - nh) // 2))
        return box
    # Two characters: place side-by-side in the reference column
    gap = 8
    half_w = (box_w - gap) // 2
    for idx, im in enumerate((im1, im2)):
        s = min(half_w / im.width, box_h / im.height)
        nw, nh = int(round(im.width * s)), int(round(im.height * s))
        x0 = idx * (half_w + gap) + (half_w - nw) // 2
        y0 = (box_h - nh) // 2
        box.paste(im.resize((nw, nh), Image.Resampling.LANCZOS), (x0, y0))
    return box


def build_grid(
    refs: Dict[str, Image.Image],
    res_29b: Dict[str, Image.Image],
    res_38b: Dict[str, Image.Image],
    t_29b: Dict[str, float],
    t_38b: Dict[str, float],
    out_path: Path,
    col_w: int = 480,
) -> None:
    pad, hdr = 14, 34
    row_blocks = []
    for c in TEST_CASES:
        cid = c["id"]
        im_29 = res_29b[cid]
        im_38 = res_38b[cid]
        target_h = int(round(im_29.height * (col_w / im_29.width)))
        ref_panel = make_ref_panel(refs[c["ref1"]], refs[c["ref2"]] if c["ref2"] else None, col_w, target_h)
        cells = [
            (f"{c['label']} | Ref", ref_panel),
            (f"2.9B-v3-int8 ({t_29b[cid]}s)", im_29.resize((col_w, target_h), Image.Resampling.LANCZOS)),
            (f"3.8B-v1 52L ({t_38b[cid]}s)", im_38.resize((col_w, target_h), Image.Resampling.LANCZOS)),
        ]
        row_blocks.append((target_h, cells))

    total_w = pad + 3 * (col_w + pad)
    total_h = pad + sum(hdr + h + pad for h, _ in row_blocks)
    canvas = Image.new("RGB", (total_w, total_h), (12, 15, 20))
    draw = ImageDraw.Draw(canvas)

    y = pad
    for h, cells in row_blocks:
        for col, (lbl, box) in enumerate(cells):
            x = pad + col * (col_w + pad)
            draw.text((x + 6, y + 9), lbl, fill=(235, 240, 248))
            canvas.paste(box, (x, y + hdr))
        y += hdr + h + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=93)
    print(f"  Saved grid -> {out_path}", flush=True)


def run_29b(comfy_dir: Path, SnapRefCls: Any, refs: Dict[str, Image.Image], out_dir: Path):
    import comfy.model_management as mm
    import comfy.sd
    import nodes

    print("\n================ SUITE 1: SnapRef v3 on Anima-Gem-2.9B-v3-int8 (40L Stock) ================", flush=True)
    clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
    vae = nodes.VAELoader().load_vae("qwen_image_vae.safetensors")[0]
    ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()
    snap = SnapRefCls()

    conds = {}
    with torch.inference_mode():
        neg = ce.encode(clip06, NEG_PROMPT)[0]
        for c in TEST_CASES:
            conds[c["id"]] = (ce.encode(clip06, c["prompt"])[0], neg)

    ckpt = comfy_dir / "models" / "diffusion_models" / "Anima-Gem-2.9B-v3-int8.safetensors"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = comfy.sd.load_diffusion_model(str(ckpt))
    n_qt = sum(1 for _, m in model.model.diffusion_model.named_modules() if hasattr(m, "quant_format") and m.quant_format)
    print(f"  Loaded 2.9B-v3-int8 | blocks={len(model.model.diffusion_model.blocks)} | quantized_modules={n_qt}", flush=True)

    results: Dict[str, Image.Image] = {}
    times: Dict[str, float] = {}

    with torch.inference_mode():
        for c in TEST_CASES:
            cid = c["id"]
            pos, neg_c = conds[cid]
            im1 = pil_to_comfy_image(refs[c["ref1"]])
            im2 = pil_to_comfy_image(refs[c["ref2"]]) if c["ref2"] else None

            patched = snap.apply(
                model=model,
                clip=clip06,
                vae=vae,
                image=im1,
                adapter=SNAPREF_ADAPTER_FILE,
                mode=c["mode"],
                ref_in_uncond=False,
                ref_megapixels=1.0,
                strength=0.0,
                ref_caption="",
                image_2=im2,
                multi_layout="separate",
                fidelity=1.0,
                two_characters=c["two_characters"],
            )[0]

            lat = {"samples": torch.zeros([1, 16, c["h"] // 8, c["w"] // 8])}
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            samp = ks.sample(patched, c["seed"], 28, 4.5, "euler", "simple", pos, neg_c, lat, denoise=1.0)[0]
            torch.cuda.synchronize()
            dt = round(time.perf_counter() - t0, 2)

            im = tensor_to_pil(vd.decode(vae, samp)[0])
            results[cid] = im
            times[cid] = dt
            p = out_dir / "images" / "29b_int8" / f"{cid}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            im.save(p)
            print(f"  [2.9B-int8 | {cid}] {dt:.2f}s -> {p.name}", flush=True)

    peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(f"  [2.9B-int8] peak_vram={peak_gb:.2f} GB", flush=True)

    del model, clip06, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()
    gc.collect()
    return results, {"quantized_modules": n_qt, "peak_vram_gb": peak_gb, "cases": times}


def run_38b(comfy_dir: Path, SnapRefCls: Any, refs: Dict[str, Image.Image], out_dir: Path):
    import comfy.model_management as mm
    import nodes

    print("\n================ SUITE 2: SnapRef v3 on Anima-Gem-3.8B-v1 (52L Patched) ================", flush=True)
    pkg = load_anima38b_package(comfy_dir)
    v2_mod = sys.modules[f"{pkg.__name__}.v2"]
    prompt_mod = sys.modules[f"{pkg.__name__}.prompt"]
    runtime_mod = sys.modules[f"{pkg.__name__}.semantic_v2_runtime"]
    AnimaQwen35Loader = pkg.NODE_CLASS_MAPPINGS["AnimaQwen35Loader"]

    clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
    clip4b = AnimaQwen35Loader().load_clip("qwen35_4b.safetensors")[0]
    vae = nodes.VAELoader().load_vae("qwen_image_vae.safetensors")[0]
    ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()
    snap = SnapRefCls()

    raw_cache = {}
    with torch.inference_mode():
        UnifiedPrompt = prompt_mod.AnimaQwen35UnifiedPrompt
        neg = ce.encode(clip06, NEG_PROMPT)[0]
        for c in TEST_CASES:
            native = UnifiedPrompt._encode_native(clip06, c["prompt"])
            sem_states, sem_mask = UnifiedPrompt._encode_semantic_layers(clip4b, c["prompt"])
            sem_states_cpu = [t.cpu() if torch.is_tensor(t) else t for t in sem_states] if isinstance(sem_states, list) else sem_states.cpu()
            sem_mask_cpu = sem_mask.cpu() if torch.is_tensor(sem_mask) else sem_mask
            raw_cache[c["id"]] = (native, sem_states_cpu, sem_mask_cpu, neg)
    del clip4b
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
        for c in TEST_CASES:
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
    times: Dict[str, float] = {}

    with torch.inference_mode():
        for c in TEST_CASES:
            cid = c["id"]
            pos, neg_c = conds[cid]
            im1 = pil_to_comfy_image(refs[c["ref1"]])
            im2 = pil_to_comfy_image(refs[c["ref2"]]) if c["ref2"] else None

            patched = snap.apply(
                model=model,
                clip=clip06,
                vae=vae,
                image=im1,
                adapter=SNAPREF_ADAPTER_FILE,
                mode=c["mode"],
                ref_in_uncond=False,
                ref_megapixels=1.0,
                strength=0.0,
                ref_caption="",
                image_2=im2,
                multi_layout="separate",
                fidelity=1.0,
                two_characters=c["two_characters"],
            )[0]

            lat = {"samples": torch.zeros([1, 16, c["h"] // 8, c["w"] // 8])}
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            samp = ks.sample(patched, c["seed"], 28, 4.5, "euler", "simple", pos, neg_c, lat, denoise=1.0)[0]
            torch.cuda.synchronize()
            dt = round(time.perf_counter() - t0, 2)

            im = tensor_to_pil(vd.decode(vae, samp)[0])
            results[cid] = im
            times[cid] = dt
            p = out_dir / "images" / "38b_v1" / f"{cid}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            im.save(p)
            print(f"  [3.8B-v1 | {cid}] {dt:.2f}s -> {p.name}", flush=True)

    peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print(f"  [3.8B-v1] peak_vram={peak_gb:.2f} GB", flush=True)

    del model, clip06, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()
    gc.collect()
    return results, {"blocks": len(dm.blocks), "peak_vram_gb": peak_gb, "cases": times}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-dir", type=str, default="/content/ComfyUI")
    ap.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/anima_waifu_breakthrough/snapref_v3_test")
    args = ap.parse_args()

    comfy_dir = Path(args.comfy_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if str(comfy_dir) not in sys.path:
        sys.path.insert(0, str(comfy_dir))
    os.chdir(str(comfy_dir))

    print(f"[Setup] GPU: {torch.cuda.get_device_name(0)}", flush=True)
    paths = ensure_assets(comfy_dir)
    refs = load_ref_images()
    SnapRefCls = load_snapref_with_38b_patch(paths["snapref_node_dir"])

    t_all = time.perf_counter()
    res_29b, stats_29b = run_29b(comfy_dir, SnapRefCls, refs, out_dir)
    res_38b, stats_38b = run_38b(comfy_dir, SnapRefCls, refs, out_dir)

    build_grid(refs, res_29b, res_38b, stats_29b["cases"], stats_38b["cases"], out_dir / "grid_snapref_v3.jpg")

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "anima_gem_29b_v3_int8": stats_29b,
        "anima_gem_38b_v1": stats_38b,
    }
    (out_dir / "snapref_v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ DONE ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
