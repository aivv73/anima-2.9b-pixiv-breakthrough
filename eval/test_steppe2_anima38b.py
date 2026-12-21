"""4-Minute A/B Test of TensorForger Steppe 2.0 (`AyVAE-2D` + `Wan2.1->AyVAE-2D` + `Steppe-AyVAE-2D 500M 2x`)
directly on Anima-Gem-3.8B v1 (`ta_gem65_v645`) latents!

Compares 4 decode/upscale paths from the EXACT SAME Anima-Gem-3.8B latent on 6 diverse showcase prompts:
  1. `wan21_1x`        : Native `qwen_image_vae.safetensors` decode (1MP baseline)
  2. `ayvae_1x`        : `Steppe-Wan2.1-to-AyVAE-2D (100M 1-step)` -> `AyVAE-2D (high)` decode (1MP)
  3. `wan21_steppe_2x` : `Steppe-Wan2.1 (200M 1-step)` 2x latent upscale -> `qwen_image_vae` decode (4MP)
  4. `ayvae_steppe_2x` : `Wan2.1->AyVAE-2D (1-step)` -> `Steppe-AyVAE-2D (500M 1-step)` 2x -> `AyVAE-2D (high)` (4MP)

Outputs to `MyDrive/anima_waifu_breakthrough/v38b_steppe2_test/`:
  - Full-res PNGs (including 4MP 2x outputs!)
  - `grid_steppe2_full.jpg`  (4-col full frames)
  - `grid_steppe2_crops.jpg` (1:1 native 4MP pixel zoom crops comparing Lanczos 2x vs AyVAE 1x vs Wan2.1-Steppe 2x vs Steppe 2.0 AyVAE 2x)
  - `steppe2_summary.json`   (timings, sharpness/HF metrics, Gemini Decision-2 pointwise + blind H2H)
"""

from __future__ import annotations

import concurrent.futures
import gc
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.ab_38b_final_showdown_24 import PROMPTS_24
from reward.decision_reward import DecisionRewardEngine
from train.run_38b_polish import load_bundled_comfy_stack
from train.run_38b_v1 import make_grid

SELECTED_IDS = [
    "L01_signs",
    "D01_nitro_fuel",
    "D02_frieren_miku_fern",
    "D05_bare_portrait",
    "D07_mikapikazo_skate",
    "D08_ask_conservatory",
]
# Custom crop centers (cx_frac, cy_frac) targeting faces/text on each prompt at 4MP
CROP_CENTERS: Dict[str, Tuple[float, float]] = {
    "L01_signs": (0.48, 0.30),
    "D01_nitro_fuel": (0.50, 0.55),
    "D02_frieren_miku_fern": (0.50, 0.35),
    "D05_bare_portrait": (0.50, 0.42),
    "D07_mikapikazo_skate": (0.48, 0.35),
    "D08_ask_conservatory": (0.46, 0.32),
}


def load_steppe_package(comfy_dir: Path, pkg_name: str = "comfyui_steppe"):
    node_dir = comfy_dir / "custom_nodes" / "ComfyUI-Steppe"
    assert (node_dir / "__init__.py").exists(), f"ComfyUI-Steppe not found at {node_dir}"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(node_dir / "__init__.py"),
        submodule_search_locations=[str(node_dir)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


def tensor_to_pil(img_t: torch.Tensor) -> Image.Image:
    arr = (img_t[0].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr[:, :, :3])


def laplacian_sharpness(im: Image.Image) -> float:
    g = np.asarray(im.convert("L"), dtype=np.float32)
    lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(np.mean(np.abs(lap)))


def build_crop_grid(
    items: List[Dict[str, Any]],
    out_dir: Path,
    grid_path: Path,
    crop_px: int = 512,
) -> None:
    cols = [
        ("wan21_1x (Lanczos 2x)", "wan21_1x", True),
        ("ayvae_1x (Lanczos 2x)", "ayvae_1x", True),
        ("wan21_steppe_2x (4MP)", "wan21_steppe_2x", False),
        ("ayvae_steppe_2x (4MP)", "ayvae_steppe_2x", False),
    ]
    pad, hdr = 10, 28
    canvas = Image.new("RGB", (pad + len(cols) * (crop_px + pad), pad + len(items) * (crop_px + hdr + pad)), (16, 19, 25))
    draw = ImageDraw.Draw(canvas)

    for r_idx, it in enumerate(items):
        pid = it["id"]
        cx_f, cy_f = CROP_CENTERS.get(pid, (0.5, 0.35))
        y0 = pad + r_idx * (crop_px + hdr + pad)
        for c_idx, (lbl, arm, upsample_2x) in enumerate(cols):
            x0 = pad + c_idx * (crop_px + pad)
            draw.text((x0 + 4, y0 + 6), f"{pid} | {lbl}" if c_idx == 0 else lbl, fill=(235, 238, 245))
            im = Image.open(out_dir / "images" / arm / f"{pid}.png").convert("RGB")
            if upsample_2x:
                im = im.resize((im.width * 2, im.height * 2), Image.Resampling.LANCZOS)
            cx, cy = int(im.width * cx_f), int(im.height * cy_f)
            left = max(0, min(im.width - crop_px, cx - crop_px // 2))
            top = max(0, min(im.height - crop_px, cy - crop_px // 2))
            crop = im.crop((left, top, left + crop_px, top + crop_px))
            canvas.paste(crop, (x0, y0 + hdr))

    canvas.save(grid_path, quality=94)
    print(f"  [Crop Grid] Saved {grid_path}", flush=True)


def main() -> None:
    t0_all = time.time()
    comfy_dir = Path("/content/ComfyUI")
    drive_root = Path("/content/drive/MyDrive/anima_waifu_breakthrough")
    out_dir = drive_root / "v38b_steppe2_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    ta65_drive = drive_root / "v38b_gem_x_deltamix_micro" / "export" / "Anima-Gem-3.8B-v1-ta_gem65_v645.safetensors"
    assert ta65_drive.exists(), f"Missing ta_gem65_v645 bundle: {ta65_drive}"
    tmp_dir = Path("/tmp/anima_steppe2")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ta65_local = tmp_dir / ta65_drive.name
    if not ta65_local.exists() or ta65_local.stat().st_size != ta65_drive.stat().st_size:
        print(f"Staging {ta65_drive.name} -> {ta65_local} ...", flush=True)
        shutil.copy2(ta65_drive, ta65_local)

    prompt_by_id = {it["id"]: it for it in PROMPTS_24}
    items = [prompt_by_id[pid] for pid in SELECTED_IDS]

    # 1) Load Anima-Gem-3.8B v1 (`ta_gem65_v645`) and generate exact 6 Wan2.1 latents
    stack = load_bundled_comfy_stack(comfy_dir, ta65_local)
    model, clip06, vae, nodes, mm = stack["model"], stack["clip06"], stack["vae"], stack["nodes"], stack["mm"]
    encode_v2_fast = stack["encode_v2_fast"]
    ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()

    # Load Steppe 2.0 custom nodes
    steppe_pkg = load_steppe_package(comfy_dir)
    sm = steppe_pkg.NODE_CLASS_MAPPINGS
    print("Loaded ComfyUI-Steppe nodes:", sorted(sm.keys()), flush=True)

    print("\n=== Loading Steppe 2.0 models (AyVAE-2D, Wan2.1->AyVAE-2D, Steppe-AyVAE-2D 500M, Steppe-Wan2.1 200M) ===", flush=True)
    ayvae = sm["SteppeLoadAyVAE"]().load("ayvae_2d.safetensors", "auto")[0]
    trans_wan2ay = sm["SteppeLoadTranslator"]().load("steppe_wan_2_1_to_ayvae_2d_100M_1step.safetensors", "auto", False)[0]
    up_ay500 = sm["SteppeLoadUpscaler"]().load("steppe_ayvae_2d_500M_1step.safetensors", "auto", False)[0]
    up_wan200 = sm["SteppeLoadUpscaler"]().load("steppe_wan_2_1_200M_1step.safetensors", "auto", False)[0]

    translate_node = sm["SteppeTranslateLatent"]()
    upscale_node = sm["SteppeUpscaleLatent"]()
    ay_decode_node = sm["SteppeAyVAEDecode"]()

    arms = ["wan21_1x", "ayvae_1x", "wan21_steppe_2x", "ayvae_steppe_2x"]
    for a in arms:
        (out_dir / "images" / a).mkdir(parents=True, exist_ok=True)

    timings: Dict[str, List[float]] = {a: [] for a in arms}
    sharpness: Dict[str, List[float]] = {a: [] for a in arms}

    with torch.inference_mode():
        for idx, it in enumerate(items, 1):
            pid = it["id"]
            print(f"\n[{idx}/{len(items)}] Sampling Anima-Gem-3.8B latent for {pid} ({it['w']}x{it['h']})...", flush=True)
            pos = encode_v2_fast(it["prompt"])
            neg = ce.encode(clip06, it["neg"])[0]
            lat = {"samples": torch.zeros([1, 16, it["h"] // 8, it["w"] // 8])}
            samp = ks.sample(model, it["seed"], 30, 5.0, "res_multistep", "beta", pos, neg, lat, denoise=1.0)[0]

            # Path 1: Native Wan2.1 VAE (1x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            im_wan1x = tensor_to_pil(vd.decode(vae, samp)[0])
            torch.cuda.synchronize()
            dt1 = time.perf_counter() - t0
            im_wan1x.save(out_dir / "images" / "wan21_1x" / f"{pid}.png")
            timings["wan21_1x"].append(dt1)
            sharpness["wan21_1x"].append(laplacian_sharpness(im_wan1x))

            # Path 2: Steppe Wan2.1 -> AyVAE-2D (1-step) -> AyVAE High Decode (1x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ay_lat = translate_node.translate(trans_wan2ay, samp, hff=-1.0, guidance=1.0, steps=0, seed=it["seed"])[0]
            im_ay1x = tensor_to_pil(
                ay_decode_node.decode(ayvae, ay_lat, effort="high", decode_alpha=False, tiled=True, tile_size=0, compile=False, preview=False)[0]
            )
            torch.cuda.synchronize()
            dt2 = time.perf_counter() - t0
            im_ay1x.save(out_dir / "images" / "ayvae_1x" / f"{pid}.png")
            timings["ayvae_1x"].append(dt2)
            sharpness["ayvae_1x"].append(laplacian_sharpness(im_ay1x))

            # Path 3: Steppe-Wan2.1 (200M 1-step) 2x -> Wan2.1 VAE decode (4MP)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            wan2x_lat = upscale_node.upscale(up_wan200, samp, spatial=True, temporal=False, hff=-1.0, guidance=1.0, steps=0, seed=it["seed"])[0]
            im_wan2x = tensor_to_pil(vd.decode(vae, wan2x_lat)[0])
            torch.cuda.synchronize()
            dt3 = time.perf_counter() - t0
            im_wan2x.save(out_dir / "images" / "wan21_steppe_2x" / f"{pid}.png")
            timings["wan21_steppe_2x"].append(dt3)
            sharpness["wan21_steppe_2x"].append(laplacian_sharpness(im_wan2x))

            # Path 4: Wan2.1->AyVAE -> Steppe-AyVAE-2D (500M 1-step) 2x -> AyVAE High Decode (4MP)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ay_lat2 = translate_node.translate(trans_wan2ay, samp, hff=-1.0, guidance=1.0, steps=0, seed=it["seed"])[0]
            ay2x_lat = upscale_node.upscale(up_ay500, ay_lat2, spatial=True, temporal=False, hff=-1.0, guidance=1.0, steps=0, seed=it["seed"])[0]
            im_ay2x = tensor_to_pil(
                ay_decode_node.decode(ayvae, ay2x_lat, effort="high", decode_alpha=False, tiled=True, tile_size=0, compile=False, preview=False)[0]
            )
            torch.cuda.synchronize()
            dt4 = time.perf_counter() - t0
            im_ay2x.save(out_dir / "images" / "ayvae_steppe_2x" / f"{pid}.png")
            timings["ayvae_steppe_2x"].append(dt4)
            sharpness["ayvae_steppe_2x"].append(laplacian_sharpness(im_ay2x))

            print(
                f"  Times: wan21_1x={dt1*1000:.0f}ms | ayvae_1x={dt2*1000:.0f}ms | "
                f"wan21_steppe_2x={dt3*1000:.0f}ms ({im_wan2x.width}x{im_wan2x.height}) | "
                f"ayvae_steppe_2x={dt4*1000:.0f}ms ({im_ay2x.width}x{im_ay2x.height})",
                flush=True,
            )

    # Free GPU before scoring & grids
    del stack, model, clip06, vae, ayvae, trans_wan2ay, up_ay500, up_wan200
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    # Build full-frame grid + 1:1 4MP pixel crop grid
    make_grid(
        [(it["id"], [(a, out_dir / "images" / a / f"{it['id']}.png") for a in arms]) for it in items],
        out_dir / "grid_steppe2_full.jpg",
        cell_w=360,
        cell_h=430,
    )
    build_crop_grid(items, out_dir, out_dir / "grid_steppe2_crops.jpg", crop_px=512)

    # Score Gemini Decision-2 pointwise + blind order-debiased H2H (max_side=1536 to capture 2x clarity!)
    print("\n=== Scoring Pointwise + Blind H2H via Gemini Decision-2 (max_side=1536) ===", flush=True)
    engine = DecisionRewardEngine(cache_path=Path("/tmp/steppe2_decision_cache.sqlite"))
    summary: Dict[str, Any] = {
        "prompts": SELECTED_IDS,
        "arms": arms,
        "mean_ms": {a: round(sum(timings[a]) / len(timings[a]) * 1000.0, 1) for a in arms},
        "mean_laplacian_sharpness": {a: round(sum(sharpness[a]) / len(sharpness[a]), 3) for a in arms},
        "pointwise": {},
        "h2h": {},
    }

    for a in arms:
        pairs = [(out_dir / "images" / a / f"{it['id']}.png", it["prompt"]) for it in items]
        res = engine.score_batch(pairs, max_workers=6, max_side=1536, ignore_errors=False)
        summary["pointwise"][a] = {
            "composite": round(sum(x.composite_reward for x in res) / len(res), 4),
            "2d": round(sum(x.scores["pixiv_2d_aesthetic"] for x in res) / len(res), 4),
            "face": round(sum(x.scores["face_eyes_craft"] for x in res) / len(res), 4),
            "artf_d": round(sum(x.defects["has_artifacts_or_text"] for x in res) / len(res), 4),
            "d25_d": round(sum(x.defects["is_25d_or_3d_plastic"] for x in res) / len(res), 4),
        }
        pw = summary["pointwise"][a]
        print(
            f"  [PW] {a:16s} | comp={pw['composite']:.4f} | 2D={pw['2d']:.3f} | face={pw['face']:.3f} | "
            f"artf={pw['artf_d']:.3f} | 2.5D={pw['d25_d']:.3f} | avg={summary['mean_ms'][a]:.0f}ms",
            flush=True,
        )

    for tag_a, tag_b in (
        ("ayvae_1x", "wan21_1x"),
        ("wan21_steppe_2x", "wan21_1x"),
        ("ayvae_steppe_2x", "wan21_1x"),
        ("ayvae_steppe_2x", "wan21_steppe_2x"),
    ):
        rows = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = {
                pool.submit(
                    engine.compare_pair,
                    out_dir / "images" / tag_a / f"{it['id']}.png",
                    out_dir / "images" / tag_b / f"{it['id']}.png",
                    it["prompt"],
                    debiased_swap=True,
                    max_side=1280,
                ): it
                for it in items
            }
            for fut, it in futs.items():
                r = fut.result()
                rows[it["id"]] = round(r.margin, 4)
        W = sum(1 for m in rows.values() if m > 0.15)
        L = sum(1 for m in rows.values() if m < -0.15)
        mean_m = round(sum(rows.values()) / len(rows), 4)
        key = f"{tag_a}_vs_{tag_b}"
        summary["h2h"][key] = {"W": W, "T": len(rows) - W - L, "L": L, "mean_margin": mean_m, "per_item": rows}
        print(f"  [H2H] {key:36s} | {W}W/{len(rows)-W-L}T/{L}L ({mean_m:+.4f})", flush=True)

    summary["elapsed_min"] = round((time.time() - t0_all) / 60.0, 2)
    (out_dir / "steppe2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE in {summary['elapsed_min']}m! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
