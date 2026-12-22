"""Verify Anima-Gem-2.9B Turbo LoRA inside stock ComfyUI on BOTH BF16 and INT8.

Measures exact wall-clock speed, peak VRAM, LoRA key loading integrity, and saves a
side-by-side 6-prompt showcase grid:
  `BF16 30s CFG4.5 | BF16 Turbo 8s | BF16 Turbo 6s | BF16 Turbo 4s | INT8 Turbo 6s | INT8 Turbo 4s`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from safetensors import safe_open


DEFAULT_NEG = (
    "worst quality, low quality, blurry, jpeg artifacts, watermark, signature, text, "
    "3d, cgi, 2.5d, semi-realistic, photorealistic, plastic skin, bad anatomy, bad hands, "
    "extra fingers, fused fingers, missing fingers, mutated hands, deformed eyes"
)

VAL_PROMPTS: List[Dict[str, Any]] = [
    {
        "id": "v1_frieren",
        "w": 896,
        "h": 1152,
        "seed": 1001,
        "prompt": "masterpiece, best quality, score_7, safe, 1girl, solo, frieren, sousou no frieren, white hair, twintails, elf ears, holding wooden staff, standing in a meadow of blue moonlit flowers, breeze, crisp 2d anime cel shading, clean lineart",
    },
    {
        "id": "v2_portrait_sun",
        "w": 896,
        "h": 1152,
        "seed": 1002,
        "prompt": "masterpiece, best quality, score_7, safe, 1girl, solo, portrait, upper body, long dark navy hair, warm amber eyes, white lace blouse, soft golden afternoon sunlight streaming through cafe window, gentle smile, pure 2d japanese pixiv illustration",
    },
    {
        "id": "v3_miku_action",
        "w": 1152,
        "h": 896,
        "seed": 1003,
        "prompt": "masterpiece, best quality, score_7, safe, 1girl, solo, hatsune miku, vocaloid, dynamic jumping pose in midair above glowing futuristic city skyline at sunset, flowing aqua twintails, dramatic camera angle, vibrant 2d anime key visual",
    },
    {
        "id": "v4_two_girls_cafe",
        "w": 1152,
        "h": 896,
        "seed": 1004,
        "prompt": "masterpiece, best quality, score_7, safe, 2girls, sitting opposite each other at a wooden cafe table, left girl has short pink hair holding a warm coffee cup, right girl has long black hair reading a book, cozy sunlit interior, clean 2d anime",
    },
    {
        "id": "v5_cyber_biker",
        "w": 896,
        "h": 1152,
        "seed": 1005,
        "prompt": "masterpiece, best quality, score_7, safe, 1girl, solo, silver bob hair, leather jacket, leaning on a sleek red sport motorcycle in a rainy neon-lit tokyo alley at night, holding a canned drink, crisp 2d anime reflections",
    },
    {
        "id": "v6_artist_ask",
        "w": 896,
        "h": 1152,
        "seed": 1006,
        "prompt": "masterpiece, best quality, score_7, safe, @ask (askzy), 1girl, solo, noblewoman with silver braided hair, ornate white and gold dress, standing in a sunlit grand library with tall arched windows, refined painterly 2d anime illustration",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def link_hf(repo: str, filename: str, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    dst = target_dir / Path(filename).name
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    src = Path(hf_hub_download(repo, filename))
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)
    return dst


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t[0].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr[:, :, :3])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-dir", type=Path, default=Path("/content/ComfyUI"))
    ap.add_argument("--lora", type=Path, required=True, help="Path to exported Turbo LoRA .safetensors")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--sampler", type=str, default="euler")
    ap.add_argument("--scheduler", type=str, default="simple")
    args = ap.parse_args()

    comfy_dir = args.comfy_dir.resolve()
    lora_path = args.lora.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    assert (comfy_dir / "nodes.py").exists(), f"ComfyUI not found at {comfy_dir}"
    assert lora_path.exists(), f"LoRA not found at {lora_path}"

    # Check LoRA file metadata & hash
    sha = sha256_file(lora_path)
    autov2 = sha[:10].upper()
    with safe_open(str(lora_path), framework="pt", device="cpu") as f:
        lora_keys = list(f.keys())
        lora_meta = f.metadata() or {}
    print(
        f"[LoRA] {lora_path.name} | {lora_path.stat().st_size/1e6:.2f} MB | "
        f"{len(lora_keys)} tensors | SHA256={sha} | AutoV2={autov2}",
        flush=True,
    )

    if str(comfy_dir) not in sys.path:
        sys.path.insert(0, str(comfy_dir))
    old_cwd = os.getcwd()
    os.chdir(str(comfy_dir))

    try:
        import comfy.model_management as mm
        import comfy.sd
        import comfy.utils
        import nodes

        link_hf("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors", comfy_dir / "models" / "text_encoders")
        link_hf("circlestone-labs/Anima", "split_files/vae/qwen_image_vae.safetensors", comfy_dir / "models" / "vae")
        p_bf16 = link_hf("aivv73/Anima-Gem-2.9B", "Anima-Gem-2.9B-v3.safetensors", comfy_dir / "models" / "diffusion_models")
        p_int8 = link_hf("aivv73/Anima-Gem-2.9B", "Anima-Gem-2.9B-v3-int8.safetensors", comfy_dir / "models" / "diffusion_models")

        lora_dir = comfy_dir / "models" / "loras"
        lora_dir.mkdir(parents=True, exist_ok=True)
        dst_lora = lora_dir / lora_path.name
        if dst_lora.exists() or dst_lora.is_symlink():
            dst_lora.unlink()
        dst_lora.symlink_to(lora_path)

        clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
        vae = nodes.VAELoader().load_vae("qwen_image_vae.safetensors")[0]
        ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()
        lora_loader = nodes.LoraLoaderModelOnly()

        conds = {}
        with torch.inference_mode():
            neg = ce.encode(clip06, DEFAULT_NEG)[0]
            for vp in VAL_PROMPTS:
                conds[vp["id"]] = (ce.encode(clip06, vp["prompt"])[0], neg)
        mm.unload_all_models()
        mm.soft_empty_cache()

        columns: List[Dict[str, Any]] = [
            {"tag": "BF16_30s", "label": "BF16 30s CFG4.5", "ckpt": p_bf16, "use_lora": False, "steps": 30, "cfg": 4.5},
            {"tag": "BF16_T8s", "label": "BF16 Turbo 8s", "ckpt": p_bf16, "use_lora": True, "steps": 8, "cfg": 1.0},
            {"tag": "BF16_T6s", "label": "BF16 Turbo 6s", "ckpt": p_bf16, "use_lora": True, "steps": 6, "cfg": 1.0},
            {"tag": "BF16_T4s", "label": "BF16 Turbo 4s", "ckpt": p_bf16, "use_lora": True, "steps": 4, "cfg": 1.0},
            {"tag": "INT8_T6s", "label": "INT8 Turbo 6s", "ckpt": p_int8, "use_lora": True, "steps": 6, "cfg": 1.0},
            {"tag": "INT8_T4s", "label": "INT8 Turbo 4s", "ckpt": p_int8, "use_lora": True, "steps": 4, "cfg": 1.0},
        ]

        results: Dict[str, Dict[str, Image.Image]] = {}
        stats: Dict[str, Dict[str, Any]] = {}
        img_root = out_dir / "comfy_verify_images"
        img_root.mkdir(parents=True, exist_ok=True)

        # Group by checkpoint so we only load BF16 once and INT8 once
        for ckpt_name, ckpt_path in (("BF16", p_bf16), ("INT8", p_int8)):
            group = [c for c in columns if c["ckpt"] == ckpt_path]
            mm.unload_all_models()
            mm.soft_empty_cache()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            base_model = comfy.sd.load_diffusion_model(str(ckpt_path))
            n_qt = sum(1 for _, m in base_model.model.diffusion_model.named_modules() if hasattr(m, "quant_format") and m.quant_format)
            print(f"\n[ComfyUI] Loaded {ckpt_name} ({ckpt_path.name}) | blocks={len(base_model.model.diffusion_model.blocks)} | quant_modules={n_qt}", flush=True)

            # Verify exact ComfyUI LoRA key mapping
            turbo_model = lora_loader.load_lora_model_only(base_model, lora_path.name, args.strength)[0]
            n_patches = len(turbo_model.patches)
            print(f"  [LoRA Patch Check] {ckpt_name}: {n_patches} patched weight tensors (expected 400)", flush=True)

            # Warmup 2 steps
            with torch.inference_mode():
                vp0 = VAL_PROMPTS[0]
                lat0 = {"samples": torch.zeros([1, 16, vp0["h"] // 8, vp0["w"] // 8])}
                _ = ks.sample(turbo_model, vp0["seed"], 2, 1.0, args.sampler, args.scheduler, conds[vp0["id"]][0], conds[vp0["id"]][1], lat0, denoise=1.0)[0]
                torch.cuda.synchronize()

            for col in group:
                tag = col["tag"]
                m_use = turbo_model if col["use_lora"] else base_model
                results[tag] = {}
                times = []
                torch.cuda.reset_peak_memory_stats()
                with torch.inference_mode():
                    for vp in VAL_PROMPTS:
                        lat = {"samples": torch.zeros([1, 16, vp["h"] // 8, vp["w"] // 8])}
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        samp = ks.sample(
                            m_use,
                            vp["seed"],
                            col["steps"],
                            col["cfg"],
                            args.sampler,
                            args.scheduler,
                            conds[vp["id"]][0],
                            conds[vp["id"]][1],
                            lat,
                            denoise=1.0,
                        )[0]
                        torch.cuda.synchronize()
                        dt = time.perf_counter() - t0
                        times.append(dt)
                        im = tensor_to_pil(vd.decode(vae, samp)[0])
                        results[tag][vp["id"]] = im
                        sub = img_root / tag
                        sub.mkdir(parents=True, exist_ok=True)
                        im.save(sub / f"{vp['id']}.png")

                avg_s = round(sum(times) / len(times), 3)
                peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
                stats[tag] = {"avg_sec": avg_s, "peak_vram_gb": peak_gb, "steps": col["steps"], "cfg": col["cfg"], "patched_tensors": n_patches if col["use_lora"] else 0}
                print(f"  [{tag:10s}] avg={avg_s:.2f}s/img | peak_vram={peak_gb:.2f} GB", flush=True)

            del base_model, turbo_model
            mm.unload_all_models()
            mm.soft_empty_cache()

        # Compute speedups vs BF16_30s
        base_t = stats["BF16_30s"]["avg_sec"]
        for tag, st in stats.items():
            st["speedup_vs_bf16_30s"] = round(base_t / max(st["avg_sec"], 1e-6), 2)

        # Build 6-column comparison grid
        col_w, pad, hdr = 360, 10, 34
        row_hs = [int(round(results["BF16_30s"][vp["id"]].height * (col_w / results["BF16_30s"][vp["id"]].width))) for vp in VAL_PROMPTS]
        canvas = Image.new("RGB", (pad + len(columns) * (col_w + pad), pad + sum(hdr + h + pad for h in row_hs)), (12, 15, 20))
        draw = ImageDraw.Draw(canvas)
        y = pad
        for vp, h in zip(VAL_PROMPTS, row_hs):
            for c_idx, col in enumerate(columns):
                tag = col["tag"]
                st = stats[tag]
                x = pad + c_idx * (col_w + pad)
                sp = f" ({st['speedup_vs_bf16_30s']:.1f}x)" if tag != "BF16_30s" else ""
                lbl = f"{col['label']} · {st['avg_sec']:.2f}s{sp}"
                if c_idx == 0:
                    lbl = f"{vp['id']} | {lbl}"
                draw.text((x + 5, y + 8), lbl, fill=(235, 240, 248))
                canvas.paste(results[tag][vp["id"]].resize((col_w, h), Image.Resampling.LANCZOS), (x, y + hdr))
            y += hdr + h + pad

        out_grid = out_dir / "grid_comfy_bf16_vs_int8_turbo.jpg"
        canvas.save(out_grid, quality=93)

        summary = {
            "gpu": torch.cuda.get_device_name(0),
            "lora_file": lora_path.name,
            "lora_size_bytes": lora_path.stat().st_size,
            "lora_sha256": sha,
            "lora_autov2": autov2,
            "lora_tensors": len(lora_keys),
            "lora_meta": lora_meta,
            "sampler": args.sampler,
            "scheduler": args.scheduler,
            "strength": args.strength,
            "stats": stats,
            "grid": str(out_grid),
        }
        (out_dir / "comfy_verify_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== ComfyUI Turbo LoRA Verification Summary ===", flush=True)
        for col in columns:
            st = stats[col["tag"]]
            print(f"  {col['label']:18s} | {st['avg_sec']:5.2f}s/img | {st['speedup_vs_bf16_30s']:5.1f}x | {st['peak_vram_gb']:5.2f} GB VRAM", flush=True)
        print(f"Saved grid -> {out_grid}", flush=True)
    finally:
        os.chdir(old_cwd)


if __name__ == "__main__":
    main()
