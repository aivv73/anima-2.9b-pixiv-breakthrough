"""Official ComfyUI Native INT8 (`comfy-kitchen` TensorWiseINT8Layout) Quantizer & Benchmark
for `Anima-Gem-2.9B v3` and `Anima-Gem-3.8B v1`.

Produces 100% stock-ComfyUI-native mixed-precision `.safetensors` checkpoints (`*.comfy_quant`):
  - Quantizes ONLY 2D attention & MLP Linear weights inside transformer blocks
    (`self_attn.*_proj`, `cross_attn.*_proj`, `mlp.layer1/2`) where `out % 16 == 0` and `in % 256 == 0`.
  - Keeps `llm_adapter.*`, `anima_v2_connector.*`, `adaln_modulation_*`, `x_embedder`, `t_embedder`,
    `pos_embedder`, `final_layer`, all norms & biases in pure `bfloat16` (preserving `anima_v2_native_sha256`
    and full numerical accuracy!).
  - Preserves 100% of original safetensors `__metadata__` headers.

Tests TWO official INT8 modes vs BF16 baseline in real ComfyUI on identical seeds:
  1. `int8_rowwise` : `per_channel=True, convrot=False`
  2. `int8_convrot` : `per_channel=True, convrot=True, convrot_groupsize=256` (QuaRot Hadamard rotation!)

Measures: File size (GB), Peak VRAM (GB), Sampling speed (s/img), PSNR (dB) & MAE vs BF16,
and saves visual side-by-side grids (`grid_int8_29b.jpg`, `grid_int8_38b.jpg`) + `int8_bench_summary.json`
to `/content/drive/MyDrive/anima_waifu_breakthrough/int8_bench/`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.connector_v2_bridge import load_anima38b_package

PROMPTS_BENCH: List[Dict[str, Any]] = [
    {
        "id": "p1_megumin_capybara",
        "w": 896,
        "h": 1152,
        "seed": 862790811968599,
        "prompt": (
            'masterpiece, best quality, newest, year 2025, 1girl, solo, megumin, konosuba, red witch hat and cape, '
            'riding a giant fluffy capybara wearing tiny round sunglasses down a busy Shibuya crosswalk, '
            'holding a wooden staff with a glowing fire orb, shocked pedestrians in background, bright sunny afternoon, '
            'billboard reading "EXPLOSION!", dynamic lively 2d anime illustration'
        ),
        "neg": "worst quality, low quality, blurry, jpeg artifacts, watermark, signature, bad anatomy, bad hands, extra fingers, deformed eyes",
    },
    {
        "id": "p2_neo_tokyo_2099",
        "w": 896,
        "h": 1152,
        "seed": 588847287593033,
        "prompt": (
            'masterpiece, best quality, 1990s anime style, retro cel shading, 1girl, solo, cool cyberpunk biker girl '
            'leaning against a red futuristic motorcycle in a neon alley, leather jacket, sunglasses pushed up on her forehead, '
            'holding a soda can, bold stylish magazine cover title at the top reading "NEO TOKYO 2099", '
            'crisp black ink outlines, subtle film grain, hand-painted 90s OVA anime aesthetic'
        ),
        "neg": "worst quality, low quality, blurry, jpeg artifacts, watermark, signature, bad anatomy, bad hands, extra fingers, deformed eyes",
    },
    {
        "id": "p3_frieren_miku_fern",
        "w": 1152,
        "h": 896,
        "seed": 201638801837333,
        "prompt": (
            'masterpiece, best quality, newest, year 2025, 3girls, cozy rainy twilight cafe interior, '
            'Frieren from Sousou no Frieren sits on the left reading an old grimoire, Hatsune Miku as a barista in the center '
            'serves a steaming latte, Fern sits on the right pouting with crossed arms, glowing neon sign reading "OPEN" '
            'in the rainy window, warm golden lamps contrasting with blue twilight rain, crisp 2d anime illustration'
        ),
        "neg": "worst quality, low quality, blurry, jpeg artifacts, watermark, signature, bad anatomy, bad hands, extra fingers, deformed eyes",
    },
    {
        "id": "p4_bare_portrait",
        "w": 896,
        "h": 1152,
        "seed": 42424242,
        "prompt": (
            "masterpiece, best quality, newest, year 2025, 1girl, solo, portrait of a young woman with long straight dark hair, "
            "soft warm afternoon sunlight streaming through venetian blinds across her face and white lace collar, "
            "gentle calm expression, clean 2d Japanese anime illustration"
        ),
        "neg": "worst quality, low quality",
    },
]


def should_quantize_key(key: str, shape: Tuple[int, ...]) -> bool:
    """Quantize ONLY big Attention & MLP Linear weights inside transformer blocks."""
    if not key.endswith(".weight") or len(shape) != 2:
        return False
    if "blocks." not in key:
        return False
    # Exclude sensitive/small projections & adapters
    for banned in ("llm_adapter", "anima_v2_connector", "adaln_modulation", "norm", "embed", "final_layer"):
        if banned in key:
            return False
    # Only self_attn, cross_attn, mlp Linear projections
    if not any(tag in key for tag in (".self_attn.", ".cross_attn.", ".mlp.")):
        return False
    out_f, in_f = shape
    return (out_f % 16 == 0) and (in_f % 256 == 0)


def quantize_checkpoint_int8(
    src_path: Path,
    dst_path: Path,
    convrot: bool = False,
    groupsize: int = 256,
) -> Dict[str, Any]:
    """Quantize checkpoint to native ComfyUI `int8_tensorwise` (row-wise or ConvRot)."""
    from comfy_kitchen.tensor import TensorWiseINT8Layout

    t0 = time.time()
    out_sd: Dict[str, torch.Tensor] = {}
    q_count = 0
    kept_count = 0

    quant_conf: Dict[str, Any] = {"format": "int8_tensorwise"}
    if convrot:
        quant_conf["convrot"] = True
        quant_conf["convrot_groupsize"] = groupsize
    conf_tensor = torch.tensor(list(json.dumps(quant_conf).encode("utf-8")), dtype=torch.uint8)

    with safe_open(str(src_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        keys = list(f.keys())
        for k in keys:
            t = f.get_tensor(k)
            if should_quantize_key(k, tuple(t.shape)):
                w_gpu = t.to(device="cuda", dtype=torch.bfloat16)
                qdata, params = TensorWiseINT8Layout.quantize(
                    w_gpu,
                    is_weight=True,
                    per_channel=True,
                    convrot=convrot,
                    convrot_groupsize=groupsize,
                )
                prefix = k[:-len("weight")]
                out_sd[k] = qdata.to("cpu").contiguous()
                out_sd[f"{prefix}weight_scale"] = params.scale.to(device="cpu", dtype=torch.float32).contiguous()
                out_sd[f"{prefix}comfy_quant"] = conf_tensor.clone()
                q_count += 1
            else:
                out_sd[k] = t
                kept_count += 1

    meta["anima_gem_quant"] = f"int8_convrot_g{groupsize}" if convrot else "int8_rowwise"
    assert q_count > 0, f"No layers matched quantization filter in {src_path}!"
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(dst_path), metadata=meta)

    del out_sd
    torch.cuda.empty_cache()
    gc.collect()

    size_bytes = dst_path.stat().st_size
    dt = time.time() - t0
    print(
        f"  Quantized {dst_path.name}: {q_count} INT8 layers, {kept_count} BF16 tensors | "
        f"{size_bytes / 1e9:.2f} GB in {dt:.1f}s",
        flush=True,
    )
    return {"path": str(dst_path), "size_bytes": size_bytes, "size_gb": round(size_bytes / 1e9, 3), "q_layers": q_count, "bf16_tensors": kept_count}


def tensor_to_pil(img_t: torch.Tensor) -> Image.Image:
    arr = (img_t[0].detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr[:, :, :3])


def image_metrics(im_ref: Image.Image, im_test: Image.Image) -> Dict[str, float]:
    a = np.asarray(im_ref, dtype=np.float32)
    b = np.asarray(im_test, dtype=np.float32)
    diff = np.abs(a - b)
    mae = float(np.mean(diff))
    mse = float(np.mean((a - b) ** 2))
    psnr = 99.0 if mse < 1e-8 else float(10.0 * math.log10((255.0 ** 2) / mse))
    cos = float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
    return {"psnr_db": round(psnr, 2), "mae_255": round(mae, 2), "cos": round(cos, 5)}


def build_grid(img_map: Dict[str, Dict[str, Image.Image]], arms: List[str], out_path: Path, col_w: int = 512) -> None:
    pad, hdr = 12, 32
    pids = [p["id"] for p in PROMPTS_BENCH]
    row_h_list = []
    resized: Dict[Tuple[str, str], Image.Image] = {}
    for pid in pids:
        im0 = img_map[arms[0]][pid]
        h = int(round(im0.height * (col_w / im0.width)))
        row_h_list.append(h)
        for a in arms:
            resized[(a, pid)] = img_map[a][pid].resize((col_w, h), Image.Resampling.LANCZOS)

    total_w = pad + len(arms) * (col_w + pad)
    total_h = pad + sum(hdr + h + pad for h in row_h_list)
    canvas = Image.new("RGB", (total_w, total_h), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)

    y = pad
    for pid, h in zip(pids, row_h_list):
        for c, a in enumerate(arms):
            x = pad + c * (col_w + pad)
            lbl = f"{pid} | {a}" if c == 0 else a
            draw.text((x + 4, y + 8), lbl, fill=(230, 236, 245))
            canvas.paste(resized[(a, pid)], (x, y + hdr))
        y += hdr + h + pad
    canvas.save(out_path, quality=93)
    print(f"  Saved grid -> {out_path}", flush=True)


def run_bench_29b(comfy_dir: Path, models_map: Dict[str, Path], out_dir: Path) -> Dict[str, Any]:
    import comfy.model_management as mm
    import comfy.sd
    import nodes

    print("\n================ BENCHMARK: Anima-Gem-2.9B v3 (BF16 vs INT8) ================", flush=True)
    dm_dir = comfy_dir / "models" / "diffusion_models"
    clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
    vae = nodes.VAELoader().load_vae("qwen_image_vae.safetensors")[0]
    ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()

    # Pre-encode all prompts once and unload TE so VRAM reflects diffusion model cleanly
    encoded = {}
    with torch.inference_mode():
        for p in PROMPTS_BENCH:
            encoded[p["id"]] = (ce.encode(clip06, p["prompt"])[0], ce.encode(clip06, p["neg"])[0])
    mm.unload_all_models()
    mm.soft_empty_cache()

    # Work around upstream GumGum10/comfyui-anima-3-8B v2.py bug where mixed_precision_ops
    # (used by comfy_quant INT8/FP8/NVFP4) is passed to QualityAnchoredSemanticConnectorV2,
    # whose ProgressiveQwen35CrossAdapter._has_unmaterialized_parameters() checks
    # `hasattr(m, "weight") and m.weight is None` (missing the `not hasattr(m, "weight")` case!).
    pca_mod = sys.modules[f"{pkg.__name__}.progressive_cross_adapter"]
    def _fixed_has_unmat(self) -> bool:
        for m in self.modules():
            if isinstance(m, torch.nn.Linear) or type(m).__name__ == "Linear":
                if not hasattr(m, "weight") or m.weight is None:
                    return True
            elif hasattr(m, "weight") and m.weight is None:
                return True
        return False
    pca_mod.ProgressiveQwen35CrossAdapter._has_unmaterialized_parameters = _fixed_has_unmat

    arms = ["bf16", "int8_rowwise", "int8_convrot"]
    imgs: Dict[str, Dict[str, Image.Image]] = {a: {} for a in arms}
    stats: Dict[str, Any] = {}

    for arm in arms:
        ckpt = models_map[arm]
        dst_link = dm_dir / ckpt.name
        if dst_link.exists() or dst_link.is_symlink():
            dst_link.unlink()
        dst_link.symlink_to(ckpt)

        mm.unload_all_models()
        mm.soft_empty_cache()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        t_load = time.perf_counter()
        model = comfy.sd.load_diffusion_model(str(dst_link))
        load_s = time.perf_counter() - t_load

        # Verify quantized ops really engaged!
        n_qt = sum(1 for _, m in model.model.diffusion_model.named_modules() if hasattr(m, "quant_format") and m.quant_format)
        print(f"\n[2.9B {arm}] Loaded {ckpt.name} in {load_s:.2f}s | quantized_modules={n_qt}", flush=True)

        times = []
        with torch.inference_mode():
            # 1 short warm-up call (2 steps) so Triton/cuBLASLt autotuning doesn't pollute timing
            p0 = PROMPTS_BENCH[0]
            pos0, neg0 = encoded[p0["id"]]
            lat0 = {"samples": torch.zeros([1, 16, p0["h"] // 8, p0["w"] // 8])}
            _ = ks.sample(model, p0["seed"], 2, 4.5, "euler", "sgm_uniform", pos0, neg0, lat0, denoise=1.0)[0]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            for p in PROMPTS_BENCH:
                pos, neg = encoded[p["id"]]
                lat = {"samples": torch.zeros([1, 16, p["h"] // 8, p["w"] // 8])}
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                samp = ks.sample(model, p["seed"], 30, 4.5, "euler", "sgm_uniform", pos, neg, lat, denoise=1.0)[0]
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                times.append(dt)
                im = tensor_to_pil(vd.decode(vae, samp)[0])
                imgs[arm][p["id"]] = im
                save_p = out_dir / "images_29b" / arm / f"{p['id']}.png"
                save_p.parent.mkdir(parents=True, exist_ok=True)
                im.save(save_p)

        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        mean_s = sum(times) / len(times)
        stats[arm] = {
            "size_gb": round(ckpt.stat().st_size / 1e9, 3),
            "quantized_modules": n_qt,
            "mean_sample_sec": round(mean_s, 3),
            "peak_vram_gb": round(peak_gb, 2),
        }
        print(f"  [2.9B {arm}] mean_sample={mean_s:.2f}s | peak_vram={peak_gb:.2f} GB | size={stats[arm]['size_gb']} GB", flush=True)
        del model
        mm.unload_all_models()
        mm.soft_empty_cache()

    for arm in ("int8_rowwise", "int8_convrot"):
        ms = [image_metrics(imgs["bf16"][p["id"]], imgs[arm][p["id"]]) for p in PROMPTS_BENCH]
        stats[arm]["speedup_vs_bf16"] = round(stats["bf16"]["mean_sample_sec"] / stats[arm]["mean_sample_sec"], 3)
        stats[arm]["mean_psnr_db"] = round(sum(x["psnr_db"] for x in ms) / len(ms), 2)
        stats[arm]["mean_mae_255"] = round(sum(x["mae_255"] for x in ms) / len(ms), 2)
        stats[arm]["mean_cos"] = round(sum(x["cos"] for x in ms) / len(ms), 5)
        print(
            f"  [2.9B {arm} vs BF16] speedup={stats[arm]['speedup_vs_bf16']:.2f}x | "
            f"PSNR={stats[arm]['mean_psnr_db']:.2f} dB | MAE={stats[arm]['mean_mae_255']:.2f}/255 | cos={stats[arm]['mean_cos']:.5f}",
            flush=True,
        )

    build_grid(imgs, arms, out_dir / "grid_int8_29b.jpg")
    return stats


def run_bench_38b(comfy_dir: Path, models_map: Dict[str, Path], out_dir: Path) -> Dict[str, Any]:
    import comfy.model_management as mm
    import nodes

    print("\n================ BENCHMARK: Anima-Gem-3.8B v1 (BF16 vs INT8) ================", flush=True)
    dm_dir = comfy_dir / "models" / "diffusion_models"
    pkg = load_anima38b_package(comfy_dir)
    v2_mod = sys.modules[f"{pkg.__name__}.v2"]
    prompt_mod = sys.modules[f"{pkg.__name__}.prompt"]
    runtime_mod = sys.modules[f"{pkg.__name__}.semantic_v2_runtime"]
    AnimaQwen35Loader = pkg.NODE_CLASS_MAPPINGS["AnimaQwen35Loader"]

    clip06 = nodes.CLIPLoader().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion")[0]
    clip4b = AnimaQwen35Loader().load_clip("qwen35_4b.safetensors")[0]
    vae = nodes.VAELoader().load_vae("qwen_image_vae.safetensors")[0]
    ks, vd, ce = nodes.KSampler(), nodes.VAEDecode(), nodes.CLIPTextEncode()

    # Cache raw native & 4B semantic hidden states once (identical across all 3 arms!)
    raw_cache = {}
    with torch.inference_mode():
        UnifiedPrompt = prompt_mod.AnimaQwen35UnifiedPrompt
        for p in PROMPTS_BENCH:
            native = UnifiedPrompt._encode_native(clip06, p["prompt"])
            sem_states, sem_mask = UnifiedPrompt._encode_semantic_layers(clip4b, p["prompt"])
            neg = ce.encode(clip06, p["neg"])[0]
            sem_states_cpu = [t.cpu() if torch.is_tensor(t) else t for t in sem_states] if isinstance(sem_states, list) else sem_states.cpu()
            sem_mask_cpu = sem_mask.cpu() if torch.is_tensor(sem_mask) else sem_mask
            raw_cache[p["id"]] = (native, sem_states_cpu, sem_mask_cpu, neg)
    mm.unload_all_models()
    mm.soft_empty_cache()

    # Work around upstream GumGum10/comfyui-anima-3-8B v2.py bug where mixed_precision_ops
    # (used by comfy_quant INT8/FP8/NVFP4) is passed to QualityAnchoredSemanticConnectorV2,
    # whose ProgressiveQwen35CrossAdapter._has_unmaterialized_parameters() checks
    # `hasattr(m, "weight") and m.weight is None` (missing the `not hasattr(m, "weight")` case!).
    pca_mod = sys.modules[f"{pkg.__name__}.progressive_cross_adapter"]
    def _fixed_has_unmat(self) -> bool:
        for m in self.modules():
            if isinstance(m, torch.nn.Linear) or type(m).__name__ == "Linear":
                if not hasattr(m, "weight") or m.weight is None:
                    return True
            elif hasattr(m, "weight") and m.weight is None:
                return True
        return False
    pca_mod.ProgressiveQwen35CrossAdapter._has_unmaterialized_parameters = _fixed_has_unmat

    arms = ["bf16", "int8_rowwise", "int8_convrot"]
    imgs: Dict[str, Dict[str, Image.Image]] = {a: {} for a in arms}
    stats: Dict[str, Any] = {}

    for arm in arms:
        ckpt = models_map[arm]
        dst_link = dm_dir / ckpt.name
        if dst_link.exists() or dst_link.is_symlink():
            dst_link.unlink()
        dst_link.symlink_to(ckpt)

        mm.unload_all_models()
        mm.soft_empty_cache()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        t_load = time.perf_counter()
        model = v2_mod.load_bundled_v2_model(str(dst_link), disable_dynamic=True)
        load_s = time.perf_counter() - t_load

        dm = model.model.diffusion_model
        na, conn = dm.llm_adapter, dm.anima_v2_connector
        n_qt = sum(1 for _, m in dm.named_modules() if hasattr(m, "quant_format") and m.quant_format)
        print(f"\n[3.8B {arm}] Loaded {ckpt.name} in {load_s:.2f}s | quantized_modules={n_qt}", flush=True)

        # Emit conditioning using this bundle's native adapter + connector
        conds = {}
        with torch.inference_mode():
            for p in PROMPTS_BENCH:
                native, sem_states, sem_mask, neg = raw_cache[p["id"]]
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
                conds[p["id"]] = (expanded, neg)

            # Warm-up 2 steps
            p0 = PROMPTS_BENCH[0]
            pos0, neg0 = conds[p0["id"]]
            lat0 = {"samples": torch.zeros([1, 16, p0["h"] // 8, p0["w"] // 8])}
            _ = ks.sample(model, p0["seed"], 2, 5.0, "res_multistep", "beta", pos0, neg0, lat0, denoise=1.0)[0]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            times = []
            for p in PROMPTS_BENCH:
                pos, neg = conds[p["id"]]
                lat = {"samples": torch.zeros([1, 16, p["h"] // 8, p["w"] // 8])}
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                samp = ks.sample(model, p["seed"], 30, 5.0, "res_multistep", "beta", pos, neg, lat, denoise=1.0)[0]
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                times.append(dt)
                im = tensor_to_pil(vd.decode(vae, samp)[0])
                imgs[arm][p["id"]] = im
                save_p = out_dir / "images_38b" / arm / f"{p['id']}.png"
                save_p.parent.mkdir(parents=True, exist_ok=True)
                im.save(save_p)

        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        mean_s = sum(times) / len(times)
        stats[arm] = {
            "size_gb": round(ckpt.stat().st_size / 1e9, 3),
            "quantized_modules": n_qt,
            "mean_sample_sec": round(mean_s, 3),
            "peak_vram_gb": round(peak_gb, 2),
        }
        print(f"  [3.8B {arm}] mean_sample={mean_s:.2f}s | peak_vram={peak_gb:.2f} GB | size={stats[arm]['size_gb']} GB", flush=True)
        del model
        mm.unload_all_models()
        mm.soft_empty_cache()

    for arm in ("int8_rowwise", "int8_convrot"):
        ms = [image_metrics(imgs["bf16"][p["id"]], imgs[arm][p["id"]]) for p in PROMPTS_BENCH]
        stats[arm]["speedup_vs_bf16"] = round(stats["bf16"]["mean_sample_sec"] / stats[arm]["mean_sample_sec"], 3)
        stats[arm]["mean_psnr_db"] = round(sum(x["psnr_db"] for x in ms) / len(ms), 2)
        stats[arm]["mean_mae_255"] = round(sum(x["mae_255"] for x in ms) / len(ms), 2)
        stats[arm]["mean_cos"] = round(sum(x["cos"] for x in ms) / len(ms), 5)
        print(
            f"  [3.8B {arm} vs BF16] speedup={stats[arm]['speedup_vs_bf16']:.2f}x | "
            f"PSNR={stats[arm]['mean_psnr_db']:.2f} dB | MAE={stats[arm]['mean_mae_255']:.2f}/255 | cos={stats[arm]['mean_cos']:.5f}",
            flush=True,
        )

    build_grid(imgs, arms, out_dir / "grid_int8_38b.jpg")
    return stats


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-29b", action="store_true", help="Skip 2.9B benchmark (still exports winning 2.9B int8_convrot to Drive)")
    args = ap.parse_args()

    t0_all = time.time()
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    comfy_dir = Path("/content/ComfyUI")
    out_dir = Path("/content/drive/MyDrive/anima_waifu_breakthrough/int8_bench")
    out_dir.mkdir(parents=True, exist_ok=True)
    models_tmp = Path("/tmp/int8_models")
    models_tmp.mkdir(parents=True, exist_ok=True)
    winners_dir = out_dir / "winner_models"
    winners_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB) | skip_29b={args.skip_29b}", flush=True)

    # Setup ComfyUI symlinks for shared TE/VAE
    for d in (comfy_dir / "models" / "diffusion_models", comfy_dir / "models" / "text_encoders", comfy_dir / "models" / "vae"):
        d.mkdir(parents=True, exist_ok=True)
    for repo, fn, dst in (
        ("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors", comfy_dir / "models/text_encoders/qwen_3_06b_base.safetensors"),
        ("lylogummy/Anima-3.8B", "text_encoders/qwen35_4b.safetensors", comfy_dir / "models/text_encoders/qwen35_4b.safetensors"),
        ("circlestone-labs/Anima", "split_files/vae/qwen_image_vae.safetensors", comfy_dir / "models/vae/qwen_image_vae.safetensors"),
    ):
        src = Path(hf_hub_download(repo, fn))
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src)

    os.chdir(comfy_dir)
    if str(comfy_dir) not in sys.path:
        sys.path.insert(0, str(comfy_dir))

    # Download our live BF16 checkpoints from Hugging Face
    print("\n=== Downloading BF16 checkpoints from Hugging Face ===", flush=True)
    bf16_29b = Path(hf_hub_download("zamay/Anima-Gem-2.9B", "Anima-Gem-2.9B-v3.safetensors"))
    bf16_38b = Path(hf_hub_download("zamay/Anima-Gem-3.8B", "Anima-Gem-3.8B-v1.safetensors"))

    # Quantize to official ComfyUI INT8 formats on fast local SSD
    print("\n=== Quantizing to native ComfyUI INT8 ===", flush=True)
    q_29b_row = models_tmp / "Anima-Gem-2.9B-v3-int8-rowwise.safetensors"
    q_29b_rot = models_tmp / "Anima-Gem-2.9B-v3-int8-convrot.safetensors"
    q_38b_row = models_tmp / "Anima-Gem-3.8B-v1-int8-rowwise.safetensors"
    q_38b_rot = models_tmp / "Anima-Gem-3.8B-v1-int8-convrot.safetensors"

    q_meta: Dict[str, Any] = {}
    q_meta["29b_convrot"] = quantize_checkpoint_int8(bf16_29b, q_29b_rot, convrot=True, groupsize=256)
    if not args.skip_29b:
        q_meta["29b_rowwise"] = quantize_checkpoint_int8(bf16_29b, q_29b_row, convrot=False)
    q_meta["38b_rowwise"] = quantize_checkpoint_int8(bf16_38b, q_38b_row, convrot=False)
    q_meta["38b_convrot"] = quantize_checkpoint_int8(bf16_38b, q_38b_rot, convrot=True, groupsize=256)

    stats_29b: Dict[str, Any] = {}
    if not args.skip_29b:
        stats_29b = run_bench_29b(
            comfy_dir,
            {"bf16": bf16_29b, "int8_rowwise": q_29b_row, "int8_convrot": q_29b_rot},
            out_dir,
        )
    else:
        print("\n[Skipping 2.9B benchmark as requested — already verified int8_convrot winner!]", flush=True)

    stats_38b = run_bench_38b(
        comfy_dir,
        {"bf16": bf16_38b, "int8_rowwise": q_38b_row, "int8_convrot": q_38b_rot},
        out_dir,
    )

    # Save ONLY the highest-fidelity winning INT8 file per model to Google Drive
    import shutil
    winners = {}
    # 2.9B winner: always int8_convrot if skipped, else highest PSNR
    best_29b_arm = "int8_convrot" if args.skip_29b else (
        "int8_convrot" if stats_29b["int8_convrot"]["mean_psnr_db"] >= stats_29b["int8_rowwise"]["mean_psnr_db"] else "int8_rowwise"
    )
    best_38b_arm = "int8_convrot" if stats_38b["int8_convrot"]["mean_psnr_db"] >= stats_38b["int8_rowwise"]["mean_psnr_db"] else "int8_rowwise"

    for tag, best_arm, row_p, rot_p, out_name in (
        ("29b", best_29b_arm, q_29b_row, q_29b_rot, "Anima-Gem-2.9B-v3-int8.safetensors"),
        ("38b", best_38b_arm, q_38b_row, q_38b_rot, "Anima-Gem-3.8B-v1-int8.safetensors"),
    ):
        src_best = rot_p if best_arm == "int8_convrot" else row_p
        dst_best = winners_dir / out_name
        shutil.copy2(src_best, dst_best)
        sha = sha256_file(dst_best)
        winners[tag] = {
            "winner_arm": best_arm,
            "path": str(dst_best),
            "size_bytes": dst_best.stat().st_size,
            "sha256": sha,
            "autov2": sha[:10].upper(),
        }
        print(f"  Saved {tag} INT8 winner ({best_arm}) -> {dst_best.name} | AutoV2={sha[:10].upper()}", flush=True)

    summary = {
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "quant_meta": q_meta,
        "bench_29b": stats_29b,
        "bench_38b": stats_38b,
        "winners": winners,
        "elapsed_min": round((time.time() - t0_all) / 60.0, 2),
    }
    (out_dir / "int8_bench_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE in {summary['elapsed_min']}m! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
