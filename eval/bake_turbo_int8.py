"""Bake `Anima-Gem-2.9B-Turbo-LoRA.safetensors` into BF16 `Anima-Gem-2.9B-v3.safetensors`
BEFORE INT8 ConvRot quantization -> produces a Standalone `Anima-Gem-2.9B-v3-Turbo-int8.safetensors`.

Why bake BEFORE INT8 quantization:
  1. Zero runtime LoRA patching overhead (single 3.1 GB model, 1 fewer node in ComfyUI).
  2. Optimal INT8 ConvRot scales: per-channel Hadamard rotation & scales are computed on the
     FINAL merged weights `W_bf16 + (alpha/r) * (B @ A)` in float32, instead of adding a LoRA
     delta on top of pre-quantized INT8 weights.
  3. Runs layer-by-layer on any 6 GB GPU (e.g. GTX 1660) in ~15 seconds using < 300 MB VRAM.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.quantize_and_bench_int8 import should_quantize_key


def load_lora_deltas(lora_path: Path) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]:
    """Load ComfyUI LoRA safetensors into dict:
       normalized_weight_key ('blocks.0.self_attn.q_proj.weight') -> (down, up, scale).
    """
    grouped: Dict[str, Dict[str, torch.Tensor]] = {}
    with safe_open(str(lora_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            for suffix in (".lora_down.weight", ".lora_up.weight", ".alpha"):
                if k.endswith(suffix):
                    prefix = k[:-len(suffix)]
                    # Normalize prefix by stripping leading diffusion_model. / net.
                    norm = prefix
                    for lead in ("diffusion_model.", "model.diffusion_model.", "net."):
                        if norm.startswith(lead):
                            norm = norm[len(lead):]
                    grouped.setdefault(norm, {})[suffix] = f.get_tensor(k)
                    break

    deltas: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]] = {}
    for norm, parts in grouped.items():
        if ".lora_down.weight" not in parts or ".lora_up.weight" not in parts:
            continue
        down = parts[".lora_down.weight"]
        up = parts[".lora_up.weight"]
        rank = int(down.shape[0])
        alpha = float(parts[".alpha"].item()) if ".alpha" in parts else float(rank)
        deltas[f"{norm}.weight"] = (down, up, alpha / float(rank))
    return deltas


def strip_base_prefix(key: str) -> str:
    for lead in ("model.diffusion_model.", "diffusion_model.", "net."):
        if key.startswith(lead):
            return key[len(lead):]
    return key


def bake_and_quantize(
    base_bf16_path: Path,
    lora_path: Path,
    out_path: Path,
    strength: float = 1.0,
    convrot: bool = True,
    groupsize: int = 256,
) -> Dict[str, Any]:
    from comfy_kitchen.tensor import TensorWiseINT8Layout

    t0 = time.time()
    deltas = load_lora_deltas(lora_path)
    print(f"[Bake] Loaded {len(deltas)} LoRA layers from {lora_path.name} (strength={strength})", flush=True)
    assert len(deltas) > 0, f"No LoRA layers found in {lora_path}"

    quant_conf: Dict[str, Any] = {"format": "int8_tensorwise"}
    if convrot:
        quant_conf["convrot"] = True
        quant_conf["convrot_groupsize"] = groupsize
    conf_tensor = torch.tensor(list(json.dumps(quant_conf).encode("utf-8")), dtype=torch.uint8)

    out_sd: Dict[str, torch.Tensor] = {}
    baked_count = 0
    quant_count = 0
    kept_count = 0
    matched_norm_keys = set()
    delta_norms = []

    with safe_open(str(base_bf16_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        keys = list(f.keys())
        for k in keys:
            t = f.get_tensor(k)
            norm_k = strip_base_prefix(k)
            has_delta = norm_k in deltas

            if has_delta:
                down, up, scale = deltas[norm_k]
                # Merge in exact float32 on GPU before quantization!
                w_f32 = t.to(device="cuda", dtype=torch.float32)
                d_gpu = down.to(device="cuda", dtype=torch.float32)
                u_gpu = up.to(device="cuda", dtype=torch.float32)
                delta = (u_gpu @ d_gpu) * (scale * strength)
                assert delta.shape == w_f32.shape, f"Shape mismatch on {k}: {delta.shape} vs {w_f32.shape}"
                delta_norms.append(float(delta.norm().item()))
                w_merged_bf16 = (w_f32 + delta).to(torch.bfloat16)
                del w_f32, d_gpu, u_gpu, delta
                baked_count += 1
                matched_norm_keys.add(norm_k)
            else:
                w_merged_bf16 = None

            if should_quantize_key(k, tuple(t.shape)):
                w_gpu = w_merged_bf16 if w_merged_bf16 is not None else t.to(device="cuda", dtype=torch.bfloat16)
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
                quant_count += 1
                del w_gpu, qdata, params
            else:
                if w_merged_bf16 is not None:
                    out_sd[k] = w_merged_bf16.to("cpu").contiguous()
                    del w_merged_bf16
                else:
                    out_sd[k] = t
                kept_count += 1

    unmatched = set(deltas.keys()) - matched_norm_keys
    assert not unmatched, f"FATAL: {len(unmatched)} LoRA keys did NOT match base model! Sample: {sorted(unmatched)[:5]}"

    meta["anima_gem_quant"] = f"int8_convrot_g{groupsize}" if convrot else "int8_rowwise"
    meta["anima_gem_turbo_baked"] = "true"
    meta["anima_gem_turbo_lora"] = lora_path.name
    meta["anima_gem_turbo_strength"] = f"{strength:.4f}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Bake] Saving {len(out_sd)} tensors to {out_path}...", flush=True)
    save_file(out_sd, str(out_path), metadata=meta)

    del out_sd
    torch.cuda.empty_cache()
    gc.collect()

    h = hashlib.sha256()
    with out_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    sha256 = h.hexdigest()
    size_bytes = out_path.stat().st_size
    dt = time.time() - t0
    print(
        f"[Bake] DONE in {dt:.1f}s!\n"
        f"  File       : {out_path} ({size_bytes / 1e9:.3f} GB)\n"
        f"  Baked LoRA : {baked_count}/{len(deltas)} layers (mean ||dW||_F={sum(delta_norms)/len(delta_norms):.4f})\n"
        f"  Quantized  : {quant_count} INT8 ConvRot-g{groupsize} layers, {kept_count} BF16 tensors\n"
        f"  SHA-256    : {sha256}\n"
        f"  AutoV2     : {sha256[:10].upper()}",
        flush=True,
    )
    return {
        "out_path": str(out_path),
        "size_bytes": size_bytes,
        "baked_layers": baked_count,
        "quant_layers": quant_count,
        "bf16_tensors": kept_count,
        "sha256": sha256,
        "autov2": sha256[:10].upper(),
        "time_s": round(dt, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Bake Turbo LoRA into BF16 Anima-Gem BEFORE INT8 ConvRot quantization")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--lora", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--no-convrot", action="store_true")
    ap.add_argument("--groupsize", type=int, default=256)
    args = ap.parse_args()
    bake_and_quantize(
        args.base,
        args.lora,
        args.out,
        strength=args.strength,
        convrot=not args.no_convrot,
        groupsize=args.groupsize,
    )


if __name__ == "__main__":
    main()
