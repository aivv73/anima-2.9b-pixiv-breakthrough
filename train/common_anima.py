"""Shared Anima-2.9B Diffusers utilities: exact Wan VAE normalization, 40-layer DoRA/LoRA, bucketing, and Flow Matching helpers."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ASPECT_BUCKETS: List[Tuple[int, int]] = [
    (768, 1280),
    (832, 1216),
    (896, 1152),
    (1024, 1024),
    (1152, 896),
    (1216, 832),
    (1280, 768),
]


ASPECT_BUCKETS_HIRES: List[Tuple[int, int]] = [
    (960, 1536),
    (1024, 1536),
    (1088, 1408),
    (1280, 1280),
    (1408, 1088),
    (1536, 1024),
    (1536, 960),
]


def choose_aspect_bucket(width: int, height: int, hires: bool = False) -> Tuple[int, int]:
    """Select the closest 1024px-area (or 1280px-area if `hires=True`) bucket divisible by 16."""
    ar = width / max(height, 1)
    buckets = ASPECT_BUCKETS_HIRES if hires else ASPECT_BUCKETS
    return min(buckets, key=lambda b: abs((b[0] / b[1]) - ar))


def resize_and_center_crop(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Aspect-preserving resize + center crop to exact bucket dimensions."""
    img = img.convert("RGB")
    src_w, src_h = img.size
    scale = max(target_w / src_w, target_h / src_h)
    new_w = max(target_w, int(round(src_w * scale)))
    new_h = max(target_h, int(round(src_h * scale)))
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return img.crop((left, top, left + target_w, top + target_h))


def get_wan_vae_stats(vae, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (latents_mean, latents_std) tensors matching AnimaTextToImagePipeline."""
    z_dim = vae.config.z_dim
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=dtype).view(1, z_dim, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=dtype).view(1, z_dim, 1, 1, 1)
    return mean, std


@torch.no_grad()
def encode_image_to_normalized_latent(
    vae,
    img: Image.Image,
    target_w: int,
    target_h: int,
    device: torch.device,
) -> torch.Tensor:
    """Encode PIL image into normalized Anima Wan-VAE latent x_0 of shape [1, 16, 1, H//8, W//8] (float32)."""
    cropped = resize_and_center_crop(img, target_w, target_h)
    arr = np.asarray(cropped, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)  # [1, 3, 1, H, W]
    tensor = tensor.to(device=device, dtype=vae.dtype)

    posterior = vae.encode(tensor).latent_dist
    z = posterior.mode().float()  # deterministic clean latent for caching
    mean, std = get_wan_vae_stats(vae, device=device, dtype=torch.float32)
    x_0 = (z - mean) / std
    return x_0


def sample_flow_sigmas(
    batch_size: int,
    device: torch.device,
    shift: float = 3.0,
    mean: float = 0.0,
    std: float = 1.0,
) -> torch.Tensor:
    """Logit-normal timestep sampling with FlowMatch shift=3.0 (matching Anima scheduler)."""
    u = torch.sigmoid(torch.randn(batch_size, device=device, dtype=torch.float32) * std + mean)
    sigma = (shift * u) / (1.0 + (shift - 1.0) * u)
    return sigma.clamp(1e-4, 1.0 - 1e-4)


def attach_40layer_dora(
    transformer: nn.Module,
    rank: int = 64,
    alpha: int = 64,
    use_dora: bool = True,
    dropout: float = 0.0,
    attn_rank: Optional[int] = None,
):
    """Attach PEFT LoRA/DoRA across ALL 40 CosmosTransformer3DModel blocks (attention + FFN).

    When `attn_rank` is specified and differs from `rank`, attention projections (`to_q/k/v/out.0`)
    use `attn_rank` (with proportionally scaled alpha) while MLP projections (`ff.net.*`) keep `rank`.
    """
    from peft import LoraConfig, get_peft_model

    target_modules = [
        "to_q",
        "to_k",
        "to_v",
        "to_out.0",
        "ff.net.0.proj",
        "ff.net.2",
    ]
    kwargs = {}
    if attn_rank is not None and attn_rank != rank:
        attn_alpha = max(1, int(round(alpha * attn_rank / max(rank, 1))))
        kwargs["rank_pattern"] = {
            "to_q": attn_rank,
            "to_k": attn_rank,
            "to_v": attn_rank,
            r"to_out\.0": attn_rank,
        }
        kwargs["alpha_pattern"] = {
            "to_q": attn_alpha,
            "to_k": attn_alpha,
            "to_v": attn_alpha,
            r"to_out\.0": attn_alpha,
        }
        print(
            f"[LoRA] Split rank enabled: MLP r={rank} (alpha={alpha}), "
            f"Attention r={attn_rank} (alpha={attn_alpha})",
            flush=True,
        )
    cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        use_dora=use_dora,
        target_modules=target_modules,
        init_lora_weights="gaussian",
        **kwargs,
    )
    peft_model = get_peft_model(transformer, cfg)
    peft_model.print_trainable_parameters()
    if attn_rank is not None and attn_rank != rank:
        seen: Dict[str, set] = {}
        for name, p in peft_model.named_parameters():
            if "lora_A" in name and p.ndim == 2:
                suffix = next((m for m in target_modules if f".{m}." in name), "other")
                seen.setdefault(suffix, set()).add(int(p.shape[0]))
        print(f"[LoRA] Verified actual lora_A ranks by module: { {k: sorted(v) for k, v in sorted(seen.items())} }", flush=True)
    return peft_model


_BLOCK_IDX_RE = re.compile(r"transformer_blocks\.(\d+)\.")
_ATTN_TOKENS = (".to_q.", ".to_k.", ".to_v.", ".to_out.0.")
_CROSS_ATTN_V_TOKEN = ".attn2.to_v."


def build_layerwise_param_groups(
    transformer: nn.Module,
    base_lr: float,
    attn_lr_mult: float = 1.0,
    early_lr_mult: float = 1.0,
    early_blocks: int = 13,
    late_cv_lr_mult: float = 1.0,
    late_blocks_start: int = 30,
) -> List[Dict]:
    """Split trainable transformer params into AdamW groups with optional attention, early-block, and late cross-attn V LR scaling."""
    if attn_lr_mult == 1.0 and early_lr_mult == 1.0 and late_cv_lr_mult == 1.0:
        return [{"params": [p for p in transformer.parameters() if p.requires_grad], "lr": base_lr}]

    buckets: Dict[Tuple[bool, bool, bool], List[nn.Parameter]] = {}
    for name, p in transformer.named_parameters():
        if not p.requires_grad:
            continue
        is_attn = any(tok in name for tok in _ATTN_TOKENS)
        m = _BLOCK_IDX_RE.search(name)
        blk = int(m.group(1)) if m else None
        is_early = blk is not None and blk < early_blocks
        is_late_cv = (
            late_cv_lr_mult != 1.0
            and blk is not None
            and blk >= late_blocks_start
            and _CROSS_ATTN_V_TOKEN in name
        )
        buckets.setdefault((is_attn, is_early, is_late_cv), []).append(p)

    groups: List[Dict] = []
    for (is_attn, is_early, is_late_cv), params in sorted(buckets.items()):
        mult = (
            (attn_lr_mult if is_attn else 1.0)
            * (early_lr_mult if is_early else 1.0)
            * (late_cv_lr_mult if is_late_cv else 1.0)
        )
        lr = base_lr * mult
        region = f"early0-{early_blocks-1}" if is_early else "midlate"
        if is_late_cv:
            region = f"latecv{late_blocks_start}+"
        label = f"{'attn' if is_attn else 'mlp'}_{region}"
        n_el = sum(p.numel() for p in params)
        print(f"[Optim] group={label:18s} | tensors={len(params):4d} | params={n_el/1e6:6.2f}M | lr={lr:.3e} ({mult:.3f}x)", flush=True)
        groups.append({"params": params, "lr": lr})
    return groups


def load_llm_adapter_pt(llm_adapter: nn.Module, path: str | Path, dtype: torch.dtype = torch.bfloat16) -> int:
    """Load an `llm_adapter` state_dict `.pt` (or `.safetensors`), stripping `net.llm_adapter.` if present."""
    p = Path(path)
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        raw = load_file(str(p), device="cpu")
    else:
        raw = torch.load(p, map_location="cpu", weights_only=True)
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        dk = k
        for pref in ("model.diffusion_model.llm_adapter.", "diffusion_model.llm_adapter.", "net.llm_adapter.", "llm_adapter."):
            if dk.startswith(pref):
                dk = dk[len(pref) :]
                break
        cleaned[dk] = v.to(dtype=dtype) if v.dtype != dtype else v
    llm_adapter.load_state_dict(cleaned, strict=True)
    print(f"Loaded explicit llm_adapter override ({len(cleaned)} tensors) from {p}", flush=True)
    return len(cleaned)


def load_anima_pipeline(
    model_id: str = "CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers",
    lora_path: Optional[str] = None,
    comfy_ckpt: Optional[str] = None,
    llm_adapter_pt: Optional[str] = None,
    merge_lora: bool = False,
    keep_base_llm_adapter: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    """Load Anima-2.9B Diffusers pipeline explicitly (handles custom pipeline.py + AnimaLLMAdapter)."""
    import importlib.util
    import sys
    from diffusers import AutoencoderKLWan, CosmosTransformer3DModel, FlowMatchEulerDiscreteScheduler
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer, T5TokenizerFast

    local_dir = Path(model_id)
    if not local_dir.exists():
        local_dir = Path(snapshot_download(repo_id=model_id))

    def _load_py_module(mod_name: str, file_path: Path):
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    llm_mod = _load_py_module("modeling_llm_adapter", local_dir / "llm_adapter" / "modeling_llm_adapter.py")
    pipe_mod = _load_py_module("anima_pipeline_custom", local_dir / "pipeline.py")

    AnimaLLMAdapter = llm_mod.AnimaLLMAdapter
    AnimaTextToImagePipeline = pipe_mod.AnimaTextToImagePipeline

    text_encoder = AutoModel.from_pretrained(str(local_dir / "text_encoder"), torch_dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(str(local_dir / "tokenizer"))
    t5_tokenizer = T5TokenizerFast.from_pretrained(str(local_dir / "t5_tokenizer"))
    llm_adapter = AnimaLLMAdapter.from_pretrained(str(local_dir / "llm_adapter"), torch_dtype=dtype)
    transformer = CosmosTransformer3DModel.from_pretrained(str(local_dir / "transformer"), torch_dtype=dtype)
    vae = AutoencoderKLWan.from_pretrained(str(local_dir / "vae"), torch_dtype=dtype)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(local_dir / "scheduler"))

    pipe = AnimaTextToImagePipeline(
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        t5_tokenizer=t5_tokenizer,
        llm_adapter=llm_adapter,
        transformer=transformer,
        vae=vae,
        scheduler=scheduler,
    )

    if comfy_ckpt:
        from train.convert_to_comfyui import load_comfyui_into_anima_pipeline

        load_comfyui_into_anima_pipeline(
            pipe,
            comfy_ckpt,
            dtype=dtype,
            keep_base_llm_adapter=keep_base_llm_adapter,
        )

    if lora_path:
        lp = Path(lora_path)
        adapter_dir = lp / "transformer_lora" if (lp / "transformer_lora").exists() else lp
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(adapter_dir))
        if merge_lora:
            pipe.transformer = pipe.transformer.merge_and_unload()
        llm_adapter_ckpt = lp / "llm_adapter.pt"
        if llm_adapter_ckpt.exists() and not keep_base_llm_adapter:
            state = torch.load(llm_adapter_ckpt, map_location="cpu", weights_only=True)
            pipe.llm_adapter.load_state_dict(state, strict=True)
            print(f"Loaded harmonized llm_adapter from {llm_adapter_ckpt}")
        elif keep_base_llm_adapter and llm_adapter_ckpt.exists():
            print("Keeping original frozen base Anima-2.9B llm_adapter (--keep-base-llm-adapter).")

    if llm_adapter_pt:
        load_llm_adapter_pt(pipe.llm_adapter, llm_adapter_pt, dtype=dtype)

    pipe.to(device)
    return pipe


def save_anima_checkpoint(
    out_dir: Path,
    transformer,
    llm_adapter: Optional[nn.Module] = None,
    meta: Optional[Dict] = None,
) -> None:
    """Save PEFT transformer adapter + optional llm_adapter + metadata cleanly."""
    import json

    out_dir.mkdir(parents=True, exist_ok=True)
    transformer.save_pretrained(str(out_dir / "transformer_lora"))
    if llm_adapter is not None:
        torch.save(llm_adapter.state_dict(), out_dir / "llm_adapter.pt")
    if meta is not None:
        (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def export_merged_diffusers_and_safetensors(
    model_id: str,
    stage_checkpoints: List[str],
    export_dir: Path,
    dtype: torch.dtype = torch.bfloat16,
    comfy_ckpt: Optional[str] = None,
    llm_adapter_pt: Optional[str] = None,
    out_filename: str = "Anima-Gem-2.9B-v1.safetensors",
    ref_schema_json: Optional[Path] = None,
) -> None:
    """Merge sequential Stage 1 + Stage 2 adapters into full Anima-2.9B weights and save."""
    import json
    import shutil
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from safetensors.torch import save_file

    src_dir = Path(model_id) if Path(model_id).exists() else Path(snapshot_download(repo_id=model_id))
    pipe = load_anima_pipeline(
        model_id=str(src_dir),
        comfy_ckpt=comfy_ckpt,
        llm_adapter_pt=llm_adapter_pt,
        dtype=dtype,
        device="cpu",
    )
    for ckpt in stage_checkpoints:
        lp = Path(ckpt)
        adapter_dir = lp / "transformer_lora" if (lp / "transformer_lora").exists() else lp
        print(f"Merging adapter from {adapter_dir}...")
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(adapter_dir))
        pipe.transformer = pipe.transformer.merge_and_unload()
        llm_ckpt = lp / "llm_adapter.pt"
        if llm_ckpt.exists() and not llm_adapter_pt:
            load_llm_adapter_pt(pipe.llm_adapter, llm_ckpt, dtype=dtype)

    export_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = export_dir / "diffusers_merged"
    pipe.save_pretrained(str(merged_dir))
    # Preserve custom pipeline.py and modeling_llm_adapter.py so merged dir loads identically
    shutil.copy2(src_dir / "pipeline.py", merged_dir / "pipeline.py")
    (merged_dir / "llm_adapter").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        src_dir / "llm_adapter" / "modeling_llm_adapter.py",
        merged_dir / "llm_adapter" / "modeling_llm_adapter.py",
    )

    from train.convert_to_comfyui import convert_state_dicts_to_comfyui

    comfy_sd = convert_state_dicts_to_comfyui(
        pipe.transformer.state_dict(),
        pipe.llm_adapter.state_dict(),
        dtype=torch.bfloat16,
    )
    if ref_schema_json is None:
        default_ref = Path(__file__).resolve().parents[1] / "release_v1" / "ref_keys_928.json"
        if default_ref.exists():
            ref_schema_json = default_ref
    if ref_schema_json is not None and ref_schema_json.exists():
        ref = json.loads(ref_schema_json.read_text(encoding="utf-8"))
        got = {k: ["BF16", list(v.shape)] for k, v in comfy_sd.items()}
        if got != ref:
            raise AssertionError(
                f"Exported checkpoint schema mismatch vs {ref_schema_json}: "
                f"missing={len(set(ref)-set(got))}, extra={len(set(got)-set(ref))}"
            )
        print(f"Verified all {len(ref)} keys, shapes, and BF16 dtypes against {ref_schema_json}", flush=True)
    out_st = export_dir / out_filename
    save_file(comfy_sd, str(out_st), metadata={"format": "pt"})
    print(f"Exported merged Diffusers pipeline & ComfyUI 928-key {out_filename} ({out_st.stat().st_size:,} bytes) to {export_dir}")
