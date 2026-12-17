"""Shared Anima-2.9B Diffusers utilities: exact Wan VAE normalization, 40-layer DoRA/LoRA, bucketing, and Flow Matching helpers."""

from __future__ import annotations

import math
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


def choose_aspect_bucket(width: int, height: int) -> Tuple[int, int]:
    """Select the closest 1024px-area bucket divisible by 16."""
    ar = width / max(height, 1)
    return min(ASPECT_BUCKETS, key=lambda b: abs((b[0] / b[1]) - ar))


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
):
    """Attach PEFT LoRA/DoRA across ALL 40 CosmosTransformer3DModel blocks (attention + FFN)."""
    from peft import LoraConfig, get_peft_model

    target_modules = [
        "to_q",
        "to_k",
        "to_v",
        "to_out.0",
        "ff.net.0.proj",
        "ff.net.2",
    ]
    cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        use_dora=use_dora,
        target_modules=target_modules,
        init_lora_weights="gaussian",
    )
    peft_model = get_peft_model(transformer, cfg)
    peft_model.print_trainable_parameters()
    return peft_model


def load_anima_pipeline(
    model_id: str = "CalamitousFelicitousness/Anima-2.9B-Preview-v1-Diffusers",
    lora_path: Optional[str] = None,
    comfy_ckpt: Optional[str] = None,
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
) -> None:
    """Merge sequential Stage 1 + Stage 2 adapters into full Anima-2.9B weights and save."""
    import shutil
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from safetensors.torch import save_file

    src_dir = Path(model_id) if Path(model_id).exists() else Path(snapshot_download(repo_id=model_id))
    pipe = load_anima_pipeline(model_id=str(src_dir), dtype=dtype, device="cpu")
    for ckpt in stage_checkpoints:
        lp = Path(ckpt)
        adapter_dir = lp / "transformer_lora" if (lp / "transformer_lora").exists() else lp
        print(f"Merging adapter from {adapter_dir}...")
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(adapter_dir))
        pipe.transformer = pipe.transformer.merge_and_unload()
        llm_ckpt = lp / "llm_adapter.pt"
        if llm_ckpt.exists():
            pipe.llm_adapter.load_state_dict(torch.load(llm_ckpt, map_location="cpu", weights_only=True))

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
    save_file(comfy_sd, str(export_dir / "Anima-Gem-2.9B-v1.safetensors"), metadata={"format": "pt"})
    print(f"Exported merged Diffusers pipeline & ComfyUI 928-key Anima-Gem-2.9B-v1.safetensors to {export_dir}")
