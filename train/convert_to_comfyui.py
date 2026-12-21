"""Convert Anima (2B / 2.9B 40L / 3.8B 52L) Diffusers <-> ComfyUI / Forge-Neo single-file safetensors.

Supports 28-layer (2B), 40-layer (2.9B, 928 keys w/ pos_embedder), and 52-layer (3.8B, 1,165 keys
without pos_embedder or 1,168 keys with pos_embedder) checkpoints with automatic layer-count
detection and exact round-trip fidelity.

Usage:
    python3 train/convert_to_comfyui.py \
        --diffusers-dir /path/to/diffusers_merged \
        --out /path/to/Anima-Gem-3.8B-v1.safetensors
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from safetensors.torch import load_file, save_file

NON_BLOCK_MAP: Dict[str, str] = {
    "norm_out.linear_1.weight": "net.final_layer.adaln_modulation.1.weight",
    "norm_out.linear_2.weight": "net.final_layer.adaln_modulation.2.weight",
    "proj_out.weight": "net.final_layer.linear.weight",
    "time_embed.t_embedder.linear_1.weight": "net.t_embedder.1.linear_1.weight",
    "time_embed.t_embedder.linear_2.weight": "net.t_embedder.1.linear_2.weight",
    "time_embed.norm.weight": "net.t_embedding_norm.weight",
    "patch_embed.proj.weight": "net.x_embedder.proj.1.weight",
}

BLOCK_SUFFIX_MAP: Dict[str, str] = {
    "norm1.linear_1.weight": "adaln_modulation_self_attn.1.weight",
    "norm1.linear_2.weight": "adaln_modulation_self_attn.2.weight",
    "norm2.linear_1.weight": "adaln_modulation_cross_attn.1.weight",
    "norm2.linear_2.weight": "adaln_modulation_cross_attn.2.weight",
    "norm3.linear_1.weight": "adaln_modulation_mlp.1.weight",
    "norm3.linear_2.weight": "adaln_modulation_mlp.2.weight",
    "attn1.to_q.weight": "self_attn.q_proj.weight",
    "attn1.to_k.weight": "self_attn.k_proj.weight",
    "attn1.to_v.weight": "self_attn.v_proj.weight",
    "attn1.to_out.0.weight": "self_attn.output_proj.weight",
    "attn1.norm_q.weight": "self_attn.q_norm.weight",
    "attn1.norm_k.weight": "self_attn.k_norm.weight",
    "attn2.to_q.weight": "cross_attn.q_proj.weight",
    "attn2.to_k.weight": "cross_attn.k_proj.weight",
    "attn2.to_v.weight": "cross_attn.v_proj.weight",
    "attn2.to_out.0.weight": "cross_attn.output_proj.weight",
    "attn2.norm_q.weight": "cross_attn.q_norm.weight",
    "attn2.norm_k.weight": "cross_attn.k_norm.weight",
    "ff.net.0.proj.weight": "mlp.layer1.weight",
    "ff.net.2.weight": "mlp.layer2.weight",
}

_BLOCK_RE = re.compile(r"^transformer_blocks\.(\d+)\.(.+)$")
_COMFY_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.(.+)$")
_COMFY_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "net.")


def _strip_comfy_prefix(key: str) -> str:
    for prefix in _COMFY_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


INV_NON_BLOCK_MAP: Dict[str, str] = {_strip_comfy_prefix(v): k for k, v in NON_BLOCK_MAP.items()}
INV_BLOCK_SUFFIX_MAP: Dict[str, str] = {v: k for k, v in BLOCK_SUFFIX_MAP.items()}


def map_transformer_key(diffusers_key: str) -> str:
    if diffusers_key in NON_BLOCK_MAP:
        return NON_BLOCK_MAP[diffusers_key]
    m = _BLOCK_RE.match(diffusers_key)
    if not m:
        raise KeyError(f"Unmapped Diffusers transformer key: {diffusers_key}")
    idx, suffix = m.group(1), m.group(2)
    if suffix not in BLOCK_SUFFIX_MAP:
        raise KeyError(f"Unmapped Diffusers block suffix in {diffusers_key}: {suffix}")
    return f"net.blocks.{idx}.{BLOCK_SUFFIX_MAP[suffix]}"


def map_comfyui_key(comfy_key: str) -> Tuple[str, str]:
    """Map a ComfyUI/Forge-Neo single-file key to `(component, diffusers_key)`.

    Supports `net.*`, `model.diffusion_model.*`, `diffusion_model.*`, and bare prefixes.
    Returns `component` in `{"transformer", "llm_adapter", "ignore"}`.
    """
    bare = _strip_comfy_prefix(comfy_key)
    if bare.startswith("pos_embedder.") or bare.startswith("anima_v2_connector."):
        return "ignore", bare
    if bare.startswith("llm_adapter."):
        return "llm_adapter", bare[len("llm_adapter.") :]
    if bare in INV_NON_BLOCK_MAP:
        return "transformer", INV_NON_BLOCK_MAP[bare]
    m = _COMFY_BLOCK_RE.match(bare)
    if not m:
        raise KeyError(f"Unmapped ComfyUI Anima key: {comfy_key} (bare={bare})")
    idx, suffix = m.group(1), m.group(2)
    if suffix not in INV_BLOCK_SUFFIX_MAP:
        raise KeyError(f"Unmapped ComfyUI block suffix in {comfy_key}: {suffix}")
    return "transformer", f"transformer_blocks.{idx}.{INV_BLOCK_SUFFIX_MAP[suffix]}"


def build_pos_embedder_buffers(dtype: torch.dtype = torch.bfloat16) -> Dict[str, torch.Tensor]:
    """Exact constant buffers verified byte-for-byte against Gazingstars123/Anima-2.9B-preview-v1."""
    return {
        "net.pos_embedder.dim_spatial_range": (torch.arange(21, dtype=torch.float32) / 21.0).to(dtype).contiguous(),
        "net.pos_embedder.dim_temporal_range": (torch.arange(22, dtype=torch.float32) / 22.0).to(dtype).contiguous(),
        "net.pos_embedder.seq": torch.arange(256, dtype=torch.float32).to(dtype).contiguous(),
    }


def _load_component_state(comp_dir: Path) -> Dict[str, torch.Tensor]:
    single = comp_dir / "diffusion_pytorch_model.safetensors"
    if single.exists():
        return load_file(str(single), device="cpu")
    single_m = comp_dir / "model.safetensors"
    if single_m.exists():
        return load_file(str(single_m), device="cpu")
    idx_file = comp_dir / "diffusion_pytorch_model.safetensors.index.json"
    if idx_file.exists():
        idx = json.loads(idx_file.read_text(encoding="utf-8"))
        out: Dict[str, torch.Tensor] = {}
        for shard in sorted(set(idx["weight_map"].values())):
            out.update(load_file(str(comp_dir / shard), device="cpu"))
        return out
    raise FileNotFoundError(f"No safetensors weights found in {comp_dir}")


def infer_num_layers_from_diffusers(transformer_sd: Dict[str, torch.Tensor]) -> int:
    max_idx = -1
    for k in transformer_sd:
        m = _BLOCK_RE.match(k)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    if max_idx < 0:
        raise ValueError("Could not infer num_layers from Diffusers transformer state_dict")
    return max_idx + 1


def infer_num_layers_from_comfyui(comfy_sd: Dict[str, torch.Tensor]) -> int:
    max_idx = -1
    for k in comfy_sd:
        bare = _strip_comfy_prefix(k)
        m = _COMFY_BLOCK_RE.match(bare)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    if max_idx < 0:
        raise ValueError("Could not infer num_layers from ComfyUI state_dict")
    return max_idx + 1


def detect_comfy_prefix(comfy_sd: Dict[str, torch.Tensor]) -> str:
    """Detect the top-level key prefix used by a ComfyUI Anima checkpoint (`net.`, `model.diffusion_model.`, `diffusion_model.`, or ``)."""
    for k in comfy_sd:
        for pref in _COMFY_PREFIXES:
            if k.startswith(pref):
                return pref
    return ""


def convert_state_dicts_to_comfyui(
    transformer_sd: Dict[str, torch.Tensor],
    llm_adapter_sd: Dict[str, torch.Tensor],
    dtype: torch.dtype = torch.bfloat16,
    expected_layers: Optional[int] = None,
    include_pos_embedder: bool = True,
    comfy_prefix: str = "net.",
) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}

    if expected_layers is None:
        expected_layers = infer_num_layers_from_diffusers(transformer_sd)

    for k, v in transformer_sd.items():
        if k.startswith("rope.") or k.startswith("pos_embed."):
            continue
        bare_ck = _strip_comfy_prefix(map_transformer_key(k))
        out[f"{comfy_prefix}{bare_ck}"] = v.detach().to(device="cpu", dtype=dtype).contiguous()

    expected_tf = len(NON_BLOCK_MAP) + expected_layers * len(BLOCK_SUFFIX_MAP)
    if len(out) != expected_tf:
        raise ValueError(
            f"Expected {expected_tf} transformer tensors ({expected_layers}L), got {len(out)}"
        )

    for k, v in llm_adapter_sd.items():
        out[f"{comfy_prefix}llm_adapter.{k}"] = v.detach().to(device="cpu", dtype=dtype).contiguous()

    if include_pos_embedder:
        for pk, pv in build_pos_embedder_buffers(dtype=dtype).items():
            out[f"{comfy_prefix}{_strip_comfy_prefix(pk)}"] = pv
    return out


def convert_comfyui_state_dict_to_diffusers(
    comfy_sd: Dict[str, torch.Tensor],
    dtype: Optional[torch.dtype] = None,
    expected_layers: Optional[int] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], int]:
    """Split a ComfyUI/Forge-Neo Anima (28L/40L/52L) state dict into `(transformer_sd, llm_adapter_sd, ignored)`."""
    if expected_layers is None:
        expected_layers = infer_num_layers_from_comfyui(comfy_sd)

    tf_sd: Dict[str, torch.Tensor] = {}
    la_sd: Dict[str, torch.Tensor] = {}
    ignored = 0
    for k, v in comfy_sd.items():
        comp, dk = map_comfyui_key(k)
        if comp == "ignore":
            ignored += 1
            continue
        t = v.to(dtype=dtype) if dtype is not None and v.dtype != dtype else v
        if comp == "transformer":
            tf_sd[dk] = t
        else:
            la_sd[dk] = t
    expected_tf = len(NON_BLOCK_MAP) + expected_layers * len(BLOCK_SUFFIX_MAP)
    if len(tf_sd) != expected_tf:
        raise ValueError(
            f"Expected {expected_tf} transformer tensors ({expected_layers}L), got {len(tf_sd)}"
        )
    return tf_sd, la_sd, ignored


def build_cosmos_transformer_from_comfyui(
    ckpt_path: str | Path,
    base_transformer_config: Dict,
    dtype: torch.dtype = torch.bfloat16,
):
    """Instantiate a Diffusers CosmosTransformer3DModel matching the checkpoint's layer count (28L/40L/52L)."""
    import gc
    from diffusers import CosmosTransformer3DModel

    path = Path(ckpt_path)
    raw_sd = load_file(str(path), device="cpu")
    n_layers = infer_num_layers_from_comfyui(raw_sd)
    tf_sd, la_sd, ignored = convert_comfyui_state_dict_to_diffusers(
        raw_sd, dtype=dtype, expected_layers=n_layers
    )
    del raw_sd

    cfg = dict(base_transformer_config)
    cfg["num_layers"] = n_layers
    transformer = CosmosTransformer3DModel.from_config(cfg).to(dtype=dtype)
    incompat = transformer.load_state_dict(tf_sd, strict=False)
    bad_missing = [
        k for k in incompat.missing_keys if not (k.startswith("rope.") or k.startswith("pos_embed."))
    ]
    if bad_missing or incompat.unexpected_keys:
        raise RuntimeError(
            f"Transformer mismatch loading {path.name} ({n_layers}L): "
            f"missing={bad_missing[:10]}, unexpected={incompat.unexpected_keys[:10]}"
        )
    n_tf = len(tf_sd)
    del tf_sd
    gc.collect()
    print(
        f"Built CosmosTransformer3DModel({n_layers}L) from {path.name}: "
        f"{n_tf} transformer tensors, {len(la_sd)} llm_adapter tensors (ignored {ignored}).",
        flush=True,
    )
    return transformer, la_sd, n_layers


def load_comfyui_into_anima_pipeline(
    pipe,
    ckpt_path: str | Path,
    dtype: torch.dtype = torch.bfloat16,
    keep_base_llm_adapter: bool = False,
    base_llm_adapter_sd: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, int]:
    """Load a single-file ComfyUI/Forge-Neo Anima-2.9B `.safetensors` into an existing pipeline in place."""
    import gc

    path = Path(ckpt_path)
    raw_sd = load_file(str(path), device="cpu")
    n_layers = infer_num_layers_from_comfyui(raw_sd)
    tf_sd, la_sd, ignored = convert_comfyui_state_dict_to_diffusers(
        raw_sd, dtype=dtype, expected_layers=n_layers
    )
    del raw_sd

    cur_layers = int(getattr(pipe.transformer.config, "num_layers", len(pipe.transformer.transformer_blocks)))
    if cur_layers != n_layers:
        from diffusers import CosmosTransformer3DModel

        cfg = dict(pipe.transformer.config)
        cfg["num_layers"] = n_layers
        pipe.transformer = CosmosTransformer3DModel.from_config(cfg).to(dtype=dtype)
        print(f"Rebuilt pipe.transformer for {n_layers}L (was {cur_layers}L) to match {path.name}.", flush=True)

    incompat = pipe.transformer.load_state_dict(tf_sd, strict=False)
    bad_missing = [k for k in incompat.missing_keys if not (k.startswith("rope.") or k.startswith("pos_embed."))]
    if bad_missing or incompat.unexpected_keys:
        raise RuntimeError(
            f"Transformer mismatch loading {path.name}: missing={bad_missing[:10]}, "
            f"unexpected={incompat.unexpected_keys[:10]}"
        )
    n_tf = len(tf_sd)
    del tf_sd

    n_la = 0
    if la_sd and not keep_base_llm_adapter:
        pipe.llm_adapter.load_state_dict(la_sd, strict=True)
        n_la = len(la_sd)
    elif base_llm_adapter_sd is not None:
        pipe.llm_adapter.load_state_dict(base_llm_adapter_sd, strict=True)
    elif not la_sd:
        print(f"[Warn] {path.name} has no bundled llm_adapter; keeping current llm_adapter weights.")
    del la_sd
    gc.collect()

    print(
        f"Loaded ComfyUI checkpoint {path.name}: {n_tf} transformer tensors, "
        f"{n_la} llm_adapter tensors (ignored {ignored} pos_embedder buffers)."
    )
    return {"transformer": n_tf, "llm_adapter": n_la, "ignored": ignored}


def convert_diffusers_to_comfyui(
    diffusers_dir: Path,
    out_path: Path,
    ref_schema_json: Optional[Path] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[int, int]:
    tf_sd = _load_component_state(diffusers_dir / "transformer")
    la_sd = _load_component_state(diffusers_dir / "llm_adapter")
    comfy_sd = convert_state_dicts_to_comfyui(tf_sd, la_sd, dtype=dtype)
    del tf_sd, la_sd

    if ref_schema_json is not None and ref_schema_json.exists():
        ref = json.loads(ref_schema_json.read_text(encoding="utf-8"))
        dtype_name = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}[dtype]
        got = {k: [dtype_name, list(v.shape)] for k, v in comfy_sd.items()}
        missing = sorted(set(ref) - set(got))
        extra = sorted(set(got) - set(ref))
        mismatch = sorted(k for k in set(ref) & set(got) if list(ref[k]) != got[k])
        if missing or extra or mismatch:
            raise AssertionError(
                f"Reference schema mismatch! missing={len(missing)} ({missing[:5]}), "
                f"extra={len(extra)} ({extra[:5]}), mismatch={len(mismatch)} ({mismatch[:5]})"
            )
        print(f"Verified all {len(ref)} keys, shapes, and dtypes against {ref_schema_json}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(comfy_sd, str(out_path), metadata={"format": "pt"})
    nbytes = out_path.stat().st_size
    print(f"Saved ComfyUI/Forge-Neo single-file checkpoint: {out_path} ({len(comfy_sd)} tensors, {nbytes:,} bytes)")
    return len(comfy_sd), nbytes


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Anima-2.9B Diffusers dir to ComfyUI single-file safetensors.")
    parser.add_argument("--diffusers-dir", required=True, help="Path to diffusers_merged directory")
    parser.add_argument("--out", required=True, help="Output .safetensors path")
    parser.add_argument("--ref-schema", default=None, help="Optional JSON mapping key -> [dtype, shape]")
    args = parser.parse_args()

    convert_diffusers_to_comfyui(
        diffusers_dir=Path(args.diffusers_dir),
        out_path=Path(args.out),
        ref_schema_json=Path(args.ref_schema) if args.ref_schema else None,
    )


if __name__ == "__main__":
    main()
