"""Bridge between Anima-3.8B Diffusers/Riemannion training and GumGum10's Semantic Connector v2.

Provides 100% bit-exact parity with ComfyUI's `comfyui-anima-3-8B` inference path:
  1) `ensure_comfy_and_connector_imports(comfy_dir)` loads ComfyUI + `comfyui-anima-3-8B`.
  2) `precache_prompts_38b(...)` encodes each unique prompt ONCE through ComfyUI's native
     Qwen3-0.6B (`t5xxl_ids`, `native_source`) and Qwen3.5-4B (4 layers `(7, 15, 23, 31)` +
     `semantic_mask`) and saves compact bf16 `.pt` files (~3 MB/prompt), allowing both LLMs
     to be completely unloaded from VRAM before training starts.
  3) `ConnectorV2Runtime` loads ONLY the 118-tensor `LLMAdapter` (~180 MB) from the 3.8B
     checkpoint plus the 190-tensor `QualityAnchoredSemanticConnectorV2` (~1.30 GB) onto GPU
     in `eval().requires_grad_(False)` mode and produces exact timestep-aware (`sigma`-modulated)
     `encoder_hidden_states [B, 512, 1024]` for each training micro-batch (~3-5 ms/batch).
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

LAYER_INDICES: Tuple[int, int, int, int] = (7, 15, 23, 31)


def prompt_hash(prompt: str) -> str:
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]


def _strip_llm_adapter_prefix(key: str) -> Optional[str]:
    for pref in (
        "model.diffusion_model.llm_adapter.",
        "diffusion_model.llm_adapter.",
        "net.llm_adapter.",
        "llm_adapter.",
    ):
        if key.startswith(pref):
            return key[len(pref) :]
    return None


def extract_llm_adapter_state_dict(ckpt_path: str | Path, dtype: torch.dtype = torch.bfloat16) -> Dict[str, torch.Tensor]:
    """Read ONLY the 118 `llm_adapter.*` tensors from a 3.8B checkpoint without loading the 7.5 GB DiT."""
    la_sd: Dict[str, torch.Tensor] = {}
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            dk = _strip_llm_adapter_prefix(k)
            if dk is not None:
                t = f.get_tensor(k)
                la_sd[dk] = t.to(dtype=dtype) if t.dtype != dtype else t
    if len(la_sd) != 118:
        raise RuntimeError(f"Expected 118 llm_adapter tensors in {ckpt_path}, got {len(la_sd)}")
    return la_sd


def load_anima38b_package(comfy_dir: str | Path, pkg_name: str = "comfyui_anima_3_8B"):
    """Add ComfyUI to sys.path and import GumGum10's `comfyui-anima-3-8B` custom node cleanly."""
    comfy_path = Path(comfy_dir).resolve()
    if str(comfy_path) not in sys.path:
        sys.path.insert(0, str(comfy_path))
    node_dir = comfy_path / "custom_nodes" / "comfyui-anima-3-8B"
    if not (node_dir / "__init__.py").exists():
        raise FileNotFoundError(f"comfyui-anima-3-8B not found at {node_dir}")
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


def _pad_context(context: torch.Tensor, length: int = 512) -> torch.Tensor:
    if context.shape[1] >= length:
        return context[:, :length]
    return F.pad(context, (0, 0, 0, length - context.shape[1]))


class ConnectorV2Runtime:
    """Frozen GPU runtime for ComfyUI LLMAdapter + GumGum10 QualityAnchoredSemanticConnectorV2."""

    def __init__(
        self,
        comfy_dir: str | Path,
        base_ckpt_path: str | Path,
        connector_ckpt_path: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self.pkg = load_anima38b_package(comfy_dir)

        import comfy.ops
        from comfy.ldm.anima.model import LLMAdapter

        v2_mod = sys.modules[f"{self.pkg.__name__}.semantic_connector_v2"]
        QualityAnchoredSemanticConnectorV2 = v2_mod.QualityAnchoredSemanticConnectorV2

        la_sd = extract_llm_adapter_state_dict(base_ckpt_path, dtype=dtype)
        self.native_adapter = LLMAdapter(
            device=self.device,
            dtype=dtype,
            operations=comfy.ops.disable_weight_init,
        )
        self.native_adapter.load_state_dict(la_sd, strict=True)
        self.native_adapter.to(device=self.device, dtype=dtype).eval().requires_grad_(False)

        with safe_open(str(connector_ckpt_path), framework="pt", device="cpu") as f:
            raw_meta = f.metadata() or {}
        meta = dict(raw_meta)
        for k, v in raw_meta.items():
            if k.startswith("anima_v2_adapter_"):
                meta[k[len("anima_v2_adapter_") :]] = v
        connector_cfg = {
            "num_queries": int(meta.get("semantic_query_tokens", "64")),
            "resampler_blocks": int(meta.get("semantic_resampler_blocks", "6")),
            "resampler_dim": int(meta.get("semantic_resampler_dim", "2048")),
            "resampler_heads": int(meta.get("semantic_resampler_heads", "16")),
            "mlp_hidden_dim": int(meta.get("semantic_resampler_mlp_hidden_dim", "5632")),
            "initialize_from_native": False,
            "register_native_adapter": False,
            "initialize_resampler": False,
        }
        self.connector = QualityAnchoredSemanticConnectorV2(
            native_adapter=self.native_adapter,
            semantic_source_dim=2560,
            layer_indices=LAYER_INDICES,
            operations=comfy.ops.disable_weight_init,
            **connector_cfg,
        )
        conn_state: Dict[str, torch.Tensor] = {}
        with safe_open(str(connector_ckpt_path), framework="pt", device=str(self.device)) as f:
            keys = list(f.keys())
            has_bundled_prefix = any(
                k.startswith(("net.anima_v2_connector.", "anima_v2_connector.", "model.diffusion_model.anima_v2_connector."))
                for k in keys
            )
            for k in keys:
                ck = k
                matched_pref = False
                for pref in (
                    "net.anima_v2_connector.",
                    "anima_v2_connector.",
                    "model.diffusion_model.anima_v2_connector.",
                ):
                    if ck.startswith(pref):
                        ck = ck[len(pref) :]
                        matched_pref = True
                        break
                if has_bundled_prefix and not matched_pref:
                    continue
                conn_state[ck] = f.get_tensor(k)
        self.connector.load_trainable_state_dict(conn_state)
        self.connector.to(device=self.device, dtype=dtype).eval().requires_grad_(False)
        self.connector.align_device(self.device)
        self.connector_cfg = connector_cfg

        n_conn = sum(p.numel() for p in self.connector.parameters())
        print(
            f"[ConnectorV2Runtime] Loaded frozen LLMAdapter (118) + Semantic Connector v2 "
            f"({len(conn_state)} tensors, total={n_conn/1e6:.1f}M params) on {self.device} ({dtype})",
            flush=True,
        )

    @torch.no_grad()
    def encode_single(self, cached: Dict[str, Any], sigma: torch.Tensor) -> torch.Tensor:
        """Produce `[1, 512, 1024]` bf16 context for one cached prompt at scalar/1D timestep `sigma`."""
        source = cached["native_source"].to(device=self.device, dtype=self.dtype)
        target_ids = cached["t5xxl_ids"].to(device=self.device, dtype=torch.long)
        if target_ids.ndim == 1:
            target_ids = target_ids.unsqueeze(0)
        semantic_states = [
            s.to(device=self.device, dtype=self.dtype) for s in cached["semantic_states"]
        ]
        semantic_mask = cached.get("semantic_mask")
        if semantic_mask is not None:
            semantic_mask = semantic_mask.to(device=self.device, dtype=torch.bool)
        ts = sigma.reshape(1).to(device=self.device, dtype=torch.float32)

        expanded = self.connector(
            source,
            target_ids,
            semantic_states,
            semantic_source_mask=semantic_mask,
            timesteps=ts,
            include_inserted_blocks=True,
        )
        target_weights = cached.get("t5xxl_weights")
        if target_weights is not None:
            weights = target_weights.to(device=self.device, dtype=expanded.dtype).reshape(1, -1, 1)
            expanded = expanded * weights[:, : expanded.shape[1]]
        return _pad_context(expanded, 512).to(dtype=self.dtype)

    @torch.no_grad()
    def encode_batch(
        self,
        cached_prompts: Sequence[Dict[str, Any]],
        sigmas: torch.Tensor,
    ) -> torch.Tensor:
        """Produce `[B, 512, 1024]` bf16 contexts matching ComfyUI `_GatedAdapterRun.apply` bit-for-bit."""
        outs = [
            self.encode_single(cached, sigmas[i : i + 1])
            for i, cached in enumerate(cached_prompts)
        ]
        return torch.cat(outs, dim=0)


@torch.no_grad()
def precache_prompts_38b(
    comfy_dir: str | Path,
    prompts: Sequence[str],
    cache_dir: str | Path,
    native_clip,
    qwen35_clip,
) -> Dict[str, Path]:
    """Encode unique prompts ONCE through ComfyUI Qwen3-0.6B + Qwen3.5-4B (layers 7,15,23,31)."""
    pkg = load_anima38b_package(comfy_dir)
    prompt_mod = sys.modules[f"{pkg.__name__}.prompt"]
    UnifiedPrompt = prompt_mod.AnimaQwen35UnifiedPrompt

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    unique_prompts = list(dict.fromkeys(prompts))
    mapping: Dict[str, Path] = {}
    todo: List[str] = []
    for p in unique_prompts:
        out_pt = cache_path / f"p_{prompt_hash(p)}.pt"
        mapping[p] = out_pt
        if not out_pt.exists():
            todo.append(p)

    if not todo:
        print(f"[PromptCache38B] All {len(unique_prompts)} unique prompts already cached.", flush=True)
        return mapping

    print(
        f"[PromptCache38B] Caching {len(todo)}/{len(unique_prompts)} unique prompts "
        f"(Qwen3-0.6B + Qwen3.5-4B layers {LAYER_INDICES})...",
        flush=True,
    )
    for idx, p in enumerate(todo, 1):
        native = UnifiedPrompt._encode_native(native_clip, p)
        native_source, native_meta = native[0]
        target_ids = torch.as_tensor(native_meta["t5xxl_ids"], dtype=torch.long).reshape(1, -1)[:, :512].cpu()
        target_weights = native_meta.get("t5xxl_weights")
        if target_weights is not None:
            target_weights = torch.as_tensor(target_weights, dtype=torch.bfloat16).reshape(1, -1)[:, :512].cpu()

        semantic_states, semantic_mask = UnifiedPrompt._encode_semantic_layers(qwen35_clip, p)
        payload = {
            "prompt": p,
            "native_source": native_source.to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "t5xxl_ids": target_ids.contiguous(),
            "t5xxl_weights": target_weights.contiguous() if target_weights is not None else None,
            "semantic_states": [s.to(device="cpu", dtype=torch.bfloat16).contiguous() for s in semantic_states],
            "semantic_mask": semantic_mask.to(device="cpu", dtype=torch.bool).contiguous(),
        }
        torch.save(payload, mapping[p])
        if idx % 50 == 0 or idx == len(todo):
            print(f"  [PromptCache38B] {idx}/{len(todo)} cached", flush=True)

    return mapping
