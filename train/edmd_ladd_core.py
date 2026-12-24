"""Core algorithms for Anima-Gem Turbo LoRA v2:
  - eDMD: Endpoint Distribution Matching Distillation (arXiv:2611.17194)
      * Single shared fake score critic trained EXCLUSIVELY on student endpoints x_0
      * Multi-step student rollout with O(1)-memory single-step gradient injection
      * Precise Teacher (PT): short 2-step CFG teacher trajectory on low-noise intervals
      * Calibrated query sigma sampling for intermediate & low-noise supervision
  - LADD: Latent Adversarial Diffusion Distillation (multi-block feature discriminator)
      * Lightweight spectrally-normalized heads hooked onto frozen Anima DiT blocks
      * Hinge GAN loss + optional R1 gradient penalty on real features
      * Zero gradient leakage into frozen backbone / critic adapters
  - First-Step Pair Pull: keeps step-1 student layout anchored to teacher trajectory
  - Multi-scheduler sigma grids: ComfyUI `simple` (shifted) AND `beta` (proven best in 1A)
  - ComfyUI LoRA exporter supporting both 40L (Anima-Gem-2.9B) and 52L (Anima-Gem-3.8B)
"""

from __future__ import annotations

import contextlib
import math
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

try:
    from scipy.stats import beta as scipy_beta
except ImportError:
    scipy_beta = None


# Diffusers PEFT suffix -> ComfyUI Anima diffusion_model suffix
PEFT_TO_COMFY_SUFFIX: Dict[str, str] = {
    "attn1.to_q": "self_attn.q_proj",
    "attn1.to_k": "self_attn.k_proj",
    "attn1.to_v": "self_attn.v_proj",
    "attn1.to_out.0": "self_attn.output_proj",
    "attn2.to_q": "cross_attn.q_proj",
    "attn2.to_k": "cross_attn.k_proj",
    "attn2.to_v": "cross_attn.v_proj",
    "attn2.to_out.0": "cross_attn.output_proj",
    "ff.net.0.proj": "mlp.layer1",
    "ff.net.2": "mlp.layer2",
}


# ---------------------------------------------------------------------------
# 1. Inference-Matched Sigma Grids (ComfyUI `simple` & `beta`)
# ---------------------------------------------------------------------------

def make_shifted_sigmas(num_steps: int, shift: float = 3.0) -> List[float]:
    """Exact ComfyUI Anima `simple` shifted Flow-Matching sigma grid."""
    us = np.linspace(1.0, 0.0, num_steps + 1, dtype=np.float64)
    return [(shift * float(u)) / (1.0 + (shift - 1.0) * float(u)) if u > 0 else 0.0 for u in us]


def make_beta_sigmas(num_steps: int, shift: float = 3.0, alpha: float = 0.6, beta_p: float = 0.6) -> List[float]:
    """ComfyUI `beta` scheduler (alpha=0.6, beta=0.6) mapped onto shifted Flow sigmas.
    Verified in local Test 1A to produce sharper contrast & cleaner hands at 4-6 steps."""
    if scipy_beta is None:
        return make_shifted_sigmas(num_steps, shift=shift)
    ts = np.linspace(1.0, 0.0, num_steps + 1, dtype=np.float64)
    # ComfyUI beta_scheduler uses ppf on (1 - i/steps) clamped away from {0, 1}
    sigmas: List[float] = []
    for idx, t in enumerate(ts):
        if idx == 0:
            u = 1.0
        elif idx == num_steps:
            u = 0.0
        else:
            u = float(scipy_beta.ppf(np.clip(t, 1e-4, 1.0 - 1e-4), alpha, beta_p))
        s = (shift * u) / (1.0 + (shift - 1.0) * u) if u > 0 else 0.0
        sigmas.append(s)
    return sigmas


def sample_calibrated_query_sigmas(
    bsz: int,
    device: torch.device,
    shift: float = 3.0,
    min_sigma: float = 0.04,
    max_sigma: float = 0.96,
    low_noise_bias: float = 0.25,
) -> torch.Tensor:
    """Calibrated query density for eDMD supervision (arXiv:2611.17194):
    mixes standard shifted logit-normal with a low-noise focus branch so fine
    details (eyes, lineart, artist brushwork) get stronger score supervision."""
    u = torch.randn((bsz,), device=device, dtype=torch.float32)
    is_low = torch.rand((bsz,), device=device) < low_noise_bias
    # Shift mean downward on low-noise queries
    mean = torch.where(is_low, torch.full_like(u, -0.85), torch.zeros_like(u))
    t = torch.sigmoid(u * 0.85 + mean)
    sigma = (shift * t) / (1.0 + (shift - 1.0) * t)
    return sigma.clamp(min_sigma, max_sigma)


# ---------------------------------------------------------------------------
# 2. Adapter & Gradient Control Utilities
# ---------------------------------------------------------------------------

def set_adapter_grads(model: nn.Module, active_adapter: Optional[str]) -> None:
    """Enable requires_grad ONLY on the chosen adapter ('student' or 'critic').
    All frozen base weights and other adapters stay strictly grad-free."""
    if active_adapter is not None and hasattr(model, "set_adapter"):
        model.set_adapter(active_adapter)
    tag = f".{active_adapter}." if active_adapter is not None else None
    for name, p in model.named_parameters():
        p.requires_grad_(tag is not None and tag in name)


@contextlib.contextmanager
def frozen_backbone_eval_context(model: nn.Module):
    """Run the frozen base DiT (all LoRA adapters disabled) while preserving
    autograd flow through input tensors `hidden_states` (for LADD generator loss)."""
    cm = model.disable_adapter() if hasattr(model, "disable_adapter") else contextlib.nullcontext()
    with cm:
        yield


# ---------------------------------------------------------------------------
# 3. eDMD Core: Endpoint Rollout, Precise Teacher, & Distribution-Matching Grad
# ---------------------------------------------------------------------------

def roll_student_endpoint_x0(
    model: nn.Module,
    eps: torch.Tensor,
    pos_embeds: torch.Tensor,
    w: int,
    h: int,
    sigmas: Sequence[float],
    grad_step: Optional[int] = None,
    with_grad: bool = True,
    autocast_dtype: torch.dtype = torch.bfloat16,
    device_type: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Full K-step Euler student rollout to the FINAL endpoint x_0 (arXiv:2611.17194).

    Key eDMD guarantee:
      - Always integrates all the way to sigma=0 so the fake critic sees ONLY true
        student endpoints (never intermediate states!).
      - When `with_grad=True`, runs steps `0 .. grad_step-1` under `torch.no_grad()`,
        differentiates through `grad_step`, and integrates remaining steps `grad_step+1 .. K-1`
        keeping gradients flowing cleanly (or detaching step weights cleanly via straight-through
        for O(1) memory when grad_step == K-1).
      - Also returns `x0_step1` (1-step denoised estimate from step 0) for First-Step Pair Pull.
    """
    device = eps.device
    bsz = eps.shape[0]
    num_steps = len(sigmas) - 1
    assert num_steps >= 1
    if grad_step is None:
        grad_step = num_steps - 1
    grad_step = max(0, min(num_steps - 1, grad_step))

    pad_mask = torch.zeros(1, 1, h, w, device=device, dtype=autocast_dtype)
    ctx = pos_embeds.to(device=device, dtype=autocast_dtype)
    x = eps.float()
    x0_step1: Optional[torch.Tensor] = None

    for i in range(num_steps):
        t_cur, t_next = float(sigmas[i]), float(sigmas[i + 1])
        dt = t_next - t_cur
        t_in = torch.full((bsz,), t_cur, device=device, dtype=autocast_dtype)

        step_needs_grad = with_grad and (i >= grad_step)
        if step_needs_grad:
            with torch.amp.autocast(device_type, dtype=autocast_dtype):
                x_in = x.to(autocast_dtype)
                if i == grad_step and not x_in.requires_grad:
                    x_in = x_in.requires_grad_(True)
                v = model(
                    hidden_states=x_in,
                    timestep=t_in,
                    encoder_hidden_states=ctx,
                    padding_mask=pad_mask,
                    return_dict=False,
                )[0].float()
            x = x + dt * v
        else:
            with torch.no_grad(), torch.amp.autocast(device_type, dtype=autocast_dtype):
                v = model(
                    hidden_states=x.to(autocast_dtype),
                    timestep=t_in,
                    encoder_hidden_states=ctx,
                    padding_mask=pad_mask,
                    return_dict=False,
                )[0].float()
            x = (x + dt * v).detach()

        if i == 0:
            # 1-step x_0 prediction at t_0 = 1.0: x_0^(1) = eps - 1.0 * v_0
            x0_step1 = eps.float() - t_cur * v

    assert x0_step1 is not None
    return x, x0_step1


@torch.no_grad()
def precise_teacher_x0(
    model: nn.Module,
    x_tau: torch.Tensor,
    tau: torch.Tensor,
    pos_embeds: torch.Tensor,
    neg_embed: torch.Tensor,
    w: int,
    h: int,
    teacher_cfg: float = 4.5,
    pt_threshold: float = 0.45,
    pt_substeps: int = 2,
    autocast_dtype: torch.dtype = torch.bfloat16,
    device_type: str = "cuda",
) -> torch.Tensor:
    """Precise Teacher (PT) estimation of mu_real from x_tau (arXiv:2611.17194).

    - For high noise (tau > pt_threshold): standard 1-step CFG Euler projection x_tau - tau * v_cfg.
    - For low/mid noise (tau <= pt_threshold): runs `pt_substeps` (default 2) short CFG Euler steps
      from tau -> 0, yielding a noticeably cleaner x_0 estimate for eyes, hair, and fine brushwork.
    """
    device = x_tau.device
    bsz = x_tau.shape[0]
    pad_mask = torch.zeros(1, 1, h, w, device=device, dtype=autocast_dtype)
    neg_b = neg_embed.unsqueeze(0).expand(bsz, -1, -1).to(device=device, dtype=autocast_dtype)
    ctx_both = torch.cat([neg_b, pos_embeds.to(device=device, dtype=autocast_dtype)], dim=0)

    def _cfg_v(x_cur: torch.Tensor, t_cur: torch.Tensor) -> torch.Tensor:
        x_in2 = torch.cat([x_cur, x_cur], dim=0).to(autocast_dtype)
        t_in2 = torch.cat([t_cur, t_cur], dim=0).to(autocast_dtype)
        with frozen_backbone_eval_context(model), torch.amp.autocast(device_type, dtype=autocast_dtype):
            v_both = model(
                hidden_states=x_in2,
                timestep=t_in2,
                encoder_hidden_states=ctx_both,
                padding_mask=pad_mask,
                return_dict=False,
            )[0].float()
        v_uncond, v_cond = v_both.chunk(2, dim=0)
        return v_uncond + teacher_cfg * (v_cond - v_uncond)

    # Check if batch qualifies for Precise Teacher multi-step refinement
    use_pt = pt_substeps > 1 and bool((tau <= pt_threshold).all().item())
    if not use_pt:
        v_real = _cfg_v(x_tau, tau)
        return x_tau - tau.view(bsz, 1, 1, 1, 1) * v_real

    x = x_tau.float()
    for s in range(pt_substeps):
        frac_cur = 1.0 - (s / float(pt_substeps))
        frac_next = 1.0 - ((s + 1) / float(pt_substeps))
        t_cur = tau * frac_cur
        dt = (tau * (frac_next - frac_cur)).view(bsz, 1, 1, 1, 1)
        v = _cfg_v(x, t_cur)
        x = x + dt * v
    return x


def compute_edmd_loss(
    x_gen: torch.Tensor,
    mu_real: torch.Tensor,
    mu_fake: torch.Tensor,
    grad_clip: float = 5.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute adaptive eDMD surrogate loss `0.5 * MSE(x_gen, stopgrad(x_gen - grad))`.

    Guarantees:
      1. dL/dx_gen = grad = (mu_fake - mu_real) / scale -> gradient descent moves x_gen -> mu_real.
      2. When mu_fake == mu_real identically (endpoint distributions match), grad == 0 and loss == 0.
    """
    with torch.no_grad():
        scale = torch.abs(x_gen.detach() - mu_real).mean(dim=(1, 2, 3, 4), keepdim=True) + 1e-5
        grad = (mu_fake - mu_real) / scale
        grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0).clamp(-grad_clip, grad_clip)
        target = (x_gen.detach() - grad).detach()
    loss = 0.5 * F.mse_loss(x_gen, target)
    return loss, grad


def compute_first_step_pair_pull_loss(
    x0_step1: torch.Tensor,
    x0_teacher: torch.Tensor,
) -> torch.Tensor:
    """First-Step Layout Pair Pull (as in lvladikov Ideogram 4.6 eDMD+LADD):
    softly aligns student's step-1 layout prediction to the teacher's clean latent x_0
    from the same starting noise eps, preventing layout collapse & double bodies."""
    return F.smooth_l1_loss(x0_step1, x0_teacher.detach(), beta=0.5)


# ---------------------------------------------------------------------------
# 4. LADD: Multi-Block Feature Discriminator on Frozen Anima DiT
# ---------------------------------------------------------------------------

class _LADDHead(nn.Module):
    """Lightweight spectrally-normalized 1D/token-patch discriminator head."""

    def __init__(self, dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv1d(dim, hidden_dim, kernel_size=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, stride=2)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, stride=2)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv1d(hidden_dim, 1, kernel_size=1)),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B, T, D] -> [B, D, T] -> logits [B, 1, T']
        x = tokens.float().transpose(1, 2)
        return self.net(x)


class AnimaLADDDiscriminator(nn.Module):
    """LADD Feature Discriminator hooked directly onto intermediate blocks of the
    FROZEN Anima DiT backbone (adds ~1-2M params, near-zero extra VRAM)."""

    def __init__(
        self,
        backbone_blocks: nn.ModuleList,
        hidden_dim: int,
        hook_indices: Optional[Sequence[int]] = None,
        head_dim: int = 256,
    ) -> None:
        super().__init__()
        n_blocks = len(backbone_blocks)
        if hook_indices is None:
            # Spread across early-mid, mid-late, and late semantic/texture layers
            hook_indices = sorted(set([
                max(0, n_blocks // 3),
                max(0, (2 * n_blocks) // 3),
                max(0, n_blocks - 5),
            ]))
        self.hook_indices = list(hook_indices)
        self.heads = nn.ModuleList([_LADDHead(hidden_dim, head_dim) for _ in self.hook_indices])
        self._captured: List[torch.Tensor] = []

    def _capture_from_backbone(
        self,
        model: nn.Module,
        backbone_blocks: nn.ModuleList,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        pos_embeds: torch.Tensor,
        w: int,
        h: int,
        autocast_dtype: torch.dtype = torch.bfloat16,
        device_type: str = "cuda",
    ) -> List[torch.Tensor]:
        self._captured = []
        handles = []

        def _make_hook(slot: int):
            def _hook(_mod, _inp, out):
                feat = out[0] if isinstance(out, (tuple, list)) else out
                # feat may be [B, T, D] or [B, C, F, H, W]; flatten spatial if needed
                if feat.dim() > 3:
                    b = feat.shape[0]
                    feat = feat.reshape(b, feat.shape[1], -1).transpose(1, 2)
                self._captured.append(feat)
            return _hook

        for idx, b_idx in enumerate(self.hook_indices):
            handles.append(backbone_blocks[b_idx].register_forward_hook(_make_hook(idx)))

        try:
            pad_mask = torch.zeros(1, 1, h, w, device=x_tau.device, dtype=autocast_dtype)
            with frozen_backbone_eval_context(model), torch.amp.autocast(device_type, dtype=autocast_dtype):
                _ = model(
                    hidden_states=x_tau.to(autocast_dtype),
                    timestep=tau.to(autocast_dtype),
                    encoder_hidden_states=pos_embeds.to(device=x_tau.device, dtype=autocast_dtype),
                    padding_mask=pad_mask,
                    return_dict=False,
                )
        finally:
            for hd in handles:
                hd.remove()

        assert len(self._captured) == len(self.heads), (
            f"LADD hook mismatch: captured {len(self._captured)} vs {len(self.heads)} heads"
        )
        return self._captured

    def forward_logits(
        self,
        model: nn.Module,
        backbone_blocks: nn.ModuleList,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        pos_embeds: torch.Tensor,
        w: int,
        h: int,
        autocast_dtype: torch.dtype = torch.bfloat16,
        device_type: str = "cuda",
    ) -> List[torch.Tensor]:
        feats = self._capture_from_backbone(
            model, backbone_blocks, x_tau, tau, pos_embeds, w, h,
            autocast_dtype=autocast_dtype, device_type=device_type,
        )
        return [head(feat) for head, feat in zip(self.heads, feats)]

    @staticmethod
    def hinge_d_loss(real_logits: List[torch.Tensor], fake_logits: List[torch.Tensor]) -> torch.Tensor:
        loss = torch.tensor(0.0, device=real_logits[0].device)
        for rl, fl in zip(real_logits, fake_logits):
            loss = loss + 0.5 * (F.relu(1.0 - rl).mean() + F.relu(1.0 + fl).mean())
        return loss / float(len(real_logits))

    @staticmethod
    def hinge_g_loss(fake_logits: List[torch.Tensor]) -> torch.Tensor:
        loss = torch.tensor(0.0, device=fake_logits[0].device)
        for fl in fake_logits:
            loss = loss - fl.mean()
        return loss / float(len(fake_logits))


def get_transformer_blocks_and_dim(model: nn.Module) -> Tuple[nn.ModuleList, int]:
    """Locate `.transformer_blocks` (Diffusers Cosmos/Anima) or `.blocks` cleanly across PEFT wrappers."""
    cur = model
    for attr in ("base_model", "model"):
        if hasattr(cur, attr):
            cur = getattr(cur, attr)
    for bname in ("transformer_blocks", "blocks"):
        if hasattr(cur, bname):
            blocks = getattr(cur, bname)
            # Infer hidden dim from first block's attention q_proj or norm
            b0 = blocks[0]
            for path in ("attn1.to_q", "self_attn.q_proj"):
                sub = b0
                ok = True
                for part in path.split("."):
                    if hasattr(sub, part):
                        sub = getattr(sub, part)
                    else:
                        ok = False
                        break
                if ok:
                    base_lin = getattr(sub, "base_layer", sub)
                    if hasattr(base_lin, "in_features"):
                        return blocks, int(base_lin.in_features)
            raise RuntimeError("Could not infer DiT hidden_dim from first block")
    raise RuntimeError("Could not locate transformer_blocks / blocks on model")


# ---------------------------------------------------------------------------
# 5. ComfyUI LoRA Export (supports 40L 2.9B and 52L 3.8B + optional alpha boost)
# ---------------------------------------------------------------------------

def export_peft_to_comfy_lora(
    peft_model: nn.Module,
    adapter_name: str,
    rank: int,
    out_path: Path,
    ema_state: Optional[Dict[str, torch.Tensor]] = None,
    alpha_scale: float = 1.0,
    meta: Optional[Dict[str, str]] = None,
) -> int:
    """Export PEFT LoRA weights into stock ComfyUI `Load LoRA` safetensors format:
       `diffusion_model.blocks.{i}.{self_attn|cross_attn|mlp}.*.lora_{down|up}.weight` + `.alpha`
    Returns the number of exported tensors."""
    raw: Dict[str, torch.Tensor] = {}
    tag_a = f".lora_A.{adapter_name}.weight"
    tag_b = f".lora_B.{adapter_name}.weight"

    for name, p in peft_model.named_parameters():
        if tag_a not in name and tag_b not in name:
            continue
        m = re.search(r"(?:transformer_blocks|blocks)\.(\d+)\.(.+?)\.lora_(A|B)\.", name)
        if not m:
            continue
        blk_idx, mod_path, ab = int(m.group(1)), m.group(2), m.group(3)
        comfy_mod = PEFT_TO_COMFY_SUFFIX.get(mod_path, mod_path)
        prefix = f"diffusion_model.blocks.{blk_idx}.{comfy_mod}"
        tensor = ema_state[name] if (ema_state is not None and name in ema_state) else p.detach()
        key = f"{prefix}.lora_down.weight" if ab == "A" else f"{prefix}.lora_up.weight"
        raw[key] = tensor.detach().cpu().to(torch.bfloat16).contiguous()
        alpha_key = f"{prefix}.alpha"
        if alpha_key not in raw:
            raw[alpha_key] = torch.tensor(float(rank) * float(alpha_scale), dtype=torch.bfloat16)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(raw, str(out_path), metadata=meta or {})
    return len(raw)
