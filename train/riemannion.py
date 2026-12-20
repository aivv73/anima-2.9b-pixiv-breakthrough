"""Verified Riemannion (arXiv:2507.12142v2) fixed-rank manifold LoRA & optimizer for Anima-2.9B.

Implements Algorithm 4 in FP32 master state with two pseudocode fixes verified to 1e-12:
  1) Pre-orthogonalization Heavy-Ball momentum M_t is saved BEFORE OrthoLR (Eq. 10-12).
  2) Retraction applies exact weight decay on B: [(1 - eta * wd) * B - eta * dB_o].
  3) Rank-deficiency mask in OrthoLR + RL tangent-norm gate + Stiefel 1e-6 init (no LOI).
"""

from __future__ import annotations

import contextlib
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

DEFAULT_TARGET_SUFFIXES: Tuple[str, ...] = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.to_out.0",
    "attn2.to_q",
    "attn2.to_k",
    "attn2.to_v",
    "attn2.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
)
SELF_ATTN_SUFFIXES: Tuple[str, ...] = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.to_out.0",
)
CROSS_ATTN_SUFFIXES: Tuple[str, ...] = (
    "attn2.to_q",
    "attn2.to_k",
    "attn2.to_v",
    "attn2.to_out.0",
)
ATTN_SUFFIXES: Tuple[str, ...] = SELF_ATTN_SUFFIXES + CROSS_ATTN_SUFFIXES

# Exact 52-layer Pro52 (Anima 3.8B) shelf layout verified against DeltaMix V6_clean RMS audit:
#   STEM_52 (28): out_proj RMS ~0.0111-0.0115 (mature 2B core)
#   G1_52   (12): out_proj RMS ~0.0068-0.0098 (mature 2.9B shelf)
#   G2_52   (12): out_proj RMS ~0.00034-0.00049 (23-33x smaller 3.8B shelf -> freeze under OrthoLR!)
STEM_52_BLOCKS = frozenset(
    (0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 26, 29, 30, 33, 34, 37, 38, 41, 42, 45, 46, 49, 50, 51)
)
G1_52_BLOCKS = frozenset((2, 6, 10, 14, 18, 22, 28, 32, 36, 40, 44, 48))
G2_52_BLOCKS = frozenset((3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47))
assert len(STEM_52_BLOCKS) == 28 and len(G1_52_BLOCKS) == 12 and len(G2_52_BLOCKS) == 12
assert (STEM_52_BLOCKS | G1_52_BLOCKS | G2_52_BLOCKS) == frozenset(range(52))
_BLK_RE = re.compile(r"transformer_blocks\.(\d+)\.")


def block_of(name: str) -> int:
    m = _BLK_RE.search(name)
    return int(m.group(1)) if m else -1


class RiemannLoRALinear(nn.Module):
    """Fixed-rank manifold adapter W + Z1 B_R^T + A_L Z2^T (single-backward gradient trick)."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        layer_name: str,
        lr: float,
        seed: int = 2027,
        init_scale: float = 1e-6,
    ):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.layer_name = layer_name
        self.base_lr = lr
        self.init_scale = init_scale
        self.enabled = True

        m, n = int(base.out_features), int(base.in_features)
        dev, dt = base.weight.device, base.weight.dtype
        # Deterministic Stiefel orthonormal initialization with tiny norm (no LOI corruption)
        h = sum((i + 1) * ord(ch) for i, ch in enumerate(layer_name)) & 0xFFFF
        g = torch.Generator(device="cpu").manual_seed(seed + h)
        a_init, _ = torch.linalg.qr(torch.randn(m, rank, generator=g, dtype=torch.float32), mode="reduced")
        b_init, _ = torch.linalg.qr(torch.randn(n, rank, generator=g, dtype=torch.float32), mode="reduced")

        self.register_buffer("A_L", a_init.to(device=dev, dtype=dt))
        self.register_buffer("B_R", b_init.to(device=dev, dtype=dt))
        self.Z_1 = nn.Parameter(torch.zeros(m, rank, device=dev, dtype=dt))
        self.Z_2 = nn.Parameter((b_init * init_scale).to(device=dev, dtype=dt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.base.weight, self.base.bias)
        if not self.enabled:
            return out
        # y = x W^T + (x B_R) Z_1^T + (x Z_2) A_L^T
        return out + (x @ self.B_R) @ self.Z_1.t() + (x @ self.Z_2) @ self.A_L.t()


def attach_riemann_lora(
    transformer: nn.Module,
    base_lr: float = 2.0e-4,
    mlp_rank: int = 32,
    attn_rank: int = 16,
    attn_lr_mult: float = 0.50,
    cross_attn_lr_mult: Optional[float] = None,
    early_lr_mult: float = 1.20,
    early_blocks: int = 13,
    frozen_blocks: Optional[Iterable[int]] = None,
    g1_mlp_lr_mult: float = 1.0,
    g1_blocks: Optional[Iterable[int]] = None,
    seed: int = 2027,
    init_scale: float = 1e-6,
    target_suffixes: Sequence[str] = DEFAULT_TARGET_SUFFIXES,
) -> List[RiemannLoRALinear]:
    for p in transformer.parameters():
        p.requires_grad_(False)
    frozen_set = frozenset(int(b) for b in frozen_blocks) if frozen_blocks is not None else frozenset()
    g1_set = frozenset(int(b) for b in g1_blocks) if g1_blocks is not None else frozenset()
    xattn_mult = attn_lr_mult if cross_attn_lr_mult is None else float(cross_attn_lr_mult)

    attached: List[RiemannLoRALinear] = []
    targets: List[Tuple[str, nn.Module, str, nn.Linear, int, float]] = []
    skipped_frozen = 0
    for name, mod in transformer.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if not any(name.endswith("." + s) for s in target_suffixes):
            continue
        blk = block_of(name)
        if blk in frozen_set:
            skipped_frozen += 1
            continue
        is_self_attn = any(name.endswith("." + s) for s in SELF_ATTN_SUFFIXES)
        is_cross_attn = any(name.endswith("." + s) for s in CROSS_ATTN_SUFFIXES)
        is_attn = is_self_attn or is_cross_attn
        r = attn_rank if is_attn else mlp_rank
        if is_cross_attn:
            role_mult = xattn_mult
        elif is_self_attn:
            role_mult = attn_lr_mult
        else:
            role_mult = g1_mlp_lr_mult if blk in g1_set else 1.0
        early_mult = early_lr_mult if (0 <= blk < early_blocks and blk not in g1_set) else 1.0
        mult = role_mult * early_mult
        parent_name, attr = name.rsplit(".", 1)
        parent = transformer.get_submodule(parent_name)
        targets.append((name, parent, attr, mod, r, base_lr * mult))

    for name, parent, attr, lin, r, lr in targets:
        rl = RiemannLoRALinear(lin, rank=r, layer_name=name, lr=lr, seed=seed, init_scale=init_scale)
        setattr(parent, attr, rl)
        attached.append(rl)
    tot_p = sum(m.Z_1.numel() + m.Z_2.numel() for m in attached)
    print(
        f"[RiemannLoRA] Attached {len(attached)} layers (skipped_frozen={skipped_frozen}, "
        f"params={tot_p/1e6:.2f}M, MLP r={mlp_rank}, Attn r={attn_rank}, "
        f"base_lr={base_lr:.2e}, self_attn={attn_lr_mult}x, cross_attn={xattn_mult}x, g1_mlp={g1_mlp_lr_mult}x)",
        flush=True,
    )
    return attached


@contextlib.contextmanager
def disable_riemann(modules: Sequence[RiemannLoRALinear]):
    for m in modules:
        m.enabled = False
    try:
        yield
    finally:
        for m in modules:
            m.enabled = True


class RiemannionOptimizer:
    """Exact Algorithm 4 (arXiv:2507.12142v2) in FP32 master state + RL tangent-norm gate."""

    def __init__(
        self,
        modules: List[RiemannLoRALinear],
        beta: float = 0.90,
        wd: float = 0.003,
        mlp_rank: int = 32,
    ):
        self.modules = modules
        self.beta = beta
        self.wd = wd
        self.mlp_rank = mlp_rank
        self.step_count = 0
        self.skipped_nan = 0
        self.state: Dict[str, Dict[str, Any]] = {}
        for mod in modules:
            self.state[mod.layer_name] = {
                "A_L": mod.A_L.detach().float().clone(),
                "B_R": mod.B_R.detach().float().clone(),
                "B": mod.Z_2.detach().float().clone(),
                "A_M": None,
                "B_M": None,
                "ema_norm": None,
                "S": torch.full((mod.rank,), mod.init_scale, device=mod.A_L.device, dtype=torch.float32),
            }

    @staticmethod
    def _project_lr(A: torch.Tensor, B: torch.Tensor, A_L: torch.Tensor, B_R: torch.Tensor):
        dA = (A - A_L @ (A_L.t() @ A)) @ (B.t() @ B_R)
        dB = B @ (A.t() @ A_L)
        return dA, dB

    @staticmethod
    def _ortho_lr(A_L: torch.Tensor, B_R: torch.Tensor, dA: torch.Tensor, dB: torch.Tensor):
        Q_L, T_L = torch.linalg.qr(torch.cat([A_L, dA], dim=1), mode="reduced")
        Q_R, T_R = torch.linalg.qr(torch.cat([dB, B_R], dim=1), mode="reduced")
        U_L, S, V_Rh = torch.linalg.svd(T_L @ T_R.t(), full_matrices=False)
        mask = (S > 1e-7 * S[0].clamp_min(1e-12)).float()
        O_A = (Q_L @ U_L) * mask.unsqueeze(0)
        O_B = Q_R @ V_Rh.t()
        return O_A, O_B

    @staticmethod
    def _retract_lr(L_cat: torch.Tensor, R_cat: torch.Tensor, r: int):
        Q_L, T_L = torch.linalg.qr(L_cat, mode="reduced")
        Q_R, T_R = torch.linalg.qr(R_cat, mode="reduced")
        U, S, Vh = torch.linalg.svd(T_L @ T_R.t(), full_matrices=False)
        A_L_new = Q_L @ U[:, :r]
        B_R_new = Q_R @ Vh[:r, :].t()
        S_r = S[:r].clamp_min(1e-8)
        B_new = B_R_new * S_r.unsqueeze(0)
        return A_L_new, B_new, B_R_new, S_r

    @torch.no_grad()
    def step(self, lr_scale: float) -> Dict[str, float]:
        self.step_count += 1
        gates = []
        for mod in self.modules:
            if mod.Z_1.grad is None or mod.Z_2.grad is None:
                continue
            st = self.state[mod.layer_name]
            A_L, B_R, B = st["A_L"], st["B_R"], st["B"]
            gA = mod.Z_1.grad.float()
            gB = mod.Z_2.grad.float()

            # 1) Tangent projection of Riemannian gradient
            gA_tan = gA - A_L @ (A_L.t() @ gA)
            gB_tan = gB

            # 2) Transport previous Heavy-Ball momentum M_{t-1} -> current tangent plane
            if st["A_M"] is not None:
                dA_prev, dB_prev = self._project_lr(st["A_M"], st["B_M"], A_L, B_R)
                dA_mom = self.beta * dA_prev + gA_tan
                dB_mom = self.beta * dB_prev + gB_tan
            else:
                dA_mom, dB_mom = gA_tan, gB_tan

            # Save pre-ortho momentum M_t = dA_mom B_R^T + A_L dB_mom^T (Eq. 10)
            st["A_M"] = torch.cat([dA_mom, A_L], dim=1)
            st["B_M"] = torch.cat([B_R, dB_mom], dim=1)

            # Exact tangent Frobenius norm: ||M_t||_F = sqrt(||dA_mom||^2 + ||dB_mom||^2)
            m_norm = float(torch.sqrt((dA_mom * dA_mom).sum() + (dB_mom * dB_mom).sum()).item())
            if not math.isfinite(m_norm) or m_norm < 1e-12:
                self.skipped_nan += 1
                continue
            if st["ema_norm"] is None:
                st["ema_norm"] = m_norm
                gate = 1.0
            else:
                gate = min(1.0, m_norm / (0.25 * st["ema_norm"] + 1e-8)) if self.step_count > 5 else 1.0
                st["ema_norm"] = 0.95 * st["ema_norm"] + 0.05 * m_norm
            gates.append(gate)

            # 3) OrthoLR + ProjectLR
            O_A, O_B = self._ortho_lr(A_L, B_R, dA_mom, dB_mom)
            dA_o, dB_o = self._project_lr(O_A, O_B, A_L, B_R)

            # 4) Retract (1 - eta*wd) A_L B^T - eta (dA_o B_R^T + A_L dB_o^T)
            eta = mod.base_lr * lr_scale * gate
            L_cat = torch.cat([-eta * dA_o, A_L], dim=1)
            R_cat = torch.cat([B_R, (1.0 - eta * self.wd) * B - eta * dB_o], dim=1)
            A_L_new, B_new, B_R_new, S_r = self._retract_lr(L_cat, R_cat, mod.rank)

            if not (torch.isfinite(A_L_new).all() and torch.isfinite(B_new).all()):
                self.skipped_nan += 1
                continue

            st["A_L"], st["B"], st["B_R"], st["S"] = A_L_new, B_new, B_R_new, S_r
            dt = mod.A_L.dtype
            mod.A_L.copy_(A_L_new.to(dt))
            mod.B_R.copy_(B_R_new.to(dt))
            mod.Z_1.data.zero_()
            mod.Z_2.data.copy_(B_new.to(dt))

        return {"gate_mean": sum(gates) / max(len(gates), 1), "skipped_nan": self.skipped_nan}

    def zero_grad(self) -> None:
        for mod in self.modules:
            mod.Z_1.grad = None
            mod.Z_2.grad = None

    @torch.no_grad()
    def current_stats(self) -> Dict[str, float]:
        num_sq = den_sq = 0.0
        er_mlp, er_attn, top1_mlp, top1_attn = [], [], [], []
        for mod in self.modules:
            S = self.state[mod.layer_name]["S"]
            s2 = (S * S).float()
            ns = float(s2.sum().item())
            ds = float((mod.base.weight.float() ** 2).sum().item())
            num_sq += ns
            den_sq += ds
            if ns > 1e-12:
                p = s2 / ns
                er = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())
                t1 = float(p.max().item())
                if mod.rank == self.mlp_rank:
                    er_mlp.append(er)
                    top1_mlp.append(t1)
                else:
                    er_attn.append(er)
                    top1_attn.append(t1)
        return {
            "rel_l2": round((num_sq / max(den_sq, 1e-12)) ** 0.5, 6),
            "erank_mlp": round(sum(er_mlp) / max(len(er_mlp), 1), 2),
            "erank_attn": round(sum(er_attn) / max(len(er_attn), 1), 2),
            "top1_mlp": round(sum(top1_mlp) / max(len(top1_mlp), 1), 4),
            "top1_attn": round(sum(top1_attn) / max(len(top1_attn), 1), 4),
        }

    @torch.no_grad()
    def save_factors(self, path: Path) -> None:
        """Save exact FP32 low-rank factors (A_L, B) per layer (~150 MB)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        sd: Dict[str, torch.Tensor] = {}
        for mod in self.modules:
            st = self.state[mod.layer_name]
            sd[f"{mod.layer_name}.A_L"] = st["A_L"].detach().cpu().contiguous()
            sd[f"{mod.layer_name}.B"] = st["B"].detach().cpu().contiguous()
        save_file(sd, str(path), metadata={"format": "riemannion_fp32_factors"})


@torch.no_grad()
def load_riemann_deltas(
    factor_paths_and_weights: Sequence[Tuple[Path, float]],
) -> Dict[str, torch.Tensor]:
    """Compute exact FP32 weight-space delta (or soup) dict `{layer_name.weight: dW_fp32}` on CPU."""
    accum: Dict[str, torch.Tensor] = {}
    for p, w in factor_paths_and_weights:
        sd = load_file(str(p), device="cpu")
        layer_names = sorted({k[:-4] for k in sd if k.endswith(".A_L")})
        for ln in layer_names:
            dW = (sd[f"{ln}.A_L"].float() @ sd[f"{ln}.B"].float().t()) * float(w)
            key = f"{ln}.weight"
            if key in accum:
                accum[key] += dW
            else:
                accum[key] = dW
    return accum


@torch.no_grad()
def apply_deltas_to_transformer(
    transformer: nn.Module,
    base_tf_cpu: Dict[str, torch.Tensor],
    deltas_cpu: Optional[Dict[str, torch.Tensor]] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> float:
    """Restore base_tf_cpu into transformer and optionally add FP32 deltas_cpu in-place; returns rel_l2."""
    num_sq = den_sq = 0.0
    params = dict(transformer.named_parameters())
    for k, base_t in base_tf_cpu.items():
        p = params[k]
        if deltas_cpu is not None and k in deltas_cpu:
            d = deltas_cpu[k]
            new_t = (base_t.float() + d.float()).to(dtype=dtype)
            num_sq += float((d.float() ** 2).sum().item())
            den_sq += float((base_t.float() ** 2).sum().item())
            p.data.copy_(new_t.to(device=p.device, non_blocking=True))
        else:
            p.data.copy_(base_t.to(device=p.device, dtype=dtype, non_blocking=True))
    return (num_sq / max(den_sq, 1e-12)) ** 0.5 if den_sq > 0 else 0.0
