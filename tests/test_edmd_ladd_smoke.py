"""Local GTX 1660 6GB GPU Smoke-Test for Anima-Gem Turbo LoRA v2 (eDMD + LADD).

Verifies all 8 mathematical, gradient, memory, and ComfyUI-export invariants on real CUDA
without needing an A100 or downloading the 6GB BF16 checkpoint:
  1. Schedule fidelity: `simple` and `beta` 4/6/8-step sigma grids are strictly decreasing [1 -> 0].
  2. Exact eDMD zero-gradient theorem: when mu_fake == mu_real, grad == 0 and loss == 0 identically.
  3. Exact eDMD gradient sign: 1 step of gradient descent strictly reduces ||x_gen - mu_real||.
  4. Full eDMD endpoint rollout + Precise Teacher (2-step) produces finite non-zero student grads.
  5. LADD multi-block hook discriminator produces finite non-zero student grads THROUGH the frozen
     backbone while maintaining STRICT ZERO gradient leakage into backbone, critic, and D heads.
  6. First-Step Pair Pull produces finite non-zero student grads anchored to teacher x_0.
  7. Endpoint critic & LADD discriminator both decrease loss over mini training steps on CUDA.
  8. ComfyUI LoRA export writes 100% valid `diffusion_model.blocks.*.lora_{down|up|alpha}` keys
     readable by safetensors and matching Anima-Gem-2.9B / 3.8B naming.
"""

from __future__ import annotations

import contextlib
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.edmd_ladd_core import (
    AnimaLADDDiscriminator,
    compute_edmd_loss,
    compute_first_step_pair_pull_loss,
    export_peft_to_comfy_lora,
    get_transformer_blocks_and_dim,
    make_beta_sigmas,
    make_shifted_sigmas,
    precise_teacher_x0,
    roll_student_endpoint_x0,
    sample_calibrated_query_sigmas,
    set_adapter_grads,
)


class DualAdapterLinear(nn.Module):
    """Lightweight PEFT-compatible multi-adapter linear layer (base + student + critic)
    matching PEFT parameter naming: `...lora_A.{adapter}.weight`, `...lora_B.{adapter}.weight`."""

    def __init__(self, in_f: int, out_f: int, r_student: int = 8, r_critic: int = 4) -> None:
        super().__init__()
        self.base_layer = nn.Linear(in_f, out_f, bias=False)
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.ModuleDict({
            "student": nn.Linear(in_f, r_student, bias=False),
            "critic": nn.Linear(in_f, r_critic, bias=False),
        })
        self.lora_B = nn.ModuleDict({
            "student": nn.Linear(r_student, out_f, bias=False),
            "critic": nn.Linear(r_critic, out_f, bias=False),
        })
        # Small non-zero init so initial gradients are realistic
        for ad in ("student", "critic"):
            nn.init.normal_(self.lora_A[ad].weight, std=0.05)
            nn.init.normal_(self.lora_B[ad].weight, std=0.02)
        self.active_adapter = "student"
        self.disabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if not self.disabled and self.active_adapter in self.lora_A:
            ad = self.active_adapter
            out = out + self.lora_B[ad](self.lora_A[ad](x))
        return out


class MiniAttn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.to_q = DualAdapterLinear(dim, dim)
        self.to_k = DualAdapterLinear(dim, dim)
        self.to_v = DualAdapterLinear(dim, dim)
        self.to_out = nn.ModuleList([DualAdapterLinear(dim, dim)])

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        q = self.to_q(x)
        k = self.to_k(ctx)
        v = self.to_v(ctx)
        # Compact scaled dot-product attention
        attn = F.scaled_dot_product_attention(q, k, v)
        return self.to_out[0](attn)


class MiniFF(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        p0 = nn.Module()
        p0.proj = DualAdapterLinear(dim, dim * 2)
        self.net = nn.ModuleList([p0, nn.GELU(), DualAdapterLinear(dim * 2, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net[2](self.net[1](self.net[0].proj(x)))


class MiniAnimaBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = MiniAttn(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = MiniAttn(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ff = MiniFF(dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        x = x + self.attn1(self.norm1(x) + t_emb, self.norm1(x))
        x = x + self.attn2(self.norm2(x), ctx)
        x = x + self.ff(self.norm3(x))
        return x


class MiniAnimaDiT(nn.Module):
    """Exact API replica of Diffusers Anima Cosmos DiT (5D latents [B, 16, 1, H, W],
    `transformer_blocks.{i}.{attn1,attn2,ff}`, PEFT `set_adapter` / `disable_adapter`)."""

    def __init__(self, n_blocks: int = 8, dim: int = 128, ctx_dim: int = 64) -> None:
        super().__init__()
        self.patch_in = nn.Conv2d(16, dim, kernel_size=2, stride=2)
        self.ctx_proj = nn.Linear(ctx_dim, dim)
        self.t_proj = nn.Linear(1, dim)
        self.transformer_blocks = nn.ModuleList([MiniAnimaBlock(dim) for _ in range(n_blocks)])
        self.patch_out = nn.ConvTranspose2d(dim, 16, kernel_size=2, stride=2)
        for mod in (self.patch_in, self.ctx_proj, self.t_proj, self.patch_out):
            for p in mod.parameters():
                p.requires_grad_(False)
        for blk in self.transformer_blocks:
            for nm in ("norm1", "norm2", "norm3"):
                for p in getattr(blk, nm).parameters():
                    p.requires_grad_(False)

    def set_adapter(self, name: str) -> None:
        for m in self.modules():
            if isinstance(m, DualAdapterLinear):
                m.active_adapter = name
                m.disabled = False

    @contextlib.contextmanager
    def disable_adapter(self):
        prev = []
        for m in self.modules():
            if isinstance(m, DualAdapterLinear):
                prev.append((m, m.disabled))
                m.disabled = True
        try:
            yield
        finally:
            for m, d in prev:
                m.disabled = d

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        padding_mask: torch.Tensor,
        return_dict: bool = False,
    ):
        # hidden_states: [B, 16, 1, H_lat, W_lat]
        b, c, f, hl, wl = hidden_states.shape
        x2d = self.patch_in(hidden_states[:, :, 0])  # [B, D, H/2, W/2]
        hp, wp = x2d.shape[2], x2d.shape[3]
        tokens = x2d.flatten(2).transpose(1, 2)  # [B, T, D]
        ctx = self.ctx_proj(encoder_hidden_states)
        t_emb = self.t_proj(timestep.view(b, 1).to(tokens.dtype)).unsqueeze(1)
        for blk in self.transformer_blocks:
            tokens = blk(tokens, ctx, t_emb)
        out2d = self.patch_out(tokens.transpose(1, 2).reshape(b, -1, hp, wp))
        return (out2d.unsqueeze(2),)


def run_all_tests() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ac_dtype = torch.float16 if device.type == "cuda" else torch.float32
    dev_type = device.type
    print(f"[3A Smoke Test] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | autocast={ac_dtype}")

    torch.manual_seed(20261224)

    # 1. Verify simple & beta sigma schedules
    for m in (4, 6, 8):
        s_sim = make_shifted_sigmas(m, shift=3.0)
        s_bet = make_beta_sigmas(m, shift=3.0)
        assert len(s_sim) == m + 1 and len(s_bet) == m + 1
        assert abs(s_sim[0] - 1.0) < 1e-6 and s_sim[-1] == 0.0
        assert abs(s_bet[0] - 1.0) < 1e-6 and s_bet[-1] == 0.0
        assert all(s_sim[i] > s_sim[i + 1] for i in range(m))
        assert all(s_bet[i] > s_bet[i + 1] for i in range(m))
    print("  [PASS 1/8] simple & beta 4/6/8-step sigma grids strictly monotonic [1.0 -> 0.0]")

    # 2. Verify eDMD theoretical zero-gradient invariant (mu_fake == mu_real => grad == 0)
    x_dummy = torch.randn(2, 16, 1, 16, 16, device=device, requires_grad=True)
    mu_same = torch.randn(2, 16, 1, 16, 16, device=device)
    loss_zero, grad_zero = compute_edmd_loss(x_dummy, mu_same, mu_same.clone())
    loss_zero.backward()
    assert float(grad_zero.abs().max()) == 0.0 and float(x_dummy.grad.abs().max()) == 0.0
    print("  [PASS 2/8] eDMD theorem: mu_fake == mu_real produces exact 0.000000 gradient")

    # 3. Verify eDMD gradient sign strictly moves x_gen toward mu_real
    x_p = torch.randn(2, 16, 1, 16, 16, device=device, requires_grad=True)
    mu_r = torch.zeros_like(x_p)
    mu_f = x_p.detach().clone()  # fake critic tracks current student x_p
    d_before = (x_p.detach() - mu_r).norm().item()
    loss_sign, _ = compute_edmd_loss(x_p, mu_r, mu_f)
    loss_sign.backward()
    x_after = x_p.detach() - 0.1 * x_p.grad
    d_after = (x_after - mu_r).norm().item()
    assert d_after < d_before, f"Wrong eDMD sign: {d_after} >= {d_before}"
    print(f"  [PASS 3/8] eDMD gradient sign verified: ||x_gen - mu_real|| {d_before:.3f} -> {d_after:.3f}")

    # Build MiniAnimaDiT (8 blocks, 128 dim, 256x256 -> 32x32 latent)
    model = MiniAnimaDiT(n_blocks=8, dim=128, ctx_dim=64).to(device)
    blocks, hdim = get_transformer_blocks_and_dim(model)
    assert len(blocks) == 8 and hdim == 128
    ladd = AnimaLADDDiscriminator(blocks, hidden_dim=hdim, head_dim=64).to(device)

    student_params = [p for n, p in model.named_parameters() if ".student." in n]
    critic_params = [p for n, p in model.named_parameters() if ".critic." in n]
    base_params = [p for n, p in model.named_parameters() if ".student." not in n and ".critic." not in n]
    ladd_params = list(ladd.parameters())

    B, W, H = 2, 256, 256
    eps = torch.randn(B, 16, 1, H // 8, W // 8, device=device)
    emb = torch.randn(B, 16, 64, device=device)
    neg = torch.randn(16, 64, device=device)
    x0_real_target = torch.randn_like(eps) * 0.5
    sched = make_beta_sigmas(4, shift=3.0)

    # 4. Pure eDMD + Precise Teacher (2-step) gradient flow check
    set_adapter_grads(model, "student")
    for p in student_params:
        p.grad = None
    x_gen, x0_step1 = roll_student_endpoint_x0(
        model, eps, emb, W, H, sched, grad_step=2, with_grad=True,
        autocast_dtype=ac_dtype, device_type=dev_type,
    )
    with torch.no_grad():
        tau_low = torch.full((B,), 0.30, device=device)  # forces 2-step Precise Teacher path!
        x_tau = (1.0 - tau_low.view(B, 1, 1, 1, 1)) * x_gen.detach() + tau_low.view(B, 1, 1, 1, 1) * torch.randn_like(x_gen)
        mu_real = precise_teacher_x0(
            model, x_tau, tau_low, emb, neg, W, H, teacher_cfg=4.5,
            pt_threshold=0.45, pt_substeps=2, autocast_dtype=ac_dtype, device_type=dev_type,
        )
        model.set_adapter("critic")
        pad_mask = torch.zeros(1, 1, H, W, device=device, dtype=ac_dtype)
        with torch.amp.autocast(dev_type, dtype=ac_dtype):
            v_fake = model(x_tau.to(ac_dtype), tau_low.to(ac_dtype), emb.to(ac_dtype), pad_mask, return_dict=False)[0].float()
        mu_fake = x_tau - tau_low.view(B, 1, 1, 1, 1) * v_fake
    set_adapter_grads(model, "student")
    loss_edmd, _ = compute_edmd_loss(x_gen, mu_real, mu_fake)
    loss_edmd.backward()
    gn_edmd = sum(p.grad.float().norm().item() for p in student_params if p.grad is not None)
    assert gn_edmd > 0.0 and torch.isfinite(torch.tensor(gn_edmd))
    assert all(p.grad is None for p in base_params) and all(p.grad is None for p in critic_params)
    print(f"  [PASS 4/8] eDMD + 2-step Precise Teacher grad_norm={gn_edmd:.4f} (finite, 0 leakage)")

    # 5. Pure LADD generator gradient flow THROUGH frozen backbone (strict zero leakage!)
    set_adapter_grads(model, "student")
    for p in student_params + ladd_params:
        p.grad = None
    for p in ladd_params:
        p.requires_grad_(False)
    x_gen2, x0_step1_2 = roll_student_endpoint_x0(
        model, eps, emb, W, H, sched, grad_step=0, with_grad=True,
        autocast_dtype=ac_dtype, device_type=dev_type,
    )
    tau_g = sample_calibrated_query_sigmas(B, device=device, min_sigma=0.05, max_sigma=0.60)
    x_gen2_t = (1.0 - tau_g.view(B, 1, 1, 1, 1)) * x_gen2 + tau_g.view(B, 1, 1, 1, 1) * torch.randn_like(x_gen2)
    fake_logits = ladd.forward_logits(model, blocks, x_gen2_t, tau_g, emb, W, H, autocast_dtype=ac_dtype, device_type=dev_type)
    loss_ladd_g = ladd.hinge_g_loss(fake_logits)
    loss_ladd_g.backward(retain_graph=True)
    gn_ladd = sum(p.grad.float().norm().item() for p in student_params if p.grad is not None)
    assert gn_ladd > 0.0 and torch.isfinite(torch.tensor(gn_ladd))
    assert all(p.grad is None for p in base_params), "LEAK: frozen backbone received grad during LADD G step!"
    assert all(p.grad is None for p in critic_params), "LEAK: critic received grad during LADD G step!"
    assert all(p.grad is None for p in ladd_params), "LEAK: LADD D heads received grad during LADD G step!"
    print(f"  [PASS 5/8] LADD G-loss flows cleanly through frozen DiT hooks: grad_norm={gn_ladd:.4f} (0 leakage)")

    # 6. First-Step Pair Pull gradient check
    for p in student_params:
        p.grad = None
    loss_pull = compute_first_step_pair_pull_loss(x0_step1_2, x0_real_target)
    loss_pull.backward()
    gn_pull = sum(p.grad.float().norm().item() for p in student_params if p.grad is not None)
    assert gn_pull > 0.0 and torch.isfinite(torch.tensor(gn_pull))
    print(f"  [PASS 6/8] First-Step Pair Pull grad_norm={gn_pull:.4f} (finite, non-zero)")

    # 7. Mini training loop: verify endpoint critic & LADD D both converge cleanly
    opt_c = torch.optim.AdamW(critic_params, lr=5e-3)
    opt_d = torch.optim.AdamW(ladd_params, lr=2e-3)
    x_end_fixed = x_gen2.detach()
    c_losses, d_losses = [], []
    for _ in range(8):
        # Endpoint critic step
        set_adapter_grads(model, "critic")
        opt_c.zero_grad(set_to_none=True)
        tau_c = torch.full((B,), 0.5, device=device)
        eta_c = torch.zeros_like(x_end_fixed)
        xt_c = 0.5 * x_end_fixed + 0.5 * eta_c
        pad_mask = torch.zeros(1, 1, H, W, device=device, dtype=ac_dtype)
        with torch.amp.autocast(dev_type, dtype=ac_dtype):
            vp = model(xt_c.to(ac_dtype).requires_grad_(True), tau_c.to(ac_dtype), emb.to(ac_dtype), pad_mask, return_dict=False)[0].float()
            lc = F.mse_loss(vp, eta_c - x_end_fixed)
        lc.backward()
        opt_c.step()
        c_losses.append(lc.item())

        # LADD D step
        set_adapter_grads(model, None)
        for p in ladd_params:
            p.requires_grad_(True)
        opt_d.zero_grad(set_to_none=True)
        tau_d = torch.full((B,), 0.2, device=device)
        rl = ladd.forward_logits(model, blocks, x0_real_target, tau_d, emb, W, H, autocast_dtype=ac_dtype, device_type=dev_type)
        fl = ladd.forward_logits(model, blocks, x_end_fixed, tau_d, emb, W, H, autocast_dtype=ac_dtype, device_type=dev_type)
        ld = ladd.hinge_d_loss(rl, fl)
        ld.backward()
        opt_d.step()
        d_losses.append(ld.item())

    assert c_losses[-1] < c_losses[0], f"Endpoint critic did not converge: {c_losses[0]:.4f} -> {c_losses[-1]:.4f}"
    assert d_losses[-1] < d_losses[0], f"LADD D did not converge: {d_losses[0]:.4f} -> {d_losses[-1]:.4f}"
    print(f"  [PASS 7/8] Convergence verified: critic MSE {c_losses[0]:.4f} -> {c_losses[-1]:.4f} | LADD D Hinge {d_losses[0]:.4f} -> {d_losses[-1]:.4f}")

    # 8. Export ComfyUI LoRA & validate keys
    with tempfile.TemporaryDirectory() as td:
        out_lora = Path(td) / "test_turbo_v2.safetensors"
        n_exported = export_peft_to_comfy_lora(model, "student", rank=8, out_path=out_lora, meta={"method": "eDMD+LADD"})
        expected_tensors = 8 * 10 * 3  # 8 blocks * 10 linears * (down, up, alpha)
        assert n_exported == expected_tensors, f"Expected {expected_tensors}, got {n_exported}"
        with safe_open(str(out_lora), framework="pt") as sf:
            ks = list(sf.keys())
            assert all(k.startswith("diffusion_model.blocks.") for k in ks)
            assert any(".self_attn.q_proj.lora_down.weight" in k for k in ks)
            assert any(".cross_attn.v_proj.lora_up.weight" in k for k in ks)
            assert any(".mlp.layer1.alpha" in k for k in ks)
    print(f"  [PASS 8/8] ComfyUI LoRA export verified: {n_exported}/{expected_tensors} exact diffusion_model.blocks.* tensors")
    print(f"\nALL 8/8 eDMD + LADD INVARIANTS PASSED on {device} in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    run_all_tests()
