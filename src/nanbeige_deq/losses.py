"""Restoring-spring basin, zero-velocity attractor, teacher KL, and contraction diagnostics."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import DEQWrapper


@dataclass
class SpringLossConfig:
    w_kl: float = 1.0
    w_hid: float = 0.2
    w_drift: float = 0.1
    w_spring: float = 0.25
    spring_sigma: float = 0.20
    k_choices: tuple[int, ...] = (2, 3)
    kl_temp: float = 1.0
    ckpt_mode: str = "loop"


def compute_spring_losses(
    wrapper: DEQWrapper,
    input_ids: torch.Tensor,
    cfg: SpringLossConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    One training microbatch:
      1. Frozen teacher 2-loop (44-KV) logits + hidden target z_T
      2. Teacher-anchored student equilibrium KV* (seeded from z_T + 1 refinement step;
         eliminates untrained kv_star=None bootstrapper drift and saves 2 forward passes!)
      3. Randomized unroll K in cfg.k_choices against exact equilibrium single-KV
      4. Teacher KL + hidden anchor + gentle zero-drift attractor + restoring-spring basin
    """
    bsz, seqlen = input_ids.shape
    pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, -1)

    z_T, logits_T = wrapper.teacher_forward(input_ids)
    T = cfg.kl_temp
    p_T = F.softmax(logits_T.float() / T, dim=-1)

    wrapper.toggle["student"] = True
    with torch.no_grad():
        x_det = wrapper.base.embed_tokens(input_ids)
        # Seed equilibrium KV from frozen teacher z_T, then refine 1 step with the student
        kv_star = wrapper.extract_kv_star(z_T, pos)
        z_eq = wrapper.deq_step(z_T, x_det, pos, kv_star=kv_star, ckpt_mode="none")
        kv_star = wrapper.extract_kv_star(z_eq, pos)

    x = wrapper.base.embed_tokens(input_ids)
    K_roll = random.choice(cfg.k_choices)
    z = x
    z_k2 = None
    for k in range(K_roll):
        z = wrapper.deq_step(z, x, pos, kv_star=kv_star, ckpt_mode=cfg.ckpt_mode)
        if k == 1:
            z_k2 = z

    log_pK = F.log_softmax(wrapper.model.lm_head(z).float() / T, dim=-1)
    l_kl = F.kl_div(log_pK, p_T, reduction="batchmean") * (T * T) / seqlen
    if K_roll > 2 and z_k2 is not None:
        log_p2 = F.log_softmax(wrapper.model.lm_head(z_k2).float() / T, dim=-1)
        l_kl = 0.7 * l_kl + 0.3 * (F.kl_div(log_p2, p_T, reduction="batchmean") * (T * T) / seqlen)

    l_hid = F.mse_loss(z.float(), z_T.float())

    # Zero-velocity attractor at z*
    z_star = z.detach()
    z_drift_next = wrapper.deq_step(z_star, x, pos, kv_star=kv_star, ckpt_mode=cfg.ckpt_mode)
    l_drift = F.mse_loss(z_drift_next.float(), z_star.float())

    # Contractive Restoring Spring Basin around z* (from pudding-seg)
    sigma = cfg.spring_sigma * z_star.float().std(dim=-1, keepdim=True).clamp(min=1e-3)
    eps = torch.randn_like(z_star.float()) * sigma
    z_pert = (z_star.float() + eps).to(z_star.dtype)
    z_restored = wrapper.deq_step(z_pert, x, pos, kv_star=kv_star, ckpt_mode=cfg.ckpt_mode)
    l_spring = F.mse_loss(z_restored.float(), z_star.float())

    total = (
        cfg.w_kl * l_kl
        + cfg.w_hid * l_hid
        + cfg.w_drift * l_drift
        + cfg.w_spring * l_spring
    )
    metrics = {
        "loss": total.item(),
        "kl": l_kl.item(),
        "hid": l_hid.item(),
        "drift": l_drift.item(),
        "spring": l_spring.item(),
    }
    return total, metrics


@torch.no_grad()
def empirical_lipschitz(
    wrapper: DEQWrapper,
    input_ids: torch.Tensor,
    n_dirs: int = 5,
    eps_scale: float = 0.1,
) -> float:
    """Empirical local contraction ratio ||G(z* + v) - G(z*)|| / ||v|| (<1 = strictly contractive)."""
    wrapper.toggle["student"] = True
    bsz, seqlen = input_ids.shape
    pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
    z_T, _ = wrapper.teacher_forward(input_ids)
    wrapper.toggle["student"] = True
    x = wrapper.base.embed_tokens(input_ids)
    kv_star = wrapper.extract_kv_star(z_T, pos)
    z = wrapper.deq_step(z_T, x, pos, kv_star=kv_star)
    kv_star = wrapper.extract_kv_star(z, pos)
    z = wrapper.deq_step(z, x, pos, kv_star=kv_star)

    z0 = wrapper.deq_step(z, x, pos, kv_star=kv_star)
    ratios = []
    for _ in range(n_dirs):
        v = torch.randn_like(z.float())
        v = v / (v.norm() + 1e-8) * (eps_scale * z.float().norm())
        z1 = wrapper.deq_step((z.float() + v).to(z.dtype), x, pos, kv_star=kv_star)
        ratios.append(((z1 - z0).float().norm() / (v.norm() + 1e-8)).item())
    return sum(ratios) / len(ratios)
