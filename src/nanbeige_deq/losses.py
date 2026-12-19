"""Restoring-spring hinge basin, zero-velocity attractor, chunked exact KL, and contraction diagnostics."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .model import DEQWrapper


@dataclass
class SpringLossConfig:
    w_kl: float = 1.0
    w_hid: float = 0.2
    w_drift: float = 0.08
    w_spring: float = 0.25
    w_k1_kl: float = 0.0  # Anytime-depth K=1 KL weight (e.g. 0.25 with k1_conf_thresh=0.90 for easy-token early exit)
    k1_conf_thresh: float = 0.0  # If >0, apply K=1 KL ONLY where teacher max_prob >= thresh (preserves hard-token scratchpad)
    k1_hard_cap: float = 0.55  # Anti-overconfidence hinge cap for student K=1 max_prob on hard tokens
    w_k1_hard_cap: float = 0.5  # Weight of anti-overconfidence hinge inside gated K=1 loss
    mixed_kv_commit: bool = False  # If True (with kv_commit_loop=1): easy tokens commit KV(z_0), hard tokens commit deep KV(z_1)
    mixed_kv_prob: float = 1.0  # Prob of using mixed KV(z_0)/KV(z_1) vs pure KV(z_1) per microbatch (0.5 keeps fixed K=2/3 in-dist!)
    mixed_tau_min: float = 0.0  # If >0 with mixed_tau_max>min, sample per-batch exit threshold tau ~ Uniform(min, max)
    mixed_tau_max: float = 0.0
    mixed_use_student_mask: bool = False  # In AR refinement, gate mixed KV using student Loop-0's own max_prob >= tau (exact inference match)
    w_kv_align: float = 0.0  # Normalized relative-L2 alignment pulling Loop-0 KV(z_0) into deep KV(z_1).detach() subspace on easy tokens
    w_k2_aux: float = 0.25  # Auxiliary K=2 KL weight when K_roll >= 3
    w_mono: float = 0.0  # Per-token monotonic refinement margin loss ReLU(KL(z_{k+1}) - (1-margin)*KL(z_k).detach())
    mono_margin: float = 0.15  # Target fractional KL reduction per extra loop on hard tokens (0 on easy tokens = non-regression)
    spring_anchor_kmax: bool = False  # Anchor l_drift & l_spring at K_max (unfreezes intermediate K=2,3 loops so they can keep refining!)
    w_z12: float = 0.0  # Gentle ||z_1 - stopgrad(z_2)||^2 pull to unify K=2 & K=3 KV manifolds
    spring_sigma: float = 0.20
    spring_target_lip: float = 0.55  # Upper hinge target contraction ratio (<=0 uses legacy MSE)
    spring_min_lip: float = 0.0  # Lower spectral band floor (e.g. 0.45 prevents over-contraction / dead K=3)
    spring_bridge_prob: float = 0.0  # Prob of perturbing along z_1 -> z* trajectory bridge instead of isotropic noise
    ar_kv_refine_steps: int = 1  # Self-consistent fixed-point refinement passes for student KV(z_{commit})
    k_choices: tuple[int, ...] = (2, 3)
    kl_temp: float = 1.0
    ckpt_mode: str = "none"
    reg_frac: float = 0.5  # Fraction of batch used for drift + spring regularizers
    kl_chunk_tokens: int = 512  # Chunked exact KL to avoid multi-GB fp32 logit spikes


def chunked_jsd_kl_loss(
    lm_head: torch.nn.Module,
    z_student: torch.Tensor,
    logits_teacher: torch.Tensor,
    temp: float = 1.0,
    chunk_tokens: int = 512,
    jsd_beta: float = 0.0,
    mask: torch.Tensor | None = None,
    focal_gamma: float = 0.0,
    focal_max_weight: float = 5.0,
) -> torch.Tensor:
    """
    Chunked exact full-vocab generalized JSD / KL loss over optional token mask:
      - jsd_beta == 0.0: Forward KL  KL(p_T || p_S)
      - jsd_beta == 1.0: Reverse KL  KL(p_S || p_T)
      - 0 < jsd_beta < 1: Generalized JSD  (1 - beta) KL(p_T || m) + beta KL(p_S || m), m = (1-beta)p_T + beta p_S
      - focal_gamma > 0: stop-grad hard-token reweighting w_t ∝ (d_t / mean(d))^focal_gamma (mean-1 normalized)
    """
    z_flat = z_student.reshape(-1, z_student.shape[-1])
    t_flat = logits_teacher.reshape(-1, logits_teacher.shape[-1])
    if mask is not None:
        m_flat = mask.reshape(-1).bool()
        if m_flat.sum().item() == 0:
            return z_flat.new_zeros((), dtype=torch.float32)
        z_flat = z_flat[m_flat]
        t_flat = t_flat[m_flat]

    n_tok = z_flat.shape[0]
    total = z_flat.new_zeros((), dtype=torch.float32)

    for s in range(0, n_tok, chunk_tokens):
        e = min(s + chunk_tokens, n_tok)
        lg_s = lm_head(z_flat[s:e]).float() / temp
        lg_t = t_flat[s:e].float() / temp
        log_p_s = F.log_softmax(lg_s, dim=-1)
        log_p_t = F.log_softmax(lg_t, dim=-1)
        if jsd_beta <= 0.0:
            p_t = log_p_t.exp()
            per_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1)
        elif jsd_beta >= 1.0:
            p_s = log_p_s.exp()
            per_tok = (p_s * (log_p_s - log_p_t)).sum(dim=-1)
        else:
            p_s = log_p_s.exp()
            p_t = log_p_t.exp()
            m = ((1.0 - jsd_beta) * p_t + jsd_beta * p_s).clamp(min=1e-12)
            log_m = m.log()
            kl_t = (p_t * (log_p_t - log_m)).sum(dim=-1)
            kl_s = (p_s * (log_p_s - log_m)).sum(dim=-1)
            per_tok = (1.0 - jsd_beta) * kl_t + jsd_beta * kl_s

        if focal_gamma > 0.0 and per_tok.shape[0] > 1:
            d_det = per_tok.detach().clamp(min=1e-6)
            w = (d_det / d_det.mean().clamp(min=1e-6)).pow(focal_gamma).clamp(min=0.25, max=focal_max_weight)
            w = w / w.mean().clamp(min=1e-6)
            chunk_loss = (w * per_tok).sum()
        else:
            chunk_loss = per_tok.sum()
        total = total + chunk_loss * (temp * temp)

    return total / n_tok


def _chunked_kl_loss(
    lm_head: torch.nn.Module,
    z_student: torch.Tensor,
    logits_teacher: torch.Tensor,
    temp: float = 1.0,
    chunk_tokens: int = 512,
) -> torch.Tensor:
    return chunked_jsd_kl_loss(lm_head, z_student, logits_teacher, temp=temp, chunk_tokens=chunk_tokens, jsd_beta=0.0)


@torch.no_grad()
def _chunked_per_tok_kl_detached(
    lm_head: torch.nn.Module,
    z_student: torch.Tensor,
    logits_teacher: torch.Tensor,
    temp: float = 1.0,
    chunk_tokens: int = 512,
) -> torch.Tensor:
    """Compute detached [N] per-token forward KL(p_T || p_S) in memory-safe chunks."""
    z_flat = z_student.reshape(-1, z_student.shape[-1])
    t_flat = logits_teacher.reshape(-1, logits_teacher.shape[-1])
    n_tok = z_flat.shape[0]
    out = torch.empty(n_tok, dtype=torch.float32, device=z_flat.device)
    for s in range(0, n_tok, chunk_tokens):
        e = min(s + chunk_tokens, n_tok)
        lg_s = lm_head(z_flat[s:e]).float() / temp
        lg_t = t_flat[s:e].float() / temp
        log_p_s = F.log_softmax(lg_s, dim=-1)
        p_t = F.softmax(lg_t, dim=-1)
        out[s:e] = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (temp * temp)
    return out


def chunked_kl_and_mono_loss(
    lm_head: torch.nn.Module,
    z_curr: torch.Tensor,
    logits_teacher: torch.Tensor,
    prev_kl_per_tok: torch.Tensor | None = None,
    mono_margin: float = 0.15,
    temp: float = 1.0,
    chunk_tokens: int = 512,
    use_ckpt: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Memory-safe (checkpointed) chunked KL(p_T || p_{S,k}) + per-token monotonic contrastive margin:
      L_mono = mean_t ReLU(KL_t(z_k) - (1 - mono_margin) * KL_t(z_{k-1}).detach())
    - Easy tokens (prev KL ≈ 0): strict non-regression guardrail (KL_k <= KL_{k-1}).
    - Hard tokens (prev KL large): pushes Loop k to cut remaining error by >= mono_margin.
    - prev_kl_per_tok is detached so Loop k can NEVER cheat by sabotaging Loop k-1.
    """
    z_flat = z_curr.reshape(-1, z_curr.shape[-1])
    t_flat = logits_teacher.reshape(-1, logits_teacher.shape[-1])
    n_tok = z_flat.shape[0]
    kl_tot = z_flat.new_zeros((), dtype=torch.float32)
    mono_tot = z_flat.new_zeros((), dtype=torch.float32)
    scale = temp * temp
    keep_frac = 1.0 - mono_margin

    def _chunk_kl_only(zc: torch.Tensor, tc: torch.Tensor) -> torch.Tensor:
        lg_s = lm_head(zc).float() / temp
        lg_t = tc.float() / temp
        per_tok = F.kl_div(F.log_softmax(lg_s, dim=-1), F.softmax(lg_t, dim=-1), reduction="none").sum(dim=-1) * scale
        return per_tok.sum()

    def _chunk_kl_mono(zc: torch.Tensor, tc: torch.Tensor, pc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lg_s = lm_head(zc).float() / temp
        lg_t = tc.float() / temp
        per_tok = F.kl_div(F.log_softmax(lg_s, dim=-1), F.softmax(lg_t, dim=-1), reduction="none").sum(dim=-1) * scale
        return per_tok.sum(), F.relu(per_tok - keep_frac * pc).sum()

    for s in range(0, n_tok, chunk_tokens):
        e = min(s + chunk_tokens, n_tok)
        zc, tc = z_flat[s:e], t_flat[s:e]
        if prev_kl_per_tok is None:
            ks = checkpoint(_chunk_kl_only, zc, tc, use_reentrant=False) if (use_ckpt and zc.requires_grad) else _chunk_kl_only(zc, tc)
            kl_tot = kl_tot + ks
        else:
            pc = prev_kl_per_tok[s:e].detach()
            if use_ckpt and zc.requires_grad:
                ks, ms = checkpoint(_chunk_kl_mono, zc, tc, pc, use_reentrant=False)
            else:
                ks, ms = _chunk_kl_mono(zc, tc, pc)
            kl_tot = kl_tot + ks
            mono_tot = mono_tot + ms

    return kl_tot / n_tok, mono_tot / n_tok


def chunked_gated_k1_loss(
    lm_head: torch.nn.Module,
    z_k1: torch.Tensor,
    logits_teacher: torch.Tensor,
    conf_thresh: float = 0.85,
    hard_cap: float = 0.55,
    w_hard_cap: float = 0.5,
    temp: float = 1.0,
    chunk_tokens: int = 512,
) -> tuple[torch.Tensor, float]:
    """
    Confidence-gated K=1 loss for zero-router adaptive early exit:
      - Easy tokens (teacher max_prob >= conf_thresh): forward KL(p_T || p_{S,1})
      - Hard tokens (teacher max_prob < conf_thresh): anti-overconfidence hinge
        w_hard_cap * relu(max_p_{S,1} - hard_cap)^2 (zero gradient whenever max_p_{S,1} <= hard_cap,
        keeping Loop 0's hidden scratchpad untouched while preventing false K=1 exits).
    Returns (loss, easy_token_fraction).
    """
    z_flat = z_k1.reshape(-1, z_k1.shape[-1])
    t_flat = logits_teacher.reshape(-1, logits_teacher.shape[-1])
    n_tok = z_flat.shape[0]
    easy_kl_sum = z_flat.new_zeros((), dtype=torch.float32)
    hard_pen_sum = z_flat.new_zeros((), dtype=torch.float32)
    n_easy = 0
    n_hard = 0

    for s in range(0, n_tok, chunk_tokens):
        e = min(s + chunk_tokens, n_tok)
        lg_s = lm_head(z_flat[s:e]).float() / temp
        lg_t = t_flat[s:e].float() / temp
        log_p_s = F.log_softmax(lg_s, dim=-1)
        p_t = F.softmax(lg_t, dim=-1)
        easy = p_t.max(dim=-1).values >= conf_thresh
        hard = ~easy

        ce = int(easy.sum().item())
        ch = int(hard.sum().item())
        if ce > 0:
            easy_kl_sum = easy_kl_sum + F.kl_div(log_p_s[easy], p_t[easy], reduction="sum") * (temp * temp)
            n_easy += ce
        if ch > 0 and w_hard_cap > 0.0:
            max_p_s = log_p_s[hard].exp().max(dim=-1).values
            hard_pen_sum = hard_pen_sum + F.relu(max_p_s - hard_cap).pow(2).sum()
            n_hard += ch

    loss = z_flat.new_zeros((), dtype=torch.float32)
    if n_easy > 0:
        loss = loss + easy_kl_sum / n_easy
    if n_hard > 0 and w_hard_cap > 0.0:
        loss = loss + w_hard_cap * (hard_pen_sum / n_hard)
    return loss, float(n_easy) / max(1, n_tok)


@torch.no_grad()
def _teacher_easy_mask(logits_teacher: torch.Tensor, conf_thresh: float, chunk_tokens: int = 512) -> torch.Tensor:
    """Compute [B, L] boolean mask where teacher max_prob >= conf_thresh in memory-safe chunks."""
    bsz, seqlen, vocab = logits_teacher.shape
    flat = logits_teacher.reshape(-1, vocab)
    out = torch.empty(flat.shape[0], dtype=torch.bool, device=logits_teacher.device)
    for s in range(0, flat.shape[0], chunk_tokens):
        e = min(s + chunk_tokens, flat.shape[0])
        out[s:e] = F.softmax(flat[s:e].float(), dim=-1).max(dim=-1).values >= conf_thresh
    return out.view(bsz, seqlen)


@torch.no_grad()
def _student_easy_mask(
    lm_head: torch.nn.Module, z: torch.Tensor, conf_thresh: float, chunk_tokens: int = 512
) -> torch.Tensor:
    """Compute [B, L] boolean mask where student max_prob(lm_head(z)) >= conf_thresh in memory-safe chunks."""
    bsz, seqlen, hid = z.shape
    flat = z.reshape(-1, hid)
    out = torch.empty(flat.shape[0], dtype=torch.bool, device=z.device)
    for s in range(0, flat.shape[0], chunk_tokens):
        e = min(s + chunk_tokens, flat.shape[0])
        lg = lm_head(flat[s:e]).float()
        out[s:e] = F.softmax(lg, dim=-1).max(dim=-1).values >= conf_thresh
    return out.view(bsz, seqlen)


def _combine_split_kv(
    kv_loop0: list[tuple[torch.Tensor, torch.Tensor]],
    kv_deep: list[tuple[torch.Tensor, torch.Tensor]],
    split_layer: int,
    easy_mask_4d: torch.Tensor | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """
    Layer-split KV assembly:
      - Shallow layers i < split_layer: ALWAYS commit Loop-0 KV(z_0) (zero subspace split, zero blinding).
      - Deep layers i >= split_layer: commit mixed KV(z_0)/KV(z_1) if easy_mask_4d is given, else pure KV(z_1).
    """
    out: list[tuple[torch.Tensor, torch.Tensor]] = []
    for i, ((k0, v0), (kd, vd)) in enumerate(zip(kv_loop0, kv_deep)):
        if split_layer > 0 and i < split_layer:
            out.append((k0, v0))
        elif easy_mask_4d is not None:
            out.append((torch.where(easy_mask_4d, k0, kd), torch.where(easy_mask_4d, v0, vd)))
        else:
            out.append((kd, vd))
    return out


def compute_spring_losses(
    wrapper: DEQWrapper,
    input_ids: torch.Tensor,
    cfg: SpringLossConfig,
    ar_kv_prob: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    One training microbatch:
      1. Frozen teacher 2-loop (44-KV) logits + hidden target z_T
      2. Equilibrium KV*:
         - kv_commit_loop == 0: exact Loop-0 KV(z_0) commit
         - kv_commit_loop == 1 + mixed_kv_commit: easy tokens commit KV(z_0), hard tokens commit deep KV(z_1)
           (with optional mixed_kv_prob < 1.0, random tau, student Loop-0 mask, and KV(z_0)->KV(z_1) alignment!)
         - kv_commit_loop == 1 (standard): all tokens commit deep KV(z_1)
      3. Randomized unroll K in cfg.k_choices from z_0 = init_state(x)
      4. Chunked exact teacher KL + optional confidence-gated K=1 + KV alignment + hidden anchor + drift + spring
    """
    bsz, seqlen = input_ids.shape
    pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, -1)

    z_T, logits_T = wrapper.teacher_forward(input_ids)
    K_roll = random.choice(cfg.k_choices)

    wrapper.toggle["student"] = True
    x = wrapper.base.embed_tokens(input_ids)
    z0_init = wrapper.init_state(x)
    kv_1_ref: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    align_easy_m: torch.Tensor | None = None
    split_l = max(0, int(getattr(wrapper, "kv_split_layer", 0)))

    if wrapper.kv_commit_loop == 0:
        # Exact Loop-0 KV(z_0) commit: 1:1 identical between parallel training and sequential AR for all K>=1!
        with torch.no_grad():
            kv_star = wrapper.extract_kv_star(z0_init.detach(), pos)
    else:
        with torch.no_grad():
            # Merged 1-pass kv_T + z_eq (saves a full 22-layer forward pass vs separate extract + step!)
            kv_T, z_eq = wrapper.extract_kv_star_and_step(z_T, x, pos)
            want_mixed_any = cfg.mixed_kv_commit and wrapper.kv_commit_loop == 1 and cfg.k1_conf_thresh > 0.0
            do_mixed = want_mixed_any and (random.random() < cfg.mixed_kv_prob)
            need_teacher_mask = do_mixed or (cfg.w_kv_align > 0.0 and cfg.k1_conf_thresh > 0.0)
            tau_mb = (
                random.uniform(cfg.mixed_tau_min, cfg.mixed_tau_max)
                if (do_mixed and cfg.mixed_tau_max > cfg.mixed_tau_min > 0.0)
                else cfg.k1_conf_thresh
            )
            teacher_easy_m = (
                _teacher_easy_mask(logits_T, cfg.k1_conf_thresh, cfg.kl_chunk_tokens) if need_teacher_mask else None
            )

            if ar_kv_prob > 0.0 and random.random() < ar_kv_prob:
                # Match real AR decode: commit KV from z_{commit_idx} (with optional layer-split and/or mixed early-exit)
                commit_idx = wrapper.resolve_commit_loop(K_roll)
                if (do_mixed or split_l > 0) and commit_idx == 1:
                    kv_0_init = wrapper.extract_kv_star(z0_init.detach(), pos)
                    em4 = teacher_easy_m[:, None, :, None] if do_mixed else None
                    kv_seed = _combine_split_kv(kv_0_init, kv_T, split_l, em4)
                    cur_easy = teacher_easy_m
                    kv_1 = kv_T
                    n_passes = 1 + cfg.ar_kv_refine_steps
                    for _ in range(n_passes):
                        # Exact 22-layer Loop-0 pass attending to kv_seed -> produces BOTH z_1 AND exact loop0_kv!
                        z_1_p, kv_loop0 = wrapper.step_and_extract_kv(z0_init.detach(), x, pos, kv_star=kv_seed)
                        # Exact 22-layer Loop-1 pass attending to kv_seed -> produces exact loop1_kv!
                        _, kv_1 = wrapper.step_and_extract_kv(z_1_p, x, pos, kv_star=kv_seed)
                        if do_mixed:
                            if cfg.mixed_use_student_mask:
                                cur_easy = _student_easy_mask(wrapper.model.lm_head, z_1_p, tau_mb, cfg.kl_chunk_tokens)
                            else:
                                cur_easy = teacher_easy_m
                            em4 = cur_easy[:, None, :, None]
                        else:
                            em4 = None
                        kv_seed = _combine_split_kv(kv_loop0, kv_1, split_l, em4)
                    kv_star = kv_seed
                    kv_1_ref = kv_1
                    align_easy_m = (
                        (teacher_easy_m | cur_easy)
                        if (do_mixed and teacher_easy_m is not None and cur_easy is not None)
                        else teacher_easy_m
                    )
                else:
                    ema_a = getattr(wrapper, "kv_ema_alpha", 0.0)
                    use_ema = ema_a > 0.0 and wrapper.kv_commit_loop >= 0
                    kv_seed = kv_T
                    kv_1 = kv_T
                    n_passes = 1 + (cfg.ar_kv_refine_steps if wrapper.kv_commit_loop >= 0 else 0)
                    for _ in range(n_passes):
                        z_prev = z0_init.detach()
                        if use_ema:
                            kv_ema = kv_seed
                            for li in range(K_roll):
                                z_prev, kv_l = wrapper.step_and_extract_kv(z_prev, x, pos, kv_star=kv_seed)
                                if li == commit_idx:
                                    kv_ema = kv_l
                                elif li > commit_idx:
                                    kv_ema = [
                                        (
                                            ((1.0 - ema_a) * ek.float() + ema_a * lk.float()).to(lk.dtype),
                                            ((1.0 - ema_a) * ev.float() + ema_a * lv.float()).to(lv.dtype),
                                        )
                                        for (ek, ev), (lk, lv) in zip(kv_ema, kv_l)
                                    ]
                            kv_1 = kv_ema
                        else:
                            for _ in range(commit_idx):
                                z_prev = wrapper.deq_step(z_prev, x, pos, kv_star=kv_seed, ckpt_mode="none")
                            kv_1 = wrapper.extract_kv_star(z_prev, pos)
                        kv_seed = kv_1
                    kv_star = kv_seed
                    kv_1_ref = kv_1
                    align_easy_m = teacher_easy_m
            else:
                kv_eq = wrapper.extract_kv_star(z_eq, pos)
                if do_mixed or split_l > 0:
                    kv_0 = wrapper.extract_kv_star(z0_init.detach(), pos)
                    em4 = teacher_easy_m[:, None, :, None] if do_mixed else None
                    kv_star = _combine_split_kv(kv_0, kv_eq, split_l, em4)
                else:
                    kv_star = kv_eq
                kv_1_ref = kv_eq
                align_easy_m = teacher_easy_m

    z = z0_init
    z_traj: list[torch.Tensor] = []
    l_kv_align = z.new_zeros((), dtype=torch.float32)
    for k in range(K_roll):
        step_kv = None if (wrapper.kv_commit_loop == 0 and k == 0) else kv_star
        if k == 0 and cfg.w_kv_align > 0.0 and kv_1_ref is not None and align_easy_m is not None:
            z, l_kv_align = wrapper.deq_step_with_kv_align(
                z,
                x,
                pos,
                kv_star=step_kv,
                kv_align_targets=kv_1_ref,
                kv_align_mask=align_easy_m,
                ckpt_mode=cfg.ckpt_mode,
                kv_align_start_layer=split_l,
            )
        else:
            z = wrapper.deq_step(z, x, pos, kv_star=step_kv, ckpt_mode=cfg.ckpt_mode)
        z_traj.append(z)
    z_k1 = z_traj[0] if len(z_traj) >= 1 else None
    z_k2 = z_traj[1] if len(z_traj) >= 2 else None

    kl1_val = 0.0
    l_mono = z.new_zeros((), dtype=torch.float32)

    def _compute_k1_loss(zk1: torch.Tensor) -> torch.Tensor:
        if cfg.k1_conf_thresh > 0.0:
            lk1, _ = chunked_gated_k1_loss(
                wrapper.model.lm_head,
                zk1,
                logits_T,
                conf_thresh=cfg.k1_conf_thresh,
                hard_cap=cfg.k1_hard_cap,
                w_hard_cap=cfg.w_k1_hard_cap,
                temp=cfg.kl_temp,
                chunk_tokens=cfg.kl_chunk_tokens,
            )
            return lk1
        return _chunked_kl_loss(
            wrapper.model.lm_head, zk1, logits_T, temp=cfg.kl_temp, chunk_tokens=cfg.kl_chunk_tokens
        )

    if cfg.w_mono > 0.0 and K_roll >= 3:
        # Supervise every depth k = 2..K_roll with checkpointed KL + per-token monotonic contrastive margin (k-1 -> k)
        depth_kls: list[torch.Tensor] = []
        mono_terms: list[torch.Tensor] = []
        prev_kl_det: torch.Tensor | None = None
        for idx_k in range(1, K_roll):  # idx_k=1 -> K=2, idx_k=2 -> K=3, idx_k=3 -> K=4
            zk = z_traj[idx_k]
            if idx_k == 1:
                kl_k, _ = chunked_kl_and_mono_loss(
                    wrapper.model.lm_head, zk, logits_T, prev_kl_per_tok=None,
                    temp=cfg.kl_temp, chunk_tokens=cfg.kl_chunk_tokens, use_ckpt=(cfg.ckpt_mode != "none"),
                )
            else:
                prev_kl_det = _chunked_per_tok_kl_detached(
                    wrapper.model.lm_head, z_traj[idx_k - 1], logits_T,
                    temp=cfg.kl_temp, chunk_tokens=cfg.kl_chunk_tokens,
                )
                kl_k, mk = chunked_kl_and_mono_loss(
                    wrapper.model.lm_head, zk, logits_T, prev_kl_per_tok=prev_kl_det,
                    mono_margin=cfg.mono_margin, temp=cfg.kl_temp, chunk_tokens=cfg.kl_chunk_tokens,
                    use_ckpt=(cfg.ckpt_mode != "none"),
                )
                mono_terms.append(mk)
            depth_kls.append(kl_k)

        if len(depth_kls) == 2:  # K_roll == 3: K=2, K=3
            l_kl = cfg.w_k2_aux * depth_kls[0] + (1.0 - cfg.w_k2_aux) * depth_kls[1]
        else:  # K_roll >= 4: emphasize deepest loop while supervising every intermediate depth
            w_last = 0.50
            w_rem = (1.0 - w_last) / (len(depth_kls) - 1)
            l_kl = sum(w_rem * dkl for dkl in depth_kls[:-1]) + w_last * depth_kls[-1]
        if mono_terms:
            l_mono = sum(mono_terms) / len(mono_terms)
        if cfg.w_k1_kl > 0.0 and z_k1 is not None:
            l_kl1 = _compute_k1_loss(z_k1)
            kl1_val = l_kl1.item()
            l_kl = (1.0 - cfg.w_k1_kl) * l_kl + cfg.w_k1_kl * l_kl1
    else:
        l_kl_final = _chunked_kl_loss(
            wrapper.model.lm_head, z, logits_T, temp=cfg.kl_temp, chunk_tokens=cfg.kl_chunk_tokens
        )
        l_kl = l_kl_final
        if K_roll >= 3 and z_k2 is not None and cfg.w_k2_aux > 0.0:
            l_kl2 = _chunked_kl_loss(
                wrapper.model.lm_head, z_k2, logits_T, temp=cfg.kl_temp, chunk_tokens=cfg.kl_chunk_tokens
            )
            if cfg.w_k1_kl > 0.0 and z_k1 is not None:
                l_kl1 = _compute_k1_loss(z_k1)
                kl1_val = l_kl1.item()
                w_main = max(0.1, 1.0 - cfg.w_k1_kl - cfg.w_k2_aux)
                l_kl = w_main * l_kl_final + cfg.w_k2_aux * l_kl2 + cfg.w_k1_kl * l_kl1
            else:
                l_kl = (1.0 - cfg.w_k2_aux) * l_kl_final + cfg.w_k2_aux * l_kl2
        elif K_roll == 2 and cfg.w_k1_kl > 0.0 and z_k1 is not None:
            l_kl1 = _compute_k1_loss(z_k1)
            kl1_val = l_kl1.item()
            l_kl = (1.0 - cfg.w_k1_kl) * l_kl_final + cfg.w_k1_kl * l_kl1

    l_hid = F.mse_loss(z.float(), z_T.float())
    l_z12 = (
        F.mse_loss(z_k1.float(), z_k2.detach().float())
        if (cfg.w_z12 > 0.0 and z_k1 is not None and z_k2 is not None)
        else z.new_zeros((), dtype=torch.float32)
    )

    # Slice batch for drift + spring regularizers to halve regularizer compute
    b_reg = max(1, min(bsz, int(round(bsz * cfg.reg_frac))))
    x_reg = x[:b_reg]
    pos_reg = pos[:b_reg]
    kv_reg = [(ks[:b_reg], vs[:b_reg]) for ks, vs in kv_star]
    z_star = z[:b_reg].detach()
    k_max_anchor = max(cfg.k_choices)
    if cfg.spring_anchor_kmax and K_roll < k_max_anchor:
        # Roll z_star forward to K_max under no_grad so l_drift/l_spring never prematurely freeze K=2 or K=3!
        with torch.no_grad():
            for _ in range(k_max_anchor - K_roll):
                z_star = wrapper.deq_step(z_star, x_reg, pos_reg, kv_star=kv_reg, ckpt_mode="none")

    # Zero-velocity attractor at z*
    z_drift_next = wrapper.deq_step(z_star, x_reg, pos_reg, kv_star=kv_reg, ckpt_mode=cfg.ckpt_mode)
    l_drift = F.mse_loss(z_drift_next.float(), z_star.float())

    # Contractive Restoring Spring Basin around z* (optional lower floor + trajectory-bridge perturbations)
    if (
        cfg.spring_bridge_prob > 0.0
        and z_k1 is not None
        and random.random() < cfg.spring_bridge_prob
    ):
        t_br = torch.empty((b_reg, 1, 1), device=z_star.device, dtype=torch.float32).uniform_(0.2, 0.7)
        eps = t_br * (z_k1[:b_reg].detach().float() - z_star.float())
    else:
        sigma = cfg.spring_sigma * z_star.float().std(dim=-1, keepdim=True).clamp(min=1e-3)
        eps = torch.randn_like(z_star.float()) * sigma
    z_pert = (z_star.float() + eps).to(z_star.dtype)
    z_restored = wrapper.deq_step(z_pert, x_reg, pos_reg, kv_star=kv_reg, ckpt_mode=cfg.ckpt_mode)
    eps_norm = eps.norm(dim=-1).clamp(min=1e-4)
    res_norm = (z_restored.float() - z_star.float()).norm(dim=-1)
    ratio = res_norm / eps_norm
    if cfg.spring_target_lip > 0.0:
        over = F.relu(ratio - cfg.spring_target_lip)
        under = F.relu(cfg.spring_min_lip - ratio) if cfg.spring_min_lip > 0.0 else 0.0
        l_spring = (over + under).pow(2).mean()
    else:
        l_spring = F.mse_loss(z_restored.float(), z_star.float())

    total = (
        cfg.w_kl * l_kl
        + cfg.w_mono * l_mono
        + cfg.w_hid * l_hid
        + cfg.w_drift * l_drift
        + cfg.w_spring * l_spring
        + cfg.w_z12 * l_z12
        + cfg.w_kv_align * l_kv_align
    )
    metrics = {
        "loss": total.item(),
        "kl": l_kl.item(),
        "kl1": kl1_val,
        "mono": l_mono.item(),
        "kv_align": l_kv_align.item(),
        "hid": l_hid.item(),
        "drift": l_drift.item(),
        "spring": l_spring.item(),
        "spring_ratio": ratio.mean().item(),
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
    if wrapper.kv_commit_loop == 0:
        z_init = wrapper.init_state(x)
        kv_star, z = wrapper.extract_kv_star_and_step(z_init, x, pos)
        z = wrapper.deq_step(z, x, pos, kv_star=kv_star)
    else:
        _, z = wrapper.extract_kv_star_and_step(z_T, x, pos)
        kv_star, z = wrapper.extract_kv_star_and_step(z, x, pos)

    z0 = wrapper.deq_step(z, x, pos, kv_star=kv_star)
    ratios = []
    for _ in range(n_dirs):
        v = torch.randn_like(z.float())
        v = v / (v.norm() + 1e-8) * (eps_scale * z.float().norm())
        z1 = wrapper.deq_step((z.float() + v).to(z.dtype), x, pos, kv_star=kv_star)
        ratios.append(((z1 - z0).float().norm() / (v.norm() + 1e-8)).item())
    return sum(ratios) / len(ratios)
