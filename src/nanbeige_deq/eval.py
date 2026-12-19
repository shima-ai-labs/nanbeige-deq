"""Evaluation utilities: parallel/AR single-KV PPL/KL across K, Lipschitz, and generations."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .losses import empirical_lipschitz
from .model import DEQWrapper


@torch.no_grad()
def eval_parallel_depths(
    wrapper: DEQWrapper,
    val_chunks: list[torch.Tensor],
    depths: tuple[int, ...] = (1, 2, 3, 4),
    max_chunks: int = 6,
) -> dict[int, dict[str, float]]:
    wrapper.toggle["student"] = True
    device = next(wrapper.model.parameters()).device
    ppls = {k: [] for k in depths}
    diffs = {k: [] for k in depths if k >= 2}
    max_k = max(depths)

    for ch in val_chunks[:max_chunks]:
        ch = ch.to(device)
        pos = torch.arange(ch.shape[1], device=device).unsqueeze(0)
        z_T, _ = wrapper.teacher_forward(ch)
        wrapper.toggle["student"] = True
        x = wrapper.base.embed_tokens(ch)
        if wrapper.kv_commit_loop == 0:
            z0 = wrapper.init_state(x)
            kv_star = wrapper.extract_kv_star(z0, pos)
            z = z0
        else:
            _, z_e = wrapper.extract_kv_star_and_step(z_T, x, pos)
            kv_star = wrapper.extract_kv_star(z_e, pos)
            z = wrapper.init_state(x)
            split_l = max(0, int(getattr(wrapper, "kv_split_layer", 0)))
            if split_l > 0:
                kv_0 = wrapper.extract_kv_star(z, pos)
                kv_star = kv_0[:split_l] + kv_star[split_l:]

        for k in range(1, max_k + 1):
            step_kv = None if (wrapper.kv_commit_loop == 0 and k == 1) else kv_star
            z_new = wrapper.deq_step(z, x, pos, kv_star=step_kv)
            if k in diffs:
                diffs[k].append(
                    ((z_new - z).float().norm(dim=-1) / (z_new.float().norm(dim=-1) + 1e-8)).mean().item()
                )
            z = z_new
            if k in ppls:
                lg = wrapper.model.lm_head(z).float()
                ppls[k].append(F.cross_entropy(lg[0, :-1], ch[0, 1:]).item())

    out: dict[int, dict[str, float]] = {}
    for k in depths:
        mn = sum(ppls[k]) / len(ppls[k])
        out[k] = {"nll": mn, "ppl": math.exp(mn)}
        if k in diffs:
            out[k]["rel_diff"] = sum(diffs[k]) / len(diffs[k])
    return out


@torch.no_grad()
def eval_ar_single_kv(
    wrapper: DEQWrapper,
    val_chunks: list[torch.Tensor],
    depths: tuple[int, ...] = (1, 2, 3, 4, 6),
    seq_len: int = 128,
    max_chunks: int = 4,
) -> dict:
    """Exact sequential autoregressive 22-layer single-KV benchmark against the 44-KV teacher."""
    device = next(wrapper.model.parameters()).device
    ar_chunks = [c[:, :seq_len].to(device) for c in val_chunks[:max_chunks]]
    results: dict[int, dict[str, float]] = {}

    for K in depths:
        nlls, kls, agrees, ress = [], [], [], []
        for ch in ar_chunks:
            _, lg_T = wrapper.teacher_forward(ch)
            p_T = F.softmax(lg_T[0, :-1].float(), dim=-1)
            top_T = lg_T[0, :-1].argmax(-1)
            h_out, res = wrapper.ar_forward(ch, K=K)
            lg = wrapper.model.lm_head(h_out).float()
            nlls.append(F.cross_entropy(lg[0, :-1], ch[0, 1:]).item())
            kls.append(F.kl_div(F.log_softmax(lg[0, :-1], dim=-1), p_T, reduction="batchmean").item())
            agrees.append((lg[0, :-1].argmax(-1) == top_T).float().mean().item())
            ress.append(res)
        mn = sum(nlls) / len(nlls)
        results[K] = {
            "nll": mn,
            "ppl": math.exp(mn),
            "kl": sum(kls) / len(kls),
            "top1_agree": sum(agrees) / len(agrees),
            "last_rel_diff": sum(ress) / len(ress),
        }

    lip = empirical_lipschitz(wrapper, val_chunks[0].to(device))
    return {"ar_depths": results, "lipschitz": lip, "beta_mean": torch.sigmoid(wrapper.beta_logit).mean().item()}
