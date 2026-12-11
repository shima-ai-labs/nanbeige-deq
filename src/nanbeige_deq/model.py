"""Core DEQ wrapper, toggleable LoRA, exact parallel equilibrium-KV attention, and AR single-KV decode."""

from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


DEFAULT_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, s, hd = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, hd).reshape(b, h * n_rep, s, hd)


class LoRALinear(nn.Module):
    """Lightweight toggleable LoRA wrapper so frozen base weights double as the teacher."""

    def __init__(
        self,
        orig: nn.Linear,
        r: int,
        alpha: float,
        toggle_ref: dict[str, bool],
    ):
        super().__init__()
        self.orig = orig
        self.r = r
        self.alpha = alpha
        self.scale = alpha / r
        self._toggle_ref = toggle_ref
        device = orig.weight.device
        self.A = nn.Parameter(torch.empty(r, orig.in_features, device=device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(orig.out_features, r, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.orig(x)
        if not self._toggle_ref["student"]:
            return y
        dx = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return y + dx.to(y.dtype)

    @torch.no_grad()
    def merge_into_orig(self) -> nn.Linear:
        delta = (self.B @ self.A) * self.scale
        self.orig.weight.data.add_(delta.to(self.orig.weight.dtype))
        return self.orig


def parallel_eq_kv_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_star: Optional[torch.Tensor],
    v_star: Optional[torch.Tensor],
    num_key_value_groups: int,
    head_dim: int,
) -> torch.Tensor:
    """
    Exact parallel equivalent of sequential autoregressive equilibrium-KV attention.

    - If k_star is None: standard causal SDPA.
    - If k_star is provided: token i attends to (k_star[j], v_star[j]) for j < i,
      and to its own current-iteration (k[i], v[i]) for j == i.
    """
    seqlen = q.shape[-2]
    kr = repeat_kv(k, num_key_value_groups)
    vr = repeat_kv(v, num_key_value_groups)

    if k_star is None:
        return F.scaled_dot_product_attention(q, kr, vr, is_causal=seqlen > 1)

    ks = repeat_kv(k_star, num_key_value_groups)
    vs = repeat_kv(v_star, num_key_value_groups)
    scale = head_dim ** -0.5

    scores = torch.matmul(q.float(), ks.float().transpose(-2, -1)) * scale
    idx = torch.arange(seqlen, device=q.device)
    diag_scores = (q.float() * kr.float()).sum(dim=-1) * scale  # [B, H, L]

    eye = torch.eye(seqlen, device=q.device, dtype=torch.bool).view(1, 1, seqlen, seqlen)
    scores = torch.where(eye, diag_scores.unsqueeze(-1).expand_as(scores), scores)
    upper = torch.triu(torch.ones(seqlen, seqlen, device=q.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(upper.view(1, 1, seqlen, seqlen), float("-inf"))

    w = F.softmax(scores, dim=-1).to(v.dtype)
    w_diag = w[:, :, idx, idx]  # [B, H, L]
    w_off = w.masked_fill(eye, 0.0)
    return torch.matmul(w_off, vs) + w_diag.unsqueeze(-1) * vr


def fix_rope_buffers(model: nn.Module) -> None:
    """Recompute non-persistent RoPE inv_freq buffers (fixes transformers 5.x meta-init garbage)."""
    for m in model.modules():
        if hasattr(m, "inv_freq") and hasattr(m, "dim") and hasattr(m, "base"):
            dev = m.inv_freq.device
            inv_freq = 1.0 / (
                m.base ** (torch.arange(0, m.dim, 2, dtype=torch.int64, device=dev).float() / m.dim)
            )
            m.inv_freq.data.copy_(inv_freq.to(m.inv_freq.dtype))


class DEQWrapper(nn.Module):
    """
    Wraps a NanbeigeForCausalLM (or compatible Llama-like decoder) into a contractive
    O(1)-KV Deep Equilibrium block:

        G_W(z, x; KV*) = (1 - beta) * z + beta * Norm(F_W(z; KV*) + U(x))

    where KV* is a single 22-layer equilibrium KV cache shared across all solver depths K.
    """

    def __init__(
        self,
        model: nn.Module,
        rank: int = 64,
        alpha: Optional[float] = None,
        beta_init_logit: float = 1.4,
        target_names: Iterable[str] = DEFAULT_LORA_TARGETS,
        attach_lora: bool = True,
    ):
        super().__init__()
        self.model = model
        self.base = model.model
        fix_rope_buffers(self.model)
        self.target_names = tuple(target_names)
        self.toggle = {"student": True}

        for p in self.model.parameters():
            p.requires_grad_(False)

        d = model.config.hidden_size
        device = next(self.model.parameters()).device
        self.hidden_size = d
        self.rank = rank
        self.alpha = float(alpha if alpha is not None else rank * 2.0)

        self.lora_modules: dict[str, LoRALinear] = {}
        if attach_lora and rank > 0:
            for i, layer in enumerate(self.base.layers):
                for parent_name, parent in (("self_attn", layer.self_attn), ("mlp", layer.mlp)):
                    for name in self.target_names:
                        if hasattr(parent, name):
                            orig = getattr(parent, name)
                            wrapped = LoRALinear(orig, r=rank, alpha=self.alpha, toggle_ref=self.toggle)
                            setattr(parent, name, wrapped)
                            self.lora_modules[f"L{i}.{parent_name}.{name}"] = wrapped

        self.u_proj = nn.Linear(d, d, bias=False, device=device, dtype=torch.float32)
        nn.init.zeros_(self.u_proj.weight)
        self.beta_logit = nn.Parameter(torch.full((d,), beta_init_logit, device=device, dtype=torch.float32))

    def trainable_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for m in self.lora_modules.values():
            params.extend([m.A, m.B])
        params.extend([self.u_proj.weight, self.beta_logit])
        return params

    def run_layer(
        self,
        layer: nn.Module,
        h: torch.Tensor,
        pos: torch.Tensor,
        k_star: Optional[torch.Tensor],
        v_star: Optional[torch.Tensor],
    ) -> torch.Tensor:
        residual = h
        hn = layer.input_layernorm(h)
        attn = layer.self_attn
        bsz, seqlen, _ = hn.shape

        q = attn.q_proj(hn).view(bsz, seqlen, attn.num_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(hn).view(bsz, seqlen, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(hn).view(bsz, seqlen, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        cos, sin = attn.rotary_emb(v, pos)
        q, k = apply_rope(q, k, cos, sin)

        out = parallel_eq_kv_attention(
            q, k, v, k_star, v_star, attn.num_key_value_groups, attn.head_dim
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, attn.num_heads * attn.head_dim)
        h = residual + attn.o_proj(out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        return h

    def run_body(
        self,
        h: torch.Tensor,
        pos: torch.Tensor,
        kv_star: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        ckpt_mode: str = "none",
    ) -> torch.Tensor:
        if ckpt_mode == "loop":
            def _loop_fn(h_in: torch.Tensor) -> torch.Tensor:
                cur = h_in
                for i, layer in enumerate(self.base.layers):
                    ks, vs = (None, None) if kv_star is None else kv_star[i]
                    cur = self.run_layer(layer, cur, pos, ks, vs)
                return cur

            return checkpoint(_loop_fn, h, use_reentrant=False)

        for i, layer in enumerate(self.base.layers):
            ks, vs = (None, None) if kv_star is None else kv_star[i]
            if ckpt_mode == "layer":
                h = checkpoint(self.run_layer, layer, h, pos, ks, vs, use_reentrant=False)
            else:
                h = self.run_layer(layer, h, pos, ks, vs)
        return h

    @torch.no_grad()
    def extract_kv_star(
        self, z_eq: torch.Tensor, pos: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Extract exact 22-layer equilibrium (K*, V*) from z_eq."""
        h = z_eq
        kv_star: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.base.layers:
            residual = h
            hn = layer.input_layernorm(h)
            attn = layer.self_attn
            bsz, seqlen, _ = hn.shape
            q = attn.q_proj(hn).view(bsz, seqlen, attn.num_heads, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(hn).view(bsz, seqlen, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
            v = attn.v_proj(hn).view(bsz, seqlen, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
            cos, sin = attn.rotary_emb(v, pos)
            q, k = apply_rope(q, k, cos, sin)
            kv_star.append((k.detach(), v.detach()))

            kr = repeat_kv(k, attn.num_key_value_groups)
            vr = repeat_kv(v, attn.num_key_value_groups)
            out = F.scaled_dot_product_attention(q, kr, vr, is_causal=seqlen > 1)
            out = out.transpose(1, 2).contiguous().view(bsz, seqlen, attn.num_heads * attn.head_dim)
            h = residual + attn.o_proj(out)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return kv_star

    def deq_step(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        pos: torch.Tensor,
        kv_star: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        ckpt_mode: str = "none",
    ) -> torch.Tensor:
        f_out = self.run_body(z, pos, kv_star=kv_star, ckpt_mode=ckpt_mode)
        ux = self.u_proj(x.float()).to(f_out.dtype)
        cand = self.base.norm(f_out + ux)
        beta = torch.sigmoid(self.beta_logit).to(z.dtype).view(1, 1, -1)
        return (1.0 - beta) * z + beta * cand

    @torch.no_grad()
    def teacher_forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Frozen 2-loop stock/abliterated teacher (44-layer separate KV)."""
        prev = self.toggle["student"]
        self.toggle["student"] = False
        try:
            pos = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
            h = self.base.embed_tokens(input_ids)
            for _ in range(getattr(self.model.config, "num_loops", 2)):
                h = self.base.norm(self.run_body(h, pos, kv_star=None, ckpt_mode="none"))
            logits = self.model.lm_head(h)
        finally:
            self.toggle["student"] = prev
        return h, logits

    @torch.no_grad()
    def ar_step_token(
        self,
        tok_t: torch.Tensor,
        pos_val: int,
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
        K: int = 2,
    ) -> tuple[torch.Tensor, float]:
        """Single-token autoregressive DEQ step with a single 22-layer O(1)-in-K KV cache."""
        self.toggle["student"] = True
        bsz = tok_t.shape[0]
        device = tok_t.device
        pos = torch.full((bsz, 1), pos_val, device=device, dtype=torch.long)
        x = self.base.embed_tokens(tok_t)
        ux = self.u_proj(x.float()).to(x.dtype)
        beta = torch.sigmoid(self.beta_logit).to(x.dtype).view(1, 1, -1)

        z = x
        prev_z = None
        for loop_idx in range(K):
            commit = loop_idx == K - 1
            h = z
            for l_idx, layer in enumerate(self.base.layers):
                residual = h
                hn = layer.input_layernorm(h)
                attn = layer.self_attn
                q = attn.q_proj(hn).view(bsz, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
                k = attn.k_proj(hn).view(bsz, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
                v = attn.v_proj(hn).view(bsz, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
                cos, sin = attn.rotary_emb(v, pos)
                q, k = apply_rope(q, k, cos, sin)
                if l_idx in kv_cache:
                    pk, pv = kv_cache[l_idx]
                    ka = torch.cat([pk, k], dim=-2)
                    va = torch.cat([pv, v], dim=-2)
                else:
                    ka, va = k, v
                if commit:
                    kv_cache[l_idx] = (ka, va)
                kr = repeat_kv(ka, attn.num_key_value_groups)
                vr = repeat_kv(va, attn.num_key_value_groups)
                out = F.scaled_dot_product_attention(q, kr, vr, is_causal=False)
                out = out.transpose(1, 2).contiguous().view(bsz, 1, attn.num_heads * attn.head_dim)
                h = residual + attn.o_proj(out)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            prev_z = z
            z = (1.0 - beta) * z + beta * self.base.norm(h + ux)

        rel_diff = (
            ((z - prev_z).float().norm() / (z.float().norm() + 1e-8)).item()
            if prev_z is not None
            else 0.0
        )
        return z, rel_diff

    @torch.no_grad()
    def ar_forward(self, input_ids: torch.Tensor, K: int = 2) -> tuple[torch.Tensor, float]:
        """Exact sequential autoregressive forward with 22-layer O(1) KV cache."""
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        outs: list[torch.Tensor] = []
        diffs: list[float] = []
        for t in range(input_ids.shape[1]):
            z, d = self.ar_step_token(input_ids[:, t : t + 1], t, kv_cache, K=K)
            outs.append(z)
            diffs.append(d)
        return torch.cat(outs, dim=1), (sum(diffs) / len(diffs) if diffs else 0.0)

    @torch.no_grad()
    def ar_generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        K: int = 2,
        eos_ids: Optional[set[int]] = None,
    ) -> list[int]:
        """Greedy generation using the exact 22-layer O(1)-KV DEQ cache."""
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        z = None
        plen = prompt_ids.shape[1]
        for t in range(plen):
            z, _ = self.ar_step_token(prompt_ids[:, t : t + 1], t, kv_cache, K=K)
        gen: list[int] = []
        nxt = self.model.lm_head(z)[:, -1].argmax(-1, keepdim=True)
        for step in range(max_new_tokens):
            tok_id = nxt.item()
            if eos_ids and tok_id in eos_ids:
                break
            gen.append(tok_id)
            z, _ = self.ar_step_token(nxt, plen + step, kv_cache, K=K)
            nxt = self.model.lm_head(z)[:, -1].argmax(-1, keepdim=True)
        return gen

    def state_dict_deq(self) -> dict:
        return {
            "rank": self.rank,
            "alpha": self.alpha,
            "target_names": self.target_names,
            "u_proj": self.u_proj.state_dict(),
            "beta_logit": self.beta_logit.detach().cpu(),
            "lora": {
                k: {"A": m.A.detach().cpu(), "B": m.B.detach().cpu()}
                for k, m in self.lora_modules.items()
            },
        }

    def load_state_dict_deq(self, payload: dict) -> None:
        self.u_proj.load_state_dict(payload["u_proj"])
        self.beta_logit.data.copy_(payload["beta_logit"].to(self.beta_logit.device, self.beta_logit.dtype))
        lora_dict = payload.get("lora", {})
        for k, m in self.lora_modules.items():
            # Support both "L0.self_attn.q_proj" and legacy pilot "L0.q_proj" keys
            legacy_k = f"{k.split('.')[0]}.{k.split('.')[-1]}"
            src = lora_dict.get(k) or lora_dict.get(legacy_k)
            if src is None:
                raise KeyError(f"Missing LoRA weights for {k}")
            m.A.data.copy_(src["A"].to(m.A.device, m.A.dtype))
            m.B.data.copy_(src["B"].to(m.B.device, m.B.dtype))

    @torch.no_grad()
    def merge_lora_into_base(self) -> None:
        """Fold all LoRA adapters directly into base linear weights and unwrap."""
        for i, layer in enumerate(self.base.layers):
            for parent_name, parent in (("self_attn", layer.self_attn), ("mlp", layer.mlp)):
                for name in self.target_names:
                    key = f"L{i}.{parent_name}.{name}"
                    if key in self.lora_modules:
                        orig = self.lora_modules[key].merge_into_orig()
                        setattr(parent, name, orig)
        self.lora_modules.clear()
