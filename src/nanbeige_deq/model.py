"""Core DEQ wrapper (LoRA or Full-FT), init_proj, fast parallel eq-KV attention, and AR single-KV decode."""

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

    - If k_star is None: standard causal FlashAttention / SDPA.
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

    idx = torch.arange(seqlen, device=q.device)
    eye = (idx[:, None] == idx[None, :]).view(1, 1, seqlen, seqlen)
    upper = (idx[:, None] < idx[None, :]).view(1, 1, seqlen, seqlen)

    # Run QK^T in native dtype (bf16 Tensor Cores on GPU, fp32 on CPU tests), softmax in fp32
    scores = torch.matmul(q, ks.transpose(-2, -1)) * scale
    diag_scores = (q * kr).sum(dim=-1) * scale  # [B, H, L]
    scores = torch.where(eye, diag_scores.unsqueeze(-1), scores)
    scores = scores.masked_fill(upper, float("-inf"))

    w = F.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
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

        z_0 = x + init_proj(x)
        G_W(z, x; KV*) = (1 - beta) * z + beta * Norm(F_W(z; KV*) + U(x))

    Supports both:
      - mode="lora": toggleable LoRA adapters (base weights double as frozen teacher)
      - mode="full": full-weight FT of the 22 loop layers + RMSNorms (embed_tokens & lm_head
        stay frozen; pass a separate frozen `teacher_model` for KL distillation & L2-SP).
    """

    def __init__(
        self,
        model: nn.Module,
        rank: int = 64,
        alpha: Optional[float] = None,
        beta_init_logit: float = 1.4,
        target_names: Iterable[str] = DEFAULT_LORA_TARGETS,
        attach_lora: bool = True,
        mode: str = "lora",
        teacher_model: Optional[nn.Module] = None,
        use_init_proj: bool = True,
        kv_commit_loop: int = -1,
        kv_ema_alpha: float = 0.0,
        kv_split_layer: int = 0,
    ):
        super().__init__()
        self.model = model
        self.base = model.model
        self.mode = mode
        self.kv_commit_loop = int(kv_commit_loop)
        self.kv_ema_alpha = float(kv_ema_alpha)
        self.kv_split_layer = int(kv_split_layer)
        fix_rope_buffers(self.model)
        self.target_names = tuple(target_names)
        self.toggle = {"student": True}

        self.teacher_model = teacher_model
        if self.teacher_model is not None:
            fix_rope_buffers(self.teacher_model)
            for p in self.teacher_model.parameters():
                p.requires_grad_(False)
            self.teacher_model.eval()

        for p in self.model.parameters():
            p.requires_grad_(False)

        d = model.config.hidden_size
        device = next(self.model.parameters()).device
        self.hidden_size = d
        self.rank = rank if mode == "lora" else 0
        self.alpha = float(alpha if alpha is not None else max(1, rank) * 2.0)

        self.lora_modules: dict[str, LoRALinear] = {}
        if mode == "full":
            # Unfreeze the 22 loop layers + final norm; keep embed_tokens & lm_head frozen
            for p in self.base.layers.parameters():
                p.requires_grad_(True)
            for p in self.base.norm.parameters():
                p.requires_grad_(True)
        elif attach_lora and rank > 0:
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
        self.init_proj: Optional[nn.Linear] = None
        if use_init_proj:
            self.init_proj = nn.Linear(d, d, bias=False, device=device, dtype=torch.float32)
            nn.init.zeros_(self.init_proj.weight)
        self.beta_logit = nn.Parameter(torch.full((d,), beta_init_logit, device=device, dtype=torch.float32))

        self._eq_attn_fn = parallel_eq_kv_attention

    def compile_kernels(self) -> None:
        """Compile hot attention kernel with torch.compile (safe fallback if unavailable)."""
        try:
            self._eq_attn_fn = torch.compile(parallel_eq_kv_attention, dynamic=True)
            print("[compile] compiled parallel_eq_kv_attention", flush=True)
        except Exception as e:
            print(f"[compile] skipped ({e})", flush=True)

    def init_state(self, x: torch.Tensor) -> torch.Tensor:
        if self.init_proj is None:
            return x
        return x + self.init_proj(x.float()).to(x.dtype)

    def trainable_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        if self.mode == "full":
            params.extend(p for p in self.base.layers.parameters() if p.requires_grad)
            params.extend(p for p in self.base.norm.parameters() if p.requires_grad)
        else:
            for m in self.lora_modules.values():
                params.extend([m.A, m.B])
        params.append(self.u_proj.weight)
        if self.init_proj is not None:
            params.append(self.init_proj.weight)
        params.append(self.beta_logit)
        return params

    def l2sp_anchor_pairs(self) -> list[tuple[nn.Parameter, nn.Parameter]]:
        """Return (student_param, frozen_teacher_param) pairs for L2-SP regularization in full mode."""
        if self.mode != "full" or self.teacher_model is None:
            return []
        t_base = self.teacher_model.model
        pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
        for ps, pt in zip(self.base.layers.parameters(), t_base.layers.parameters()):
            if ps.requires_grad:
                pairs.append((ps, pt))
        for ps, pt in zip(self.base.norm.parameters(), t_base.norm.parameters()):
            if ps.requires_grad:
                pairs.append((ps, pt))
        return pairs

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

        if k_star is None:
            kr = repeat_kv(k, attn.num_key_value_groups)
            vr = repeat_kv(v, attn.num_key_value_groups)
            out = F.scaled_dot_product_attention(q, kr, vr, is_causal=seqlen > 1)
        else:
            out = self._eq_attn_fn(q, k, v, k_star, v_star, attn.num_key_value_groups, attn.head_dim)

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
        kv_star, _ = self._extract_kv_star_and_body(z_eq, pos)
        return kv_star

    @torch.no_grad()
    def _extract_kv_star_and_body(
        self, z_eq: torch.Tensor, pos: torch.Tensor
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        """Single 22-layer pass returning BOTH (kv_star, F_W(z_eq; kv_star))."""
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
        return kv_star, h

    @torch.no_grad()
    def extract_kv_star_and_step(
        self, z_in: torch.Tensor, x: torch.Tensor, pos: torch.Tensor
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        """Extract kv_star from z_in AND compute deq_step(z_in, x, pos, kv_star) in ONE pass."""
        kv_star, f_out = self._extract_kv_star_and_body(z_in, pos)
        ux = self.u_proj(x.float()).to(f_out.dtype)
        cand = self.base.norm(f_out + ux)
        beta = torch.sigmoid(self.beta_logit).to(z_in.dtype).view(1, 1, -1)
        z_next = (1.0 - beta) * z_in + beta * cand
        return kv_star, z_next

    @torch.no_grad()
    def step_and_extract_kv(
        self,
        z_in: torch.Tensor,
        x: torch.Tensor,
        pos: torch.Tensor,
        kv_star: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run one DEQ step attending to kv_star AND capture the exact (K, V) produced at each layer."""
        h = z_in
        kv_out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, layer in enumerate(self.base.layers):
            residual = h
            hn = layer.input_layernorm(h)
            attn = layer.self_attn
            bsz, seqlen, _ = hn.shape
            q = attn.q_proj(hn).view(bsz, seqlen, attn.num_heads, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(hn).view(bsz, seqlen, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
            v = attn.v_proj(hn).view(bsz, seqlen, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
            cos, sin = attn.rotary_emb(v, pos)
            q, k = apply_rope(q, k, cos, sin)
            kv_out.append((k.detach(), v.detach()))

            if kv_star is None:
                kr = repeat_kv(k, attn.num_key_value_groups)
                vr = repeat_kv(v, attn.num_key_value_groups)
                out = F.scaled_dot_product_attention(q, kr, vr, is_causal=seqlen > 1)
            else:
                ks, vs = kv_star[i]
                out = self._eq_attn_fn(q, k, v, ks, vs, attn.num_key_value_groups, attn.head_dim)
            out = out.transpose(1, 2).contiguous().view(bsz, seqlen, attn.num_heads * attn.head_dim)
            h = residual + attn.o_proj(out)
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        ux = self.u_proj(x.float()).to(h.dtype)
        cand = self.base.norm(h + ux)
        beta = torch.sigmoid(self.beta_logit).to(z_in.dtype).view(1, 1, -1)
        z_next = (1.0 - beta) * z_in + beta * cand
        return z_next, kv_out

    def deq_step_with_kv_align(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        pos: torch.Tensor,
        kv_star: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        kv_align_targets: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        kv_align_mask: Optional[torch.Tensor] = None,
        ckpt_mode: str = "none",
        kv_align_start_layer: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one DEQ step while accumulating normalized relative-L2 KV alignment on layers >= kv_align_start_layer."""
        if (
            kv_align_targets is None
            or kv_align_mask is None
            or kv_align_start_layer >= len(self.base.layers)
            or not bool(kv_align_mask.any().item())
        ):
            z_next = self.deq_step(z, x, pos, kv_star=kv_star, ckpt_mode=ckpt_mode)
            return z_next, z.new_zeros((), dtype=torch.float32)

        m_f = kv_align_mask.to(dtype=torch.float32)
        if m_f.ndim == 2:
            m_f = m_f[:, None, :, None]  # [B, 1, L, 1]
        n_aligned = max(1, len(self.base.layers) - max(0, kv_align_start_layer))

        def _layer_with_align(layer: nn.Module, i: int, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            residual = h_in
            hn = layer.input_layernorm(h_in)
            attn = layer.self_attn
            bsz, seqlen, _ = hn.shape
            q = attn.q_proj(hn).view(bsz, seqlen, attn.num_heads, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(hn).view(bsz, seqlen, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
            v = attn.v_proj(hn).view(bsz, seqlen, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
            cos, sin = attn.rotary_emb(v, pos)
            q, k = apply_rope(q, k, cos, sin)

            if i >= kv_align_start_layer:
                kt, vt = kv_align_targets[i]
                kf, vf = k.float(), v.float()
                ktf, vtf = kt.detach().float(), vt.detach().float()
                rk = ((kf - ktf).pow(2) * m_f).sum() / ((ktf.pow(2) * m_f).sum() + 1e-6)
                rv = ((vf - vtf).pow(2) * m_f).sum() / ((vtf.pow(2) * m_f).sum() + 1e-6)
                layer_align = 0.5 * (rk + rv)
            else:
                layer_align = h_in.new_zeros((), dtype=torch.float32)

            if kv_star is None:
                kr = repeat_kv(k, attn.num_key_value_groups)
                vr = repeat_kv(v, attn.num_key_value_groups)
                out = F.scaled_dot_product_attention(q, kr, vr, is_causal=seqlen > 1)
            else:
                ks, vs = kv_star[i]
                out = self._eq_attn_fn(q, k, v, ks, vs, attn.num_key_value_groups, attn.head_dim)
            out = out.transpose(1, 2).contiguous().view(bsz, seqlen, attn.num_heads * attn.head_dim)
            cur = residual + attn.o_proj(out)
            cur = cur + layer.mlp(layer.post_attention_layernorm(cur))
            return cur, layer_align

        def _body_with_align(h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            cur = h_in
            align_sum = h_in.new_zeros((), dtype=torch.float32)
            for i, layer in enumerate(self.base.layers):
                cur, la = _layer_with_align(layer, i, cur)
                align_sum = align_sum + la
            return cur, align_sum / n_aligned

        if ckpt_mode == "loop":
            f_out, l_align = checkpoint(_body_with_align, z, use_reentrant=False)
        elif ckpt_mode == "layer":
            cur = z
            align_sum = z.new_zeros((), dtype=torch.float32)
            for i, layer in enumerate(self.base.layers):
                cur, la = checkpoint(_layer_with_align, layer, i, cur, use_reentrant=False)
                align_sum = align_sum + la
            f_out, l_align = cur, align_sum / n_aligned
        else:
            f_out, l_align = _body_with_align(z)

        ux = self.u_proj(x.float()).to(f_out.dtype)
        cand = self.base.norm(f_out + ux)
        beta = torch.sigmoid(self.beta_logit).to(z.dtype).view(1, 1, -1)
        return (1.0 - beta) * z + beta * cand, l_align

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
        if self.teacher_model is not None:
            t_mod = self.teacher_model
            t_base = t_mod.model
            pos = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
            h = t_base.embed_tokens(input_ids)
            for _ in range(getattr(t_mod.config, "num_loops", 2)):
                for layer in t_base.layers:
                    h = self.run_layer(layer, h, pos, None, None)
                h = t_base.norm(h)
            logits = t_mod.lm_head(h)
            return h, logits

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

    def resolve_commit_loop(self, K: int) -> int:
        """Loop index (0-based) whose input KV is committed to the 22-layer O(1) cache.
        - kv_commit_loop < 0: legacy final-pass commit (loop_idx == K - 1).
        - kv_commit_loop == 1: locked pass-2 commit (KV(z_1)) for all K >= 2; loops >= 2 are read-only refinement.
        """
        if self.kv_commit_loop < 0:
            return K - 1
        return min(self.kv_commit_loop, K - 1)

    def resolve_layer_commit_loop(self, layer_idx: int, K: int) -> int:
        """Per-layer commit loop: shallow layers < kv_split_layer always commit KV(z_0) at loop 0."""
        if self.kv_split_layer > 0 and layer_idx < self.kv_split_layer:
            return 0
        return self.resolve_commit_loop(K)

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

        z = self.init_state(x)
        prev_z = None
        commit_idx = self.resolve_commit_loop(K)
        ema_a = self.kv_ema_alpha
        use_ema = ema_a > 0.0 and self.kv_commit_loop >= 0
        # Snapshot past tokens' KV (0..t-1) so post-commit refinement loops never duplicate token t!
        past_kv = dict(kv_cache)
        slot_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for loop_idx in range(K):
            h = z
            for l_idx, layer in enumerate(self.base.layers):
                l_commit = self.resolve_layer_commit_loop(l_idx, K)
                commit = loop_idx == l_commit
                residual = h
                hn = layer.input_layernorm(h)
                attn = layer.self_attn
                q = attn.q_proj(hn).view(bsz, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
                k = attn.k_proj(hn).view(bsz, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
                v = attn.v_proj(hn).view(bsz, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
                cos, sin = attn.rotary_emb(v, pos)
                q, k = apply_rope(q, k, cos, sin)
                if l_idx in past_kv:
                    pk, pv = past_kv[l_idx]
                    ka = torch.cat([pk, k], dim=-2)
                    va = torch.cat([pv, v], dim=-2)
                else:
                    ka, va = k, v
                if use_ema and l_idx >= self.kv_split_layer:
                    if commit:
                        slot_kv[l_idx] = (k, v)
                    elif loop_idx > l_commit:
                        sk, sv = slot_kv[l_idx]
                        slot_kv[l_idx] = (
                            ((1.0 - ema_a) * sk.float() + ema_a * k.float()).to(k.dtype),
                            ((1.0 - ema_a) * sv.float() + ema_a * v.float()).to(v.dtype),
                        )
                elif commit:
                    kv_cache[l_idx] = (ka, va)
                kr = repeat_kv(ka, attn.num_key_value_groups)
                vr = repeat_kv(va, attn.num_key_value_groups)
                out = F.scaled_dot_product_attention(q, kr, vr, is_causal=False)
                out = out.transpose(1, 2).contiguous().view(bsz, 1, attn.num_heads * attn.head_dim)
                h = residual + attn.o_proj(out)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            prev_z = z
            z = (1.0 - beta) * z + beta * self.base.norm(h + ux)

        if use_ema:
            for l_idx, (sk, sv) in slot_kv.items():
                if l_idx in past_kv:
                    pk, pv = past_kv[l_idx]
                    kv_cache[l_idx] = (torch.cat([pk, sk], dim=-2), torch.cat([pv, sv], dim=-2))
                else:
                    kv_cache[l_idx] = (sk, sv)

        rel_diff = (
            ((z - prev_z).float().norm() / (z.float().norm() + 1e-8)).item()
            if prev_z is not None
            else 0.0
        )
        return z, rel_diff

    @torch.no_grad()
    def ar_step_token_adaptive(
        self,
        tok_t: torch.Tensor,
        pos_val: int,
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
        K_max: int = 2,
        exit_conf: float = 0.85,
    ) -> tuple[torch.Tensor, int, float]:
        """
        Zero-router adaptive early-exit AR step (requires kv_commit_loop == 0):
          - Runs Loop 0 and commits KV(z_0) into kv_cache.
          - Checks intrinsic confidence max(softmax(lm_head(z_1))) >= exit_conf.
          - If confident, exits immediately at K=1 (2x fewer FLOPs, KV already committed!).
          - Otherwise continues loops 1..K_max-1 reading the committed KV(z_0).
        Returns (z_out, k_used, k1_conf).
        """
        self.toggle["student"] = True
        bsz = tok_t.shape[0]
        device = tok_t.device
        pos = torch.full((bsz, 1), pos_val, device=device, dtype=torch.long)
        x = self.base.embed_tokens(tok_t)
        ux = self.u_proj(x.float()).to(x.dtype)
        beta = torch.sigmoid(self.beta_logit).to(x.dtype).view(1, 1, -1)

        z = self.init_state(x)
        commit_idx = self.resolve_commit_loop(K_max)
        past_kv = dict(kv_cache)
        k1_conf = 0.0
        k_used = K_max

        for loop_idx in range(K_max):
            h = z
            loop0_kv: Optional[dict[int, tuple[torch.Tensor, torch.Tensor]]] = (
                {} if (loop_idx == 0 and commit_idx > 0 and K_max > 1 and exit_conf > 0.0) else None
            )
            for l_idx, layer in enumerate(self.base.layers):
                l_commit = self.resolve_layer_commit_loop(l_idx, K_max)
                commit = loop_idx == l_commit
                residual = h
                hn = layer.input_layernorm(h)
                attn = layer.self_attn
                q = attn.q_proj(hn).view(bsz, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
                k = attn.k_proj(hn).view(bsz, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
                v = attn.v_proj(hn).view(bsz, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
                cos, sin = attn.rotary_emb(v, pos)
                q, k = apply_rope(q, k, cos, sin)
                if l_idx in past_kv:
                    pk, pv = past_kv[l_idx]
                    ka = torch.cat([pk, k], dim=-2)
                    va = torch.cat([pv, v], dim=-2)
                else:
                    ka, va = k, v
                if commit:
                    kv_cache[l_idx] = (ka, va)
                elif loop0_kv is not None and l_commit > 0:
                    loop0_kv[l_idx] = (ka, va)
                kr = repeat_kv(ka, attn.num_key_value_groups)
                vr = repeat_kv(va, attn.num_key_value_groups)
                out = F.scaled_dot_product_attention(q, kr, vr, is_causal=False)
                out = out.transpose(1, 2).contiguous().view(bsz, 1, attn.num_heads * attn.head_dim)
                h = residual + attn.o_proj(out)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            z = (1.0 - beta) * z + beta * self.base.norm(h + ux)

            if loop_idx == 0 and K_max > 1 and exit_conf > 0.0 and self.kv_commit_loop in (0, 1):
                lg1 = self.model.lm_head(z).float()
                conf_t = F.softmax(lg1, dim=-1).max(dim=-1).values
                k1_conf = float(conf_t.min().item())
                if k1_conf >= exit_conf:
                    if loop0_kv is not None:
                        kv_cache.update(loop0_kv)
                    k_used = 1
                    break

        return z, k_used, k1_conf

    @torch.no_grad()
    def ar_forward_adaptive(
        self, input_ids: torch.Tensor, K_max: int = 2, exit_conf: float = 0.85
    ) -> tuple[torch.Tensor, float, float]:
        """Exact sequential AR forward with intrinsic confidence early exit. Returns (z, avg_k, k1_exit_rate)."""
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        outs: list[torch.Tensor] = []
        ks: list[int] = []
        for t in range(input_ids.shape[1]):
            z, ku, _ = self.ar_step_token_adaptive(
                input_ids[:, t : t + 1], t, kv_cache, K_max=K_max, exit_conf=exit_conf
            )
            outs.append(z)
            ks.append(ku)
        avg_k = sum(ks) / max(1, len(ks))
        exit_rate = sum(1 for k in ks if k == 1) / max(1, len(ks))
        return torch.cat(outs, dim=1), avg_k, exit_rate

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
        out: dict = {
            "mode": self.mode,
            "rank": self.rank,
            "alpha": self.alpha,
            "target_names": self.target_names,
            "kv_commit_loop": self.kv_commit_loop,
            "kv_ema_alpha": self.kv_ema_alpha,
            "kv_split_layer": self.kv_split_layer,
            "u_proj": self.u_proj.state_dict(),
            "init_proj": self.init_proj.state_dict() if self.init_proj is not None else None,
            "beta_logit": self.beta_logit.detach().cpu(),
        }
        if self.mode == "full":
            out["layers"] = {k: v.detach().cpu() for k, v in self.base.layers.state_dict().items()}
            out["norm"] = {k: v.detach().cpu() for k, v in self.base.norm.state_dict().items()}
        else:
            out["lora"] = {
                k: {"A": m.A.detach().cpu(), "B": m.B.detach().cpu()}
                for k, m in self.lora_modules.items()
            }
        return out

    def load_state_dict_deq(self, payload: dict, restore_kv_commit: bool = True) -> None:
        if restore_kv_commit and "kv_commit_loop" in payload:
            self.kv_commit_loop = int(payload["kv_commit_loop"])
        if restore_kv_commit and "kv_ema_alpha" in payload:
            self.kv_ema_alpha = float(payload["kv_ema_alpha"])
        if restore_kv_commit and "kv_split_layer" in payload:
            self.kv_split_layer = int(payload["kv_split_layer"])
        self.u_proj.load_state_dict(payload["u_proj"])
        if self.init_proj is not None and payload.get("init_proj") is not None:
            self.init_proj.load_state_dict(payload["init_proj"])
        self.beta_logit.data.copy_(payload["beta_logit"].to(self.beta_logit.device, self.beta_logit.dtype))

        if payload.get("mode") == "full" or self.mode == "full":
            if "layers" in payload:
                self.base.layers.load_state_dict(payload["layers"])
            if "norm" in payload:
                self.base.norm.load_state_dict(payload["norm"])
            return

        lora_dict = payload.get("lora", {})
        for k, m in self.lora_modules.items():
            legacy_k = f"{k.split('.')[0]}.{k.split('.')[-1]}"
            src = lora_dict.get(k) or lora_dict.get(legacy_k)
            if src is None:
                raise KeyError(f"Missing LoRA weights for {k}")
            m.A.data.copy_(src["A"].to(m.A.device, m.A.dtype))
            m.B.data.copy_(src["B"].to(m.B.device, m.B.dtype))

    @torch.no_grad()
    def merge_lora_into_base(self) -> None:
        """Fold all LoRA adapters directly into base linear weights and unwrap (no-op in full mode)."""
        if self.mode == "full":
            return
        for i, layer in enumerate(self.base.layers):
            for parent_name, parent in (("self_attn", layer.self_attn), ("mlp", layer.mlp)):
                for name in self.target_names:
                    key = f"L{i}.{parent_name}.{name}"
                    if key in self.lora_modules:
                        orig = self.lora_modules[key].merge_into_orig()
                        setattr(parent, name, orig)
        self.lora_modules.clear()
