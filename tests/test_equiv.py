"""Unit tests verifying parallel equilibrium-KV attention == sequential AR single-KV decode & LoRA merging."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from nanbeige_deq.losses import (
    SpringLossConfig,
    chunked_gated_k1_loss,
    chunked_jsd_kl_loss,
    compute_spring_losses,
    empirical_lipschitz,
)
from nanbeige_deq.model import DEQWrapper


class TinyRoPE(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        freqs = torch.einsum("bi,j->bij", position_ids.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


class TinyAttn(nn.Module):
    def __init__(self, d: int, n_heads: int, n_kv: int):
        super().__init__()
        self.num_heads = n_heads
        self.num_key_value_heads = n_kv
        self.num_key_value_groups = n_heads // n_kv
        self.head_dim = d // n_heads
        self.q_proj = nn.Linear(d, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d, bias=False)
        self.rotary_emb = TinyRoPE(self.head_dim)


class TinyMLP(nn.Module):
    def __init__(self, d: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyLayer(nn.Module):
    def __init__(self, d: int, n_heads: int, n_kv: int, inter: int):
        super().__init__()
        self.input_layernorm = TinyRMSNorm(d)
        self.post_attention_layernorm = TinyRMSNorm(d)
        self.self_attn = TinyAttn(d, n_heads, n_kv)
        self.mlp = TinyMLP(d, inter)


class TinyNanbeige(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32, n_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d, num_hidden_layers=n_layers, num_loops=2)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d)
        self.model.layers = nn.ModuleList([TinyLayer(d, n_heads=4, n_kv=2, inter=48) for _ in range(n_layers)])
        self.model.norm = TinyRMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)


def test_parallel_eq_kv_matches_sequential_ar():
    """
    When past tokens' cached K*, V* match the fixed-point equilibrium kv_star,
    one parallel step deq_step(z_in, x, pos, kv_star) must match sequential AR
    single-KV attention to machine precision!
    """
    torch.manual_seed(0)
    m = TinyNanbeige()
    w = DEQWrapper(m, rank=4)
    # Give non-zero LoRA & U so everything is exercised
    for lm in w.lora_modules.values():
        nn.init.normal_(lm.B, std=0.05)
    nn.init.normal_(w.u_proj.weight, std=0.05)

    ids = torch.randint(0, 64, (1, 10))
    pos = torch.arange(10).unsqueeze(0)

    # Run sequential AR at K=2 to get exact sequential outputs and committed equilibrium K*, V*
    ar_out, _ = w.ar_forward(ids, K=2)

    # Extract exact K*, V* from the committed AR input states (at equilibrium z_in == ar_out):
    # Specifically test: for a given z_star, parallel_eq_kv(z_curr, kv_star) == token-by-token
    # where each token i sees kv_star[:i] + its own current (k_i, v_i).
    z_star = torch.randn(1, 10, 32)
    z_curr = torch.randn(1, 10, 32)
    x = w.base.embed_tokens(ids)
    kv_star = w.extract_kv_star(z_star, pos)

    par = w.deq_step(z_curr, x, pos, kv_star=kv_star)

    # Compute exact token-by-token reference attending to kv_star[l][:, :, :t] + self_kv(t)
    seq_outs = []
    ux = w.u_proj(x)
    beta = torch.sigmoid(w.beta_logit).view(1, 1, -1)
    for t in range(10):
        h = z_curr[:, t : t + 1]
        pos_t = torch.tensor([[t]])
        for l_idx, layer in enumerate(w.base.layers):
            res = h
            hn = layer.input_layernorm(h)
            attn = layer.self_attn
            q = attn.q_proj(hn).view(1, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(hn).view(1, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
            v = attn.v_proj(hn).view(1, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
            cos, sin = attn.rotary_emb(v, pos_t)
            from nanbeige_deq.model import apply_rope, repeat_kv
            q, k = apply_rope(q, k, cos, sin)
            if t > 0:
                pk, pv = kv_star[l_idx][0][:, :, :t], kv_star[l_idx][1][:, :, :t]
                ka, va = torch.cat([pk, k], dim=-2), torch.cat([pv, v], dim=-2)
            else:
                ka, va = k, v
            out = torch.nn.functional.scaled_dot_product_attention(
                q, repeat_kv(ka, attn.num_key_value_groups), repeat_kv(va, attn.num_key_value_groups), is_causal=False
            )
            h = res + attn.o_proj(out.transpose(1, 2).contiguous().view(1, 1, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        z_t = (1.0 - beta) * z_curr[:, t : t + 1] + beta * w.base.norm(h + ux[:, t : t + 1])
        seq_outs.append(z_t)
    seq = torch.cat(seq_outs, dim=1)

    max_diff = (par - seq).abs().max().item()
    assert max_diff < 1e-5, f"parallel vs sequential eq-KV mismatch: {max_diff}"
    assert ar_out.shape == (1, 10, 32)


def test_lora_merge_exact_and_losses_backprop():
    torch.manual_seed(1)
    m = TinyNanbeige()
    w = DEQWrapper(m, rank=4)
    for lm in w.lora_modules.values():
        nn.init.normal_(lm.B, std=0.05)

    ids = torch.randint(0, 64, (2, 8))
    loss, metrics = compute_spring_losses(w, ids, SpringLossConfig(ckpt_mode="none"))
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in w.trainable_parameters())
    assert metrics["spring"] >= 0.0

    lip = empirical_lipschitz(w, ids[:1], n_dirs=2)
    assert lip >= 0.0

    with torch.no_grad():
        before, _ = w.ar_forward(ids[:1], K=2)
        w.merge_lora_into_base()
        after, _ = w.ar_forward(ids[:1], K=2)
    assert (before - after).abs().max().item() < 1e-5


def test_full_ft_init_proj_merged_extract_and_hinge_spring():
    """Verify full-FT mode, init_proj, 1-pass extract_kv_star_and_step, hinge spring, and L2-SP pairs."""
    import copy

    torch.manual_seed(2)
    student = TinyNanbeige()
    teacher = copy.deepcopy(student)
    w = DEQWrapper(student, mode="full", teacher_model=teacher, use_init_proj=True)
    nn.init.normal_(w.u_proj.weight, std=0.05)
    nn.init.normal_(w.init_proj.weight, std=0.05)

    # 1. Verify extract_kv_star_and_step matches separate extract_kv_star + deq_step bit-for-bit
    ids = torch.randint(0, 64, (2, 10))
    pos = torch.arange(10).unsqueeze(0).expand(2, -1)
    x = w.base.embed_tokens(ids)
    z_in = torch.randn(2, 10, 32)
    with torch.no_grad():
        kv1 = w.extract_kv_star(z_in, pos)
        z1 = w.deq_step(z_in, x, pos, kv_star=kv1)
        kv2, z2 = w.extract_kv_star_and_step(z_in, x, pos)
    assert (z1 - z2).abs().max().item() < 1e-5
    for (k1, v1), (k2, v2) in zip(kv1, kv2):
        assert (k1 - k2).abs().max().item() < 1e-6
        assert (v1 - v2).abs().max().item() < 1e-6

    # 2. Verify full-FT backprop hits layers, norm, u_proj, init_proj, beta_logit, while embed & lm_head stay frozen
    cfg = SpringLossConfig(
        ckpt_mode="none", spring_target_lip=0.65, spring_min_lip=0.45, spring_bridge_prob=1.0,
        reg_frac=0.5, kl_chunk_tokens=4, w_k1_kl=0.15, w_k2_aux=0.25, w_z12=0.05, k_choices=(3,),
    )
    loss, metrics = compute_spring_losses(w, ids, cfg, ar_kv_prob=1.0)
    loss.backward()
    assert metrics["kl1"] > 0.0

    assert w.base.embed_tokens.weight.grad is None
    assert w.model.lm_head.weight.grad is None
    assert w.u_proj.weight.grad is not None and w.u_proj.weight.grad.abs().sum() > 0
    assert w.init_proj.weight.grad is not None and w.init_proj.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in w.base.layers.parameters())
    assert metrics["spring_ratio"] >= 0.0

    # 3. Verify L2-SP anchor pairs match trainable layer/norm params and state_dict round-trip
    pairs = w.l2sp_anchor_pairs()
    assert len(pairs) > 0
    sd = w.state_dict_deq()
    assert sd["mode"] == "full" and sd["init_proj"] is not None
    w2 = DEQWrapper(copy.deepcopy(teacher), mode="full", teacher_model=teacher, use_init_proj=True)
    w2.load_state_dict_deq(sd)
    with torch.no_grad():
        a1, _ = w.ar_forward(ids[:1], K=3)
        a2, _ = w2.ar_forward(ids[:1], K=3)
    assert (a1 - a2).abs().max().item() < 1e-5


def test_locked_kv_commit_loop_1_exact_equivalence_and_dynamic_k():
    """
    With kv_commit_loop=1:
      1. Sequential AR at K=2, K=3, K=4 and per-token dynamic K∈{2,4} all commit the EXACT same KV(z_1) cache!
      2. Parallel deq_step using strict_lower(KV(z_1)) + diag(K_k, V_k) matches sequential ar_forward(K=3,4) bit-for-bit!
    """
    torch.manual_seed(7)
    m = TinyNanbeige()
    w = DEQWrapper(m, mode="full", use_init_proj=True, kv_commit_loop=1)
    nn.init.normal_(w.u_proj.weight, std=0.05)
    nn.init.normal_(w.init_proj.weight, std=0.05)

    ids = torch.randint(0, 64, (1, 8))
    pos = torch.arange(8).unsqueeze(0)
    x = w.base.embed_tokens(ids)

    with torch.no_grad():
        # Sequential AR with K=2, K=3, K=4, and dynamic K (alternating 2 and 4 per token)
        caches = {}
        outs = {}
        for tag, k_seq in [("K2", [2] * 8), ("K3", [3] * 8), ("K4", [4] * 8), ("dyn", [2, 4, 2, 4, 2, 4, 2, 4])]:
            kv_c: dict = {}
            zs = []
            for t, kt in enumerate(k_seq):
                zt, _ = w.ar_step_token(ids[:, t : t + 1], t, kv_c, K=kt)
                zs.append(zt)
            caches[tag] = kv_c
            outs[tag] = torch.cat(zs, dim=1)

        # 1. Every single KV cache across K=2, K=3, K=4, and dynamic K must match to machine precision!
        for tag in ("K3", "K4", "dyn"):
            for l_idx in caches["K2"]:
                k_ref, v_ref = caches["K2"][l_idx]
                k_cur, v_cur = caches[tag][l_idx]
                assert (k_ref - k_cur).abs().max().item() < 1e-6, f"{tag} K mismatch at layer {l_idx}"
                assert (v_ref - v_cur).abs().max().item() < 1e-6, f"{tag} V mismatch at layer {l_idx}"

        # Dynamic K output must match K=2 on even positions and K=4 on odd positions!
        assert (outs["dyn"][:, 0::2] - outs["K2"][:, 0::2]).abs().max().item() < 1e-6
        assert (outs["dyn"][:, 1::2] - outs["K4"][:, 1::2]).abs().max().item() < 1e-6

        # 2. Parallel unroll under kv_star = caches["K2"] (i.e. exact KV(z_1)) matches sequential AR for K=2,3,4!
        kv_star = [caches["K2"][l] for l in range(len(w.base.layers))]
        z = w.init_state(x)
        for k in range(1, 5):
            z = w.deq_step(z, x, pos, kv_star=kv_star)
            if k in (2, 3, 4):
                diff = (z - outs[f"K{k}"]).abs().max().item()
                assert diff < 1e-5, f"Parallel vs sequential AR mismatch at K={k}: {diff}"


def test_kv_commit_loop_roundtrip_and_chunked_jsd():
    """Verify kv_commit_loop checkpoint round-trip, override, and forward/JSD/reverse KL with response masks."""
    import copy

    torch.manual_seed(9)
    s = TinyNanbeige()
    t = copy.deepcopy(s)
    w = DEQWrapper(s, mode="full", teacher_model=t, use_init_proj=True, kv_commit_loop=1)
    sd = w.state_dict_deq()
    assert sd["kv_commit_loop"] == 1

    w_auto = DEQWrapper(copy.deepcopy(t), mode="full", teacher_model=t, use_init_proj=True, kv_commit_loop=-1)
    w_auto.load_state_dict_deq(sd, restore_kv_commit=True)
    assert w_auto.kv_commit_loop == 1

    w_ovr = DEQWrapper(copy.deepcopy(t), mode="full", teacher_model=t, use_init_proj=True, kv_commit_loop=-1)
    w_ovr.load_state_dict_deq(sd, restore_kv_commit=False)
    assert w_ovr.kv_commit_loop == -1

    # Verify compute_spring_losses with kv_commit_loop=1 and ar_kv_refine_steps=1 runs cleanly
    ids = torch.randint(0, 64, (2, 8))
    cfg = SpringLossConfig(ckpt_mode="none", k_choices=(3,), ar_kv_refine_steps=1, kl_chunk_tokens=4)
    loss, m = compute_spring_losses(w, ids, cfg, ar_kv_prob=1.0)
    loss.backward()
    assert loss.item() > 0.0 and m["kl"] >= 0.0

    # Verify chunked_jsd_kl_loss across forward (0.0), symmetric JSD (0.5), reverse (1.0), and masked tokens
    z_s = torch.randn(2, 8, 32, requires_grad=True)
    lg_t = torch.randn(2, 8, 64)
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[:, 4:] = True
    for beta in (0.0, 0.5, 1.0):
        l_val = chunked_jsd_kl_loss(w.model.lm_head, z_s, lg_t, chunk_tokens=3, jsd_beta=beta, mask=mask)
        assert l_val.item() >= 0.0
        l_val.backward()
        assert z_s.grad is not None and z_s.grad[:, :4].abs().sum().item() == 0.0
        assert z_s.grad[:, 4:].abs().sum().item() > 0.0
        z_s.grad = None


def test_kv_commit_loop_0_exact_equivalence_and_adaptive_early_exit():
    """
    With kv_commit_loop=0 (KV(z_0) committed on Loop 0):
      1. Sequential AR across K=1, K=2, K=3, K=4, and dynamic per-token K∈{1,2,3,4} share the EXACT same KV(z_0)!
      2. Parallel training (k=0 causal kv_star=None, k>=1 kv_star=KV(z_0)) matches sequential AR bit-for-bit (<1e-5)!
      3. Adaptive zero-router early exit (ar_forward_adaptive) exits cleanly at K=1 without corrupting KV cache!
      4. Confidence-gated K=1 loss supervises easy tokens + anti-overconfidence hinge on hard tokens!
    """
    import copy

    torch.manual_seed(11)
    s = TinyNanbeige()
    t = copy.deepcopy(s)
    w = DEQWrapper(s, mode="full", teacher_model=t, use_init_proj=True, kv_commit_loop=0)
    nn.init.normal_(w.u_proj.weight, std=0.05)
    nn.init.normal_(w.init_proj.weight, std=0.05)

    ids = torch.randint(0, 64, (1, 8))
    pos = torch.arange(8).unsqueeze(0)
    x = w.base.embed_tokens(ids)

    with torch.no_grad():
        caches = {}
        outs = {}
        for tag, k_seq in [
            ("K1", [1] * 8),
            ("K2", [2] * 8),
            ("K3", [3] * 8),
            ("K4", [4] * 8),
            ("dyn", [1, 2, 1, 3, 2, 1, 4, 2]),
        ]:
            kv_c: dict = {}
            zs = []
            for idx_t, kt in enumerate(k_seq):
                zt, _ = w.ar_step_token(ids[:, idx_t : idx_t + 1], idx_t, kv_c, K=kt)
                zs.append(zt)
            caches[tag] = kv_c
            outs[tag] = torch.cat(zs, dim=1)

        # 1. Exact KV identity across K=1, 2, 3, 4 and dynamic early-exit mix!
        for tag in ("K2", "K3", "K4", "dyn"):
            for l_idx in caches["K1"]:
                k_ref, v_ref = caches["K1"][l_idx]
                k_cur, v_cur = caches[tag][l_idx]
                assert (k_ref - k_cur).abs().max().item() < 1e-6, f"{tag} K mismatch at layer {l_idx}"
                assert (v_ref - v_cur).abs().max().item() < 1e-6, f"{tag} V mismatch at layer {l_idx}"

        # Dynamic K output matches K=1/2/3/4 on each respective token position!
        for idx_t, kt in enumerate([1, 2, 1, 3, 2, 1, 4, 2]):
            assert (outs["dyn"][:, idx_t] - outs[f"K{kt}"][:, idx_t]).abs().max().item() < 1e-6

        # 2. Exact parallel vs sequential AR match for K=1, 2, 3, 4!
        z0 = w.init_state(x)
        kv0 = w.extract_kv_star(z0, pos)
        z = z0
        for k in range(1, 5):
            z = w.deq_step(z, x, pos, kv_star=None if k == 1 else kv0)
            diff = (z - outs[f"K{k}"]).abs().max().item()
            assert diff < 1e-5, f"kv_commit_loop=0 parallel vs AR mismatch at K={k}: {diff}"

        # 3. Adaptive early exit: exit_conf=0.01 exits 100% at K=1 (exact K1 match), exit_conf=0.9999 runs 100% K=2
        z_ad1, avg_k1, er1 = w.ar_forward_adaptive(ids, K_max=2, exit_conf=0.001)
        assert avg_k1 == 1.0 and er1 == 1.0 and (z_ad1 - outs["K1"]).abs().max().item() < 1e-6
        z_ad2, avg_k2, er2 = w.ar_forward_adaptive(ids, K_max=2, exit_conf=0.9999)
        assert avg_k2 == 2.0 and er2 == 0.0 and (z_ad2 - outs["K2"]).abs().max().item() < 1e-6

    # 4. Confidence-gated K=1 loss + full compute_spring_losses backprop with kv_commit_loop=0
    cfg = SpringLossConfig(
        ckpt_mode="none",
        k_choices=(2, 3),
        w_k1_kl=0.25,
        k1_conf_thresh=0.05,
        k1_hard_cap=0.55,
        w_k1_hard_cap=0.5,
        kl_chunk_tokens=4,
    )
    loss, m = compute_spring_losses(w, ids, cfg, ar_kv_prob=1.0)
    loss.backward()
    assert loss.item() > 0.0 and m["kl1"] > 0.0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in w.trainable_parameters())

    # Verify hard-token hinge produces zero gradient when student max_p <= hard_cap
    z_flat = torch.zeros(1, 4, 32, requires_grad=True)
    lg_t_hard = torch.zeros(1, 4, 64)  # uniform teacher (max_p = 1/64 < 0.85 -> all hard)
    lk_zero, efrac = chunked_gated_k1_loss(w.model.lm_head, z_flat, lg_t_hard, conf_thresh=0.85, hard_cap=0.55)
    assert efrac == 0.0 and lk_zero.item() == 0.0


def test_mixed_commit_early_exit_exact_equivalence():
    """
    With kv_commit_loop=1 + mixed-commit adaptive early exit:
      - Easy tokens exit at K=1 and commit KV(z_0)
      - Hard tokens run K=2 (or K=3) and commit deep KV(z_1)
      1. Sequential AR mixed-commit KV matches parallel kv_mixed = where(easy, KV(z_0), KV(z_1)) to <1e-5!
      2. Mixed-commit ar_step_token_adaptive runs cleanly and compute_spring_losses(mixed_kv_commit=True) backprops cleanly!
    """
    import copy

    torch.manual_seed(13)
    s = TinyNanbeige()
    t = copy.deepcopy(s)
    w = DEQWrapper(s, mode="full", teacher_model=t, use_init_proj=True, kv_commit_loop=1)
    nn.init.normal_(w.u_proj.weight, std=0.05)
    nn.init.normal_(w.init_proj.weight, std=0.05)

    ids = torch.randint(0, 64, (1, 8))
    pos = torch.arange(8).unsqueeze(0)
    x = w.base.embed_tokens(ids)

    with torch.no_grad():
        # Run sequential AR with per-token mixed depth: K=1 on easy tokens (commits KV(z_0)), K=2 on hard (commits KV(z_1))
        k_seq = [1, 2, 1, 2, 2, 1, 2, 1]
        kv_c: dict = {}
        zs_seq = []
        for idx_t, kt in enumerate(k_seq):
            zt, _ = w.ar_step_token(ids[:, idx_t : idx_t + 1], idx_t, kv_c, K=kt)
            zs_seq.append(zt)
        out_seq = torch.cat(zs_seq, dim=1)

        # Parallel unroll under exact kv_mixed (= kv_c) matches every K=1 and K=2 position to <1e-5!
        kv_mixed = [kv_c[l] for l in range(len(w.base.layers))]
        z0 = w.init_state(x)
        z1 = w.deq_step(z0, x, pos, kv_star=kv_mixed)
        z2 = w.deq_step(z1, x, pos, kv_star=kv_mixed)
        for idx_t, kt in enumerate(k_seq):
            ref = z1[:, idx_t] if kt == 1 else z2[:, idx_t]
            diff = (ref - out_seq[:, idx_t]).abs().max().item()
            assert diff < 1e-5, f"mixed-commit parallel vs AR mismatch at t={idx_t} (K={kt}): {diff}"

        # Adaptive early exit with kv_commit_loop=1 commits KV(z_0) when exiting at K=1 and KV(z_1) when running K=2
        z_ad1, ak1, er1 = w.ar_forward_adaptive(ids, K_max=2, exit_conf=0.001)
        z_k1, _ = w.ar_forward(ids, K=1)
        assert ak1 == 1.0 and er1 == 1.0 and (z_ad1 - z_k1).abs().max().item() < 1e-6

        z_ad2, ak2, er2 = w.ar_forward_adaptive(ids, K_max=2, exit_conf=0.9999)
        z_k2, _ = w.ar_forward(ids, K=2)
        assert ak2 == 2.0 and er2 == 0.0 and (z_ad2 - z_k2).abs().max().item() < 1e-6

    cfg = SpringLossConfig(
        ckpt_mode="none",
        k_choices=(2, 3),
        w_k1_kl=0.25,
        k1_conf_thresh=0.05,
        k1_hard_cap=0.60,
        w_k1_hard_cap=0.5,
        mixed_kv_commit=True,
        kl_chunk_tokens=4,
    )
    loss, m = compute_spring_losses(w, ids, cfg, ar_kv_prob=1.0)
    loss.backward()
    assert loss.item() > 0.0 and m["kl1"] > 0.0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in w.trainable_parameters())


def test_v10_aligned_mixed_commit_student_mask_and_kv_align():
    """
    Verify v10 unified-subspace mixed-commit primitives:
      1. step_and_extract_kv matches exact ar_step_token Loop-0/Loop-1 KVs to <1e-5 across all layers.
      2. deq_step_with_kv_align matches deq_step bit-for-bit under ckpt_mode='none' and 'loop', with finite >0 alignment loss.
      3. compute_spring_losses with mixed_kv_prob=0.5, random tau, student mask, and w_kv_align=0.15 backprops cleanly.
    """
    import copy

    torch.manual_seed(19)
    s = TinyNanbeige()
    t = copy.deepcopy(s)
    w = DEQWrapper(s, mode="full", teacher_model=t, use_init_proj=True, kv_commit_loop=1)
    nn.init.normal_(w.u_proj.weight, std=0.05)
    nn.init.normal_(w.init_proj.weight, std=0.05)

    ids = torch.randint(0, 64, (2, 8))
    pos = torch.arange(8).unsqueeze(0).expand(2, -1)
    x = w.base.embed_tokens(ids)
    z0 = w.init_state(x)

    with torch.no_grad():
        # Verify step_and_extract_kv matches sequential ar_step_token under mixed kv_c on stream 0
        k_seq = [1, 2, 1, 2, 2, 1, 2, 1]
        kv_c: dict = {}
        for idx_t, kt in enumerate(k_seq):
            w.ar_step_token(ids[:1, idx_t : idx_t + 1], idx_t, kv_c, K=kt)
        kv_mixed = [kv_c[l] for l in range(len(w.base.layers))]

        z1_p, kv_l0 = w.step_and_extract_kv(z0[:1], x[:1], pos[:1], kv_star=kv_mixed)
        _, kv_l1 = w.step_and_extract_kv(z1_p, x[:1], pos[:1], kv_star=kv_mixed)
        for l_idx in range(len(w.base.layers)):
            for idx_t, kt in enumerate(k_seq):
                ref_k, ref_v = kv_mixed[l_idx][0][:, :, idx_t], kv_mixed[l_idx][1][:, :, idx_t]
                got_k = kv_l0[l_idx][0][:, :, idx_t] if kt == 1 else kv_l1[l_idx][0][:, :, idx_t]
                got_v = kv_l0[l_idx][1][:, :, idx_t] if kt == 1 else kv_l1[l_idx][1][:, :, idx_t]
                assert (ref_k - got_k).abs().max().item() < 1e-5
                assert (ref_v - got_v).abs().max().item() < 1e-5

        # Verify deq_step_with_kv_align matches deq_step bit-for-bit in both none and loop ckpt modes
        mask = torch.tensor([[True, False, True, False, True, True, False, True]])
        z_ref = w.deq_step(z0[:1], x[:1], pos[:1], kv_star=kv_mixed)
        z_a1, la1 = w.deq_step_with_kv_align(z0[:1], x[:1], pos[:1], kv_star=kv_mixed, kv_align_targets=kv_l1, kv_align_mask=mask, ckpt_mode="none")
        z_a2, la2 = w.deq_step_with_kv_align(z0[:1], x[:1], pos[:1], kv_star=kv_mixed, kv_align_targets=kv_l1, kv_align_mask=mask, ckpt_mode="loop")
        assert (z_ref - z_a1).abs().max().item() < 1e-5
        assert (z_ref - z_a2).abs().max().item() < 1e-5
        assert abs(la1.item() - la2.item()) < 1e-5 and la1.item() > 0.0

    # End-to-end compute_spring_losses with v10 flags (both mixed_kv_prob=1.0 and 0.0 paths)
    for p_mix in (1.0, 0.0):
        for p in w.trainable_parameters():
            p.grad = None
        cfg = SpringLossConfig(
            ckpt_mode="loop",
            k_choices=(2, 3),
            w_k1_kl=0.25,
            k1_conf_thresh=0.02,
            k1_hard_cap=0.60,
            w_k1_hard_cap=0.5,
            mixed_kv_commit=True,
            mixed_kv_prob=p_mix,
            mixed_tau_min=0.01,
            mixed_tau_max=0.05,
            mixed_use_student_mask=True,
            w_kv_align=0.15,
            kl_chunk_tokens=4,
        )
        loss, m = compute_spring_losses(w, ids, cfg, ar_kv_prob=1.0)
        loss.backward()
        assert loss.item() > 0.0 and m["kv_align"] > 0.0
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in w.trainable_parameters())


def test_v11_continuous_ema_kv_and_monotonic_refinement():
    """
    Verify v11 continuous damped KV commit (kv_ema_alpha>0) + monotonic contrastive refinement (w_mono>0):
      1. Sequential AR with kv_ema_alpha=0.35 matches exact parallel unroll (under committed kv_ema) to <1e-5 for K=2, 3, 4!
      2. Batched ar_step_token_batch matches single-stream ar_step_token to <1e-5 with kv_ema_alpha=0.35.
      3. kv_ema_alpha round-trips via state_dict_deq / load_state_dict_deq.
      4. compute_spring_losses with w_mono=0.5, spring_anchor_kmax=True, k_choices=(3,)/(4,) backprops cleanly with mono>=0.
    """
    import copy, sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from bench_card import ar_step_token_batch

    torch.manual_seed(23)
    s = TinyNanbeige()
    t = copy.deepcopy(s)
    w = DEQWrapper(s, mode="full", teacher_model=t, use_init_proj=True, kv_commit_loop=1, kv_ema_alpha=0.35)
    nn.init.normal_(w.u_proj.weight, std=0.05)
    nn.init.normal_(w.init_proj.weight, std=0.05)

    ids = torch.randint(0, 64, (2, 8))
    pos = torch.arange(8).unsqueeze(0)
    x = w.base.embed_tokens(ids[:1])

    with torch.no_grad():
        for K in (2, 3, 4):
            kv_c: dict = {}
            zs_seq = []
            for idx_t in range(8):
                zt, _ = w.ar_step_token(ids[:1, idx_t : idx_t + 1], idx_t, kv_c, K=K)
                zs_seq.append(zt)
            out_seq = torch.cat(zs_seq, dim=1)

            # Exact parallel unroll using committed EMA KV cache must match sequential AR to <1e-5!
            kv_par = [kv_c[l] for l in range(len(w.base.layers))]
            z = w.init_state(x)
            for _ in range(K):
                z = w.deq_step(z, x, pos, kv_star=kv_par)
            diff = (z - out_seq).abs().max().item()
            assert diff < 1e-5, f"continuous EMA KV parallel vs AR mismatch at K={K}: {diff}"

            # Batched ar_step_token_batch must also match single-stream ar_step_token to <1e-5!
            kv_b: dict = {}
            zs_b = []
            valid = torch.ones((1, 8), dtype=torch.bool)
            for idx_t in range(8):
                zb = ar_step_token_batch(
                    w, ids[:1, idx_t : idx_t + 1], torch.tensor([[idx_t]]), valid[:, : idx_t + 1], kv_b, K=K
                )
                zs_b.append(zb)
            diff_b = (torch.cat(zs_b, dim=1) - out_seq).abs().max().item()
            assert diff_b < 1e-5, f"batched vs single continuous EMA KV mismatch at K={K}: {diff_b}"

        # Round-trip kv_ema_alpha through state_dict_deq
        sd = w.state_dict_deq()
        assert abs(sd["kv_ema_alpha"] - 0.35) < 1e-6
        w2 = DEQWrapper(copy.deepcopy(t), mode="full", teacher_model=t, use_init_proj=True)
        w2.load_state_dict_deq(sd)
        assert abs(w2.kv_ema_alpha - 0.35) < 1e-6

    for kc in ((2,), (3,), (4,)):
        for p in w.trainable_parameters():
            p.grad = None
        cfg = SpringLossConfig(
            ckpt_mode="loop",
            k_choices=kc,
            w_k2_aux=0.30,
            w_mono=0.50,
            mono_margin=0.15,
            spring_anchor_kmax=True,
            kl_chunk_tokens=4,
        )
        loss, m = compute_spring_losses(w, ids, cfg, ar_kv_prob=1.0)
        loss.backward()
        assert loss.item() > 0.0 and m["mono"] >= 0.0
        if kc[0] >= 3:
            assert m["mono"] > 0.0
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in w.trainable_parameters())


def test_layer_split_early_exit_exact_equiv_and_align():
    """
    Verify layer-split early exit (kv_commit_loop=1, kv_split_layer=2 on 4 layers):
      1. Shallow layers 0,1 ALWAYS commit Loop-0 KV(z_0) across K=2,3,4 and adaptive K∈{1,2}.
      2. Deep layers 2,3 commit KV(z_1) on K>=2 and match parallel deq_step bit-for-bit (<1e-5).
      3. Batched ar_step_token_batch matches single-stream ar_step_token (<1e-5).
      4. deq_step_with_kv_align(..., kv_align_start_layer=2) ignores shallow layers 0,1 completely.
      5. compute_spring_losses backprops cleanly with mixed+split+mono+kv_align and round-trips state_dict.
    """
    import copy
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from bench_card import ar_step_token_batch

    torch.manual_seed(31)
    s = TinyNanbeige(n_layers=4)
    t = copy.deepcopy(s)
    w = DEQWrapper(s, mode="full", teacher_model=t, use_init_proj=True, kv_commit_loop=1, kv_split_layer=2)
    nn.init.normal_(w.u_proj.weight, std=0.05)
    nn.init.normal_(w.init_proj.weight, std=0.05)

    ids = torch.randint(0, 64, (2, 8))
    pos = torch.arange(8).unsqueeze(0)
    x = w.base.embed_tokens(ids[:1])

    with torch.no_grad():
        caches = {}
        outs = {}
        for K in (2, 3, 4):
            kv_c: dict = {}
            zs = []
            for idx_t in range(8):
                zt, _ = w.ar_step_token(ids[:1, idx_t : idx_t + 1], idx_t, kv_c, K=K)
                zs.append(zt)
            caches[K] = kv_c
            outs[K] = torch.cat(zs, dim=1)

            # Batched AR must match single-stream AR bit-for-bit
            kv_b: dict = {}
            zs_b = []
            valid = torch.ones((1, 8), dtype=torch.bool)
            for idx_t in range(8):
                zb = ar_step_token_batch(
                    w, ids[:1, idx_t : idx_t + 1], torch.tensor([[idx_t]]), valid[:, : idx_t + 1], kv_b, K=K
                )
                zs_b.append(zb)
            assert (torch.cat(zs_b, dim=1) - outs[K]).abs().max().item() < 1e-5

        # K=2,3,4 must commit the EXACT same split KV cache on all 4 layers
        for K in (3, 4):
            for l_idx in range(4):
                assert (caches[K][l_idx][0] - caches[2][l_idx][0]).abs().max().item() < 1e-6
                assert (caches[K][l_idx][1] - caches[2][l_idx][1]).abs().max().item() < 1e-6

        # Shallow layers 0,1 must equal exact Loop-0 KV(z_0) from causal pass on z_0!
        kv_z0 = w.extract_kv_star(w.init_state(x), pos)
        for l_idx in (0, 1):
            assert (caches[2][l_idx][0] - kv_z0[l_idx][0]).abs().max().item() < 1e-5
            assert (caches[2][l_idx][1] - kv_z0[l_idx][1]).abs().max().item() < 1e-5
        # Deep layers 2,3 must differ from Loop-0 KV(z_0) (they committed KV(z_1)!)
        assert (caches[2][2][0] - kv_z0[2][0]).abs().max().item() > 1e-3

        # Parallel unroll with committed split KV must match sequential AR for K=2,3,4 (<1e-5)!
        kv_par = [caches[2][l_idx] for l_idx in range(4)]
        for K in (2, 3, 4):
            z = w.init_state(x)
            for _ in range(K):
                z = w.deq_step(z, x, pos, kv_star=kv_par)
            assert (z - outs[K]).abs().max().item() < 1e-5, f"split parallel vs AR mismatch at K={K}"

        # Adaptive forward: shallow layers 0,1 ALWAYS match KV(z_0) even with mixed K=1/K=2 exits!
        kv_ad: dict = {}
        for idx_t in range(8):
            w.ar_step_token_adaptive(ids[:1, idx_t : idx_t + 1], idx_t, kv_ad, K_max=2, exit_conf=0.02)
        for l_idx in (0, 1):
            assert (kv_ad[l_idx][0] - kv_z0[l_idx][0]).abs().max().item() < 1e-5
            assert (kv_ad[l_idx][1] - kv_z0[l_idx][1]).abs().max().item() < 1e-5

        # kv_align with start_layer=2 must be 100% invariant to shallow layers 0,1 targets!
        mask = torch.ones((1, 8), dtype=torch.bool)
        z_in = w.init_state(x)
        _, a_base = w.deq_step_with_kv_align(
            z_in, x, pos, kv_star=kv_par, kv_align_targets=kv_par, kv_align_mask=mask, kv_align_start_layer=2
        )
        kv_pert_shallow = [(k + 50.0, v - 50.0) if i < 2 else (k, v) for i, (k, v) in enumerate(kv_par)]
        _, a_shallow = w.deq_step_with_kv_align(
            z_in, x, pos, kv_star=kv_par, kv_align_targets=kv_pert_shallow, kv_align_mask=mask, kv_align_start_layer=2
        )
        assert abs(a_base.item() - a_shallow.item()) < 1e-6, "shallow layers leaked into kv_align!"
        kv_pert_deep = [(k + 50.0, v - 50.0) if i >= 2 else (k, v) for i, (k, v) in enumerate(kv_par)]
        _, a_deep = w.deq_step_with_kv_align(
            z_in, x, pos, kv_star=kv_par, kv_align_targets=kv_pert_deep, kv_align_mask=mask, kv_align_start_layer=2
        )
        assert abs(a_deep.item() - a_base.item()) > 0.1

        # State-dict round-trip
        sd = w.state_dict_deq()
        assert sd["kv_split_layer"] == 2
        w2 = DEQWrapper(copy.deepcopy(t), mode="full", teacher_model=t, use_init_proj=True)
        w2.load_state_dict_deq(sd)
        assert w2.kv_split_layer == 2

    # Training backprop check with mixed + split + mono + kv_align
    for p in w.trainable_parameters():
        p.grad = None
    cfg = SpringLossConfig(
        ckpt_mode="loop",
        k_choices=(3,),
        w_k1_kl=0.25,
        k1_conf_thresh=0.01,
        mixed_kv_commit=True,
        mixed_kv_prob=1.0,
        mixed_use_student_mask=True,
        w_kv_align=0.05,
        w_mono=0.50,
        mono_margin=0.15,
        spring_anchor_kmax=True,
        kl_chunk_tokens=4,
    )
    loss, m = compute_spring_losses(w, ids, cfg, ar_kv_prob=1.0)
    loss.backward()
    assert loss.item() > 0.0 and m["kv_align"] > 0.0 and m["mono"] >= 0.0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in w.trainable_parameters())
