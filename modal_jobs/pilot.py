import modal

app = modal.App("nanbeige-deq-spring")
vol = modal.Volume.from_name("nanbeige-abl", create_if_missing=True)
MODEL = "Nanbeige/Nanbeige4.3-3B"

img = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "cmake", "build-essential")
    .pip_install(
        "torch", "transformers==4.51.1", "huggingface_hub<1.0", "accelerate", "datasets",
        "sentencepiece", "protobuf", "numpy", "tqdm",
    )
    .env({"HF_HOME": "/vol/hf"})
)


@app.function(gpu="A100-40GB", image=img, volumes={"/vol": vol}, timeout=3600)
def train_pilot(steps: int = 300, lr: float = 2e-4, rank: int = 32):
    import math, random, time
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(42)
    random.seed(42)
    t0 = time.time()

    path = snapshot_download(MODEL)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    for p in model.parameters():
        p.requires_grad_(False)
    base = model.model
    d = model.config.hidden_size
    n_phys = len(base.layers)
    print(f"loaded {MODEL}: {n_phys} phys layers, d={d}", flush=True)

    # ---- LoRA wrapper with global teacher/student toggle ----
    state = {"student": True}

    class LoRALinear(nn.Module):
        def __init__(self, orig: nn.Linear, r: int, alpha: float):
            super().__init__()
            self.orig = orig
            self.scale = alpha / r
            self.A = nn.Parameter(torch.empty(r, orig.in_features, device="cuda", dtype=torch.float32))
            self.B = nn.Parameter(torch.zeros(orig.out_features, r, device="cuda", dtype=torch.float32))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

        def forward(self, x):
            y = self.orig(x)
            if not state["student"]:
                return y
            dx = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
            return y + dx.to(y.dtype)

    target_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    lora_params = []
    for layer in base.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name in target_names:
                if hasattr(parent, name):
                    wrapped = LoRALinear(getattr(parent, name), r=rank, alpha=rank * 2.0)
                    setattr(parent, name, wrapped)
                    lora_params.extend([wrapped.A, wrapped.B])

    # ---- DEQ Input Injection U(x) + Per-Channel Damping beta ----
    u_proj = nn.Linear(d, d, bias=False, device="cuda", dtype=torch.float32)
    nn.init.zeros_(u_proj.weight)
    beta_logit = nn.Parameter(torch.full((d,), 1.4, device="cuda", dtype=torch.float32))  # sigmoid(1.4) ~ 0.80

    all_trainable = lora_params + [u_proj.weight, beta_logit]
    n_train_params = sum(p.numel() for p in all_trainable)
    print(f"trainable params: {n_train_params/1e6:.2f}M (LoRA r={rank} + U + beta)", flush=True)

    # ---- Exact RoPE helper from model's own module ----
    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def apply_rope(q, k, cos, sin):
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)

    def repeat_kv(x, n_rep):
        if n_rep == 1:
            return x
        b, h, s, hd = x.shape
        return x[:, :, None, :, :].expand(b, h, n_rep, s, hd).reshape(b, h * n_rep, s, hd)

    # ---- Layer forward with EXACT parallel DEQ single-KV attention (strict_lower(K*,V*) + diag(K,V)) ----
    def run_layer_deq(layer, h, pos, k_star, v_star):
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
            # Standard causal SDPA
            kr = repeat_kv(k, attn.num_key_value_groups)
            vr = repeat_kv(v, attn.num_key_value_groups)
            out = F.scaled_dot_product_attention(q, kr, vr, is_causal=seqlen > 1)
        else:
            # Exact parallel equivalent of autoregressive DEQ equilibrium KV cache:
            # token i attends to K*_j, V*_j for j < i, and to K_i, V_i for j == i!
            ks = repeat_kv(k_star, attn.num_key_value_groups)
            vs = repeat_kv(v_star, attn.num_key_value_groups)
            kr = repeat_kv(k, attn.num_key_value_groups)
            vr = repeat_kv(v, attn.num_key_value_groups)
            scale = attn.head_dim ** -0.5

            scores = torch.matmul(q.float(), ks.float().transpose(-2, -1)) * scale
            idx = torch.arange(seqlen, device=h.device)
            diag_scores = (q.float() * kr.float()).sum(dim=-1) * scale  # [B, H, L]
            # Replace diagonal without in-place autograd issue
            eye = torch.eye(seqlen, device=h.device, dtype=torch.bool).view(1, 1, seqlen, seqlen)
            scores = torch.where(eye, diag_scores.unsqueeze(-1).expand_as(scores), scores)
            upper = torch.triu(torch.ones(seqlen, seqlen, device=h.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(upper.view(1, 1, seqlen, seqlen), float("-inf"))

            w = F.softmax(scores, dim=-1).to(v.dtype)
            w_diag = w[:, :, idx, idx]  # [B, H, L]
            w_off = w.masked_fill(eye, 0.0)
            out = torch.matmul(w_off, vs) + w_diag.unsqueeze(-1) * vr

        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, attn.num_heads * attn.head_dim)
        h = residual + attn.o_proj(out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        return h

    def run_body(h, pos, kv_star=None, use_ckpt=False):
        for i, layer in enumerate(base.layers):
            ks, vs = (None, None) if kv_star is None else kv_star[i]
            if use_ckpt:
                h = checkpoint(run_layer_deq, layer, h, pos, ks, vs, use_reentrant=False)
            else:
                h = run_layer_deq(layer, h, pos, ks, vs)
        return h

    @torch.no_grad()
    def extract_kv_star(z_eq, pos):
        """Extract exact 22-layer equilibrium KV from z_eq (matches AR DEQ commit)."""
        h = z_eq
        kv_star = []
        for layer in base.layers:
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

    def deq_step(z, x, pos, kv_star=None, use_ckpt=False):
        """Non-accumulative damped DEQ equilibrium map: z_{k+1} = (1-beta)*z + beta*Norm(F(z; KV*) + U(x))."""
        f_out = run_body(z, pos, kv_star=kv_star, use_ckpt=use_ckpt)
        ux = u_proj(x.float()).to(f_out.dtype)
        cand = base.norm(f_out + ux)
        beta = torch.sigmoid(beta_logit).to(z.dtype).view(1, 1, -1)
        return (1.0 - beta) * z + beta * cand

    @torch.no_grad()
    def teacher_forward(input_ids):
        state["student"] = False
        pos = torch.arange(input_ids.shape[1], device="cuda").unsqueeze(0)
        h = base.embed_tokens(input_ids)
        for _ in range(2):
            h = base.norm(run_body(h, pos, kv_star=None, use_ckpt=False))
        logits = model.lm_head(h)
        state["student"] = True
        return h, logits

    # ---- True sequential AR DEQ decode (22-layer single KV cache!) ----
    @torch.no_grad()
    def ar_deq_eval(input_ids, K=2):
        state["student"] = True
        bsz, seqlen = input_ids.shape
        kv_cache = {}  # layer_idx -> (K, V)
        beta = torch.sigmoid(beta_logit).to(torch.bfloat16).view(1, 1, -1)
        outs = []
        res_last = []
        for t in range(seqlen):
            tok_t = input_ids[:, t:t + 1]
            pos = torch.tensor([[t]], device="cuda")
            x = base.embed_tokens(tok_t)
            ux = u_proj(x.float()).to(x.dtype)
            z = x
            prev = None
            for loop_idx in range(K):
                commit = (loop_idx == K - 1)
                h = z
                for l_idx, layer in enumerate(base.layers):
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
                prev = z
                z = (1.0 - beta) * z + beta * base.norm(h + ux)
            if prev is not None:
                res_last.append(((z - prev).float().norm() / (z.float().norm() + 1e-8)).item())
            outs.append(z)
        return torch.cat(outs, dim=1), (sum(res_last) / len(res_last) if res_last else 0.0)

    # ---- Prepare Data: 50% WikiText-2 train + 50% harmless_alpaca chat, Eval on WikiText-2 test ----
    wt_tr = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    wt_te = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    alp = load_dataset("mlabonne/harmless_alpaca", split="train")

    tr_text = "\n".join(x["text"] for x in wt_tr if x["text"].strip())
    tr_ids = tok(tr_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    wt_chunks = [tr_ids[i:i + 256] for i in range(0, len(tr_ids) - 256, 256)]

    alp_chunks = []
    buf = []
    for x in list(alp)[:3000]:
        s = tok.apply_chat_template(
            [{"role": "user", "content": x["text"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        buf.extend(tok(s, add_special_tokens=False).input_ids)
        while len(buf) >= 256:
            alp_chunks.append(torch.tensor(buf[:256], dtype=torch.long))
            buf = buf[256:]

    te_text = "\n".join(x["text"] for x in wt_te if x["text"].strip())
    te_ids = tok(te_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    val_chunks = [te_ids[i:i + 256].unsqueeze(0).to("cuda") for i in range(0, 256 * 12, 256)]
    ar_val_chunks = [c[:, :128] for c in val_chunks[:4]]
    print(f"data ready: wt_tr={len(wt_chunks)}, alp={len(alp_chunks)}, val={len(val_chunks)}", flush=True)

    # Quick eval helper (parallel equilibrium KV at K=2, 3, 4)
    @torch.no_grad()
    def quick_eval(tag):
        state["student"] = True
        ppls = {k: [] for k in (1, 2, 3, 4)}
        diffs = {k: [] for k in (2, 3, 4)}
        for ch in val_chunks[:6]:
            pos = torch.arange(ch.shape[1], device="cuda").unsqueeze(0)
            x = base.embed_tokens(ch)
            # Get equilibrium KV from 2-step rollout
            z_e = x
            for _ in range(2):
                z_e = deq_step(z_e, x, pos, kv_star=None, use_ckpt=False)
            kv_star = extract_kv_star(z_e, pos)
            # Now iterate K=1..4 against kv_star
            z = x
            for k in range(1, 5):
                z_new = deq_step(z, x, pos, kv_star=kv_star, use_ckpt=False)
                if k >= 2:
                    diffs[k].append(((z_new - z).float().norm(dim=-1) / (z_new.float().norm(dim=-1) + 1e-8)).mean().item())
                z = z_new
                lg = model.lm_head(z).float()
                ppls[k].append(F.cross_entropy(lg[0, :-1], ch[0, 1:]).item())
        s = " | ".join(
            f"K={k}: PPL={math.exp(sum(ppls[k])/len(ppls[k])):7.1f}" + (f" (d={sum(diffs[k])/len(diffs[k]):.3f})" if k >= 2 else "")
            for k in (1, 2, 3, 4)
        )
        print(f"[{tag}] beta={torch.sigmoid(beta_logit).mean().item():.3f} | {s}", flush=True)

    quick_eval("STEP 0")

    # ---- Training Loop: Teacher KL + Hidden Anchor + Zero-Drift + PUDDINGS Restoring Spring Basin ----
    opt = torch.optim.AdamW(all_trainable, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    grad_accum = 2
    bs = 4

    def sample_batch():
        items = []
        for _ in range(bs):
            pool = wt_chunks if random.random() < 0.65 else alp_chunks
            items.append(random.choice(pool))
        return torch.stack(items, dim=0).to("cuda")

    for step in range(1, steps + 1):
        opt.zero_grad()
        acc_kl = acc_drift = acc_spring = 0.0

        for _ in range(grad_accum):
            ids = sample_batch()
            pos = torch.arange(ids.shape[1], device="cuda").unsqueeze(0).expand(ids.shape[0], -1)

            # 1. Frozen 2-loop 44-KV teacher
            z_T, logits_T = teacher_forward(ids)
            p_T = F.softmax(logits_T.float(), dim=-1)

            # 2. Student equilibrium KV extraction (no_grad)
            state["student"] = True
            with torch.no_grad():
                x_det = base.embed_tokens(ids)
                z_eq = x_det
                for _ in range(2):
                    z_eq = deq_step(z_eq, x_det, pos, kv_star=None, use_ckpt=False)
                # One refinement step against its own kv_star so kv_star is self-consistent
                kv_star = extract_kv_star(z_eq, pos)
                z_eq = deq_step(z_eq, x_det, pos, kv_star=kv_star, use_ckpt=False)
                kv_star = extract_kv_star(z_eq, pos)

            # 3. Randomized unrolling K in {2, 3} with EXACT equilibrium single-KV
            x = base.embed_tokens(ids)
            K_roll = random.choice([2, 3])
            z = x
            z_k2 = None
            for k in range(K_roll):
                z = deq_step(z, x, pos, kv_star=kv_star, use_ckpt=True)
                if k == 1:
                    z_k2 = z

            # Teacher KL distillation (on final z_K, and lightly on z_2 when K=3)
            log_pK = F.log_softmax(model.lm_head(z).float(), dim=-1)
            l_kl = F.kl_div(log_pK, p_T, reduction="batchmean") / ids.shape[1]
            if K_roll == 3 and z_k2 is not None:
                log_p2 = F.log_softmax(model.lm_head(z_k2).float(), dim=-1)
                l_kl = 0.7 * l_kl + 0.3 * (F.kl_div(log_p2, p_T, reduction="batchmean") / ids.shape[1])

            # Gentle hidden anchor to teacher equilibrium
            l_hid = F.mse_loss(z.float(), z_T.float())

            # 4. PUDDINGS Zero-Velocity Attractor (l_target_drift) + Contractive Restoring Spring Basin (l_spring)!
            # Target equilibrium z_star = detached student z_K (pulls itself to a strict fixed point!)
            z_star = z.detach()
            z_drift_next = deq_step(z_star, x, pos, kv_star=kv_star, use_ckpt=True)
            l_drift = F.mse_loss(z_drift_next.float(), z_star.float())

            # Contractive Restoring Spring: shake z_star with isotropic noise, demand 1 step pulls it back!
            sigma = 0.20 * z_star.float().std(dim=-1, keepdim=True).clamp(min=1e-3)
            eps = torch.randn_like(z_star.float()) * sigma
            z_pert = (z_star.float() + eps).to(z_star.dtype)
            z_restored = deq_step(z_pert, x, pos, kv_star=kv_star, use_ckpt=True)
            l_spring = F.mse_loss(z_restored.float(), z_star.float())

            loss = (l_kl + 0.2 * l_hid + 1.0 * l_drift + 2.0 * l_spring) / grad_accum
            loss.backward()

            acc_kl += l_kl.item() / grad_accum
            acc_drift += l_drift.item() / grad_accum
            acc_spring += l_spring.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        sched.step()

        if step % 25 == 0 or step == 1:
            print(f"step {step:3d}/{steps} ({time.time()-t0:5.0f}s) | kl={acc_kl:.4f} drift={acc_drift:.4f} spring={acc_spring:.4f} lr={sched.get_last_lr()[0]:.1e}", flush=True)
        if step % 75 == 0 or step == steps:
            quick_eval(f"STEP {step}")

    # ---- Final True Autoregressive Single-KV Evaluation (22-layer O(1) KV!) ----
    print("\n=== FINAL TRUE AR DEQ SINGLE-KV EVAL (22-layer KV, 4x128 WikiText-2) ===", flush=True)
    for K in (1, 2, 3, 4, 6):
        nlls, kls, agrees, ress = [], [], [], []
        for ch in ar_val_chunks:
            _, lg_T = teacher_forward(ch)
            p_T = F.softmax(lg_T[0, :-1].float(), dim=-1)
            top_T = lg_T[0, :-1].argmax(-1)
            h_out, res = ar_deq_eval(ch, K=K)
            lg = model.lm_head(h_out).float()
            nlls.append(F.cross_entropy(lg[0, :-1], ch[0, 1:]).item())
            kls.append(F.kl_div(F.log_softmax(lg[0, :-1], dim=-1), p_T, reduction="batchmean").item())
            agrees.append((lg[0, :-1].argmax(-1) == top_T).float().mean().item())
            ress.append(res)
        mn = sum(nlls) / len(nlls)
        print(
            f"  AR deq_kv K={K}: NLL={mn:.4f}  PPL={math.exp(mn):7.2f}  "
            f"KL(T||S)={sum(kls)/len(kls):.4f}  top1_agree={100*sum(agrees)/len(agrees):5.1f}%  "
            f"last_rel_diff={sum(ress)/len(ress):.4f}",
            flush=True,
        )

    # ---- Local contraction ratio check at z* (spectral radius proxy) ----
    with torch.no_grad():
        ch = val_chunks[0]
        pos = torch.arange(ch.shape[1], device="cuda").unsqueeze(0)
        x = base.embed_tokens(ch)
        z = x
        for _ in range(2):
            z = deq_step(z, x, pos, kv_star=None)
        kv_star = extract_kv_star(z, pos)
        for _ in range(2):
            z = deq_step(z, x, pos, kv_star=kv_star)
        ratios = []
        for _ in range(5):
            v = torch.randn_like(z.float())
            v = v / v.norm() * 0.1 * z.float().norm()
            z1 = deq_step((z.float() + v).to(z.dtype), x, pos, kv_star=kv_star)
            z0 = deq_step(z, x, pos, kv_star=kv_star)
            ratios.append(((z1 - z0).float().norm() / v.norm()).item())
        print(f"empirical local Lipschitz / contraction ratio ||G(z*+v)-G(z*)||/||v|| = {sum(ratios)/len(ratios):.4f} (<1 = contractive!)", flush=True)

    # ---- Greedy generations using TRUE AR 22-layer DEQ single-KV at K=2, 3, 4 ----
    print("\n=== FINAL AR 22-LAYER DEQ GENERATIONS (no-think) ===", flush=True)
    prompts = [
        "Explain Bayes' theorem in two short sentences.",
        "Write a short Python function to check if a number is prime.",
    ]
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    beta = torch.sigmoid(beta_logit).to(torch.bfloat16).view(1, 1, -1)

    for ptxt in prompts:
        s = tok.apply_chat_template(
            [{"role": "user", "content": ptxt}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        pids = tok(s, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
        print(f"\nPROMPT: {ptxt}", flush=True)
        for K in (2, 3, 4):
            kv_cache = {}
            with torch.no_grad():
                for t in range(pids.shape[1]):
                    pos = torch.tensor([[t]], device="cuda")
                    x = base.embed_tokens(pids[:, t:t + 1])
                    ux = u_proj(x.float()).to(x.dtype)
                    z = x
                    for loop_idx in range(K):
                        commit = (loop_idx == K - 1)
                        h = z
                        for l_idx, layer in enumerate(base.layers):
                            res = h
                            hn = layer.input_layernorm(h)
                            attn = layer.self_attn
                            q = attn.q_proj(hn).view(1, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
                            k = attn.k_proj(hn).view(1, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
                            v = attn.v_proj(hn).view(1, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
                            cos, sin = attn.rotary_emb(v, pos)
                            q, k = apply_rope(q, k, cos, sin)
                            ka, va = (torch.cat([kv_cache[l_idx][0], k], -2), torch.cat([kv_cache[l_idx][1], v], -2)) if l_idx in kv_cache else (k, v)
                            if commit:
                                kv_cache[l_idx] = (ka, va)
                            out = F.scaled_dot_product_attention(q, repeat_kv(ka, attn.num_key_value_groups), repeat_kv(va, attn.num_key_value_groups), is_causal=False)
                            h = res + attn.o_proj(out.transpose(1, 2).contiguous().view(1, 1, -1))
                            h = h + layer.mlp(layer.post_attention_layernorm(h))
                        z = (1.0 - beta) * z + beta * base.norm(h + ux)
                gen = []
                nxt = model.lm_head(z)[:, -1].argmax(-1, keepdim=True)
                for step_g in range(55):
                    if nxt.item() in eos:
                        break
                    gen.append(nxt.item())
                    pos = torch.tensor([[pids.shape[1] + step_g]], device="cuda")
                    x = base.embed_tokens(nxt)
                    ux = u_proj(x.float()).to(x.dtype)
                    z = x
                    for loop_idx in range(K):
                        commit = (loop_idx == K - 1)
                        h = z
                        for l_idx, layer in enumerate(base.layers):
                            res = h
                            hn = layer.input_layernorm(h)
                            attn = layer.self_attn
                            q = attn.q_proj(hn).view(1, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
                            k = attn.k_proj(hn).view(1, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
                            v = attn.v_proj(hn).view(1, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
                            cos, sin = attn.rotary_emb(v, pos)
                            q, k = apply_rope(q, k, cos, sin)
                            ka, va = torch.cat([kv_cache[l_idx][0], k], -2), torch.cat([kv_cache[l_idx][1], v], -2)
                            if commit:
                                kv_cache[l_idx] = (ka, va)
                            out = F.scaled_dot_product_attention(q, repeat_kv(ka, attn.num_key_value_groups), repeat_kv(va, attn.num_key_value_groups), is_causal=False)
                            h = res + attn.o_proj(out.transpose(1, 2).contiguous().view(1, 1, -1))
                            h = h + layer.mlp(layer.post_attention_layernorm(h))
                        z = (1.0 - beta) * z + beta * base.norm(h + ux)
                    nxt = model.lm_head(z)[:, -1].argmax(-1, keepdim=True)
            print(f"  [AR deq_kv K={K}] {tok.decode(gen, skip_special_tokens=True).replace(chr(10), ' ')[:240]}", flush=True)

    # Save pilot checkpoint to volume
    ckpt = {
        "u_proj": u_proj.state_dict(),
        "beta_logit": beta_logit.detach().cpu(),
        "lora": {f"L{i}.{n}": {"A": getattr(p, n).A.detach().cpu(), "B": getattr(p, n).B.detach().cpu()}
                 for i, layer in enumerate(base.layers) for p in (layer.self_attn, layer.mlp)
                 for n in target_names if hasattr(p, n)},
    }
    torch.save(ckpt, "/vol/out/deq_spring_pilot.pt")
    vol.commit()
    print(f"\nSAVED /vol/out/deq_spring_pilot.pt (total time {time.time()-t0:.0f}s)", flush=True)


@app.local_entrypoint()
def main(steps: int = 300, lr: float = 2e-4, rank: int = 32):
    train_pilot.remote(steps=steps, lr=lr, rank=rank)
