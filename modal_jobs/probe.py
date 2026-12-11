import modal

app = modal.App("nanbeige-deq-probe")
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


class CustomKV:
    """Minimal Cache duck-type implementing .update(k, v, layer_idx, cache_kwargs)."""
    def __init__(self, mode="none"):
        self.mode = mode  # "none", "reuse0", "deq", "stock_ar"
        self.store = {}   # key -> (K, V)
        self.loop_idx = 0
        self.commit = True

    def update(self, k, v, layer_idx, cache_kwargs=None):
        if self.mode == "none":
            return k, v
        if self.mode == "reuse0":
            if self.loop_idx == 0:
                self.store[layer_idx] = (k, v)
                return k, v
            return self.store[layer_idx]
        if self.mode == "stock_ar":
            key = (self.loop_idx, layer_idx)
            if key in self.store:
                pk, pv = self.store[key]
                k = __import__("torch").cat([pk, k], dim=-2)
                v = __import__("torch").cat([pv, v], dim=-2)
            self.store[key] = (k, v)
            return k, v
        if self.mode == "deq":
            import torch
            if layer_idx in self.store:
                pk, pv = self.store[layer_idx]
                ko = torch.cat([pk, k], dim=-2)
                vo = torch.cat([pv, v], dim=-2)
            else:
                ko, vo = k, v
            if self.commit:
                self.store[layer_idx] = (ko, vo)
            return ko, vo
        raise ValueError(self.mode)


@app.function(gpu="A10G", image=img, volumes={"/vol": vol}, timeout=1200)
def probe():
    import math, torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = snapshot_download(MODEL)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    base = model.model
    n_phys = len(base.layers)
    print(f"loaded {MODEL}: {n_phys} phys layers, num_loops={model.config.num_loops}, skip_loop_final_norm={model.config.skip_loop_final_norm}", flush=True)

    # Grab 16 non-empty WikiText-2 test chunks of 256 tokens
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(x["text"] for x in ds if x["text"].strip())
    all_ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    chunks = [all_ids[i:i + 256].unsqueeze(0).to("cuda") for i in range(0, 256 * 12, 256)]
    print(f"eval chunks: {len(chunks)} x 256 tokens", flush=True)

    @torch.no_grad()
    def run_parallel_loops(input_ids, max_k=4, kv_mode="none"):
        """Returns list of hidden states [h0, h1, ..., h_max_k] where h0 = embed."""
        bsz, seqlen = input_ids.shape
        pos = torch.arange(seqlen, device="cuda").unsqueeze(0)
        h = base.embed_tokens(input_ids)
        hs = [h]
        kv = CustomKV(kv_mode)
        for loop_idx in range(max_k):
            kv.loop_idx = loop_idx
            for layer in base.layers:
                h = layer(h, attention_mask=None, position_ids=pos, past_key_value=kv, use_cache=False)[0]
            if not getattr(model.config, "skip_loop_final_norm", False):
                h = base.norm(h)
            hs.append(h)
        return hs

    @torch.no_grad()
    def run_ar_decode(input_ids, K=2, kv_mode="deq"):
        """Exact token-by-token autoregressive forward with CustomKV ('stock_ar' or 'deq')."""
        bsz, seqlen = input_ids.shape
        kv = CustomKV(kv_mode)
        outs = []
        for t in range(seqlen):
            tok_t = input_ids[:, t:t + 1]
            pos = torch.tensor([[t]], device="cuda")
            h = base.embed_tokens(tok_t)
            for loop_idx in range(K):
                kv.loop_idx = loop_idx
                kv.commit = (loop_idx == K - 1)
                for layer in base.layers:
                    h = layer(h, attention_mask=None, position_ids=pos, past_key_value=kv, use_cache=False)[0]
                if not getattr(model.config, "skip_loop_final_norm", False):
                    h = base.norm(h)
            outs.append(h)
        return torch.cat(outs, dim=1)

    def nll_of(logits, ids):
        return F.cross_entropy(logits[0, :-1].float(), ids[0, 1:], reduction="mean").item()

    # 1) Unrolled K=1..4 (parallel, stock separate KV)
    print("\n=== 1. Unrolled K=1..4 (stock separate KV, 12x256 WikiText-2) ===", flush=True)
    nlls = {k: [] for k in range(1, 5)}
    kls = {k: [] for k in range(1, 5)}
    agrees = {k: [] for k in range(1, 5)}
    coss = {k: [] for k in range(1, 5)}
    rels = {k: [] for k in range(1, 5)}

    for ch in chunks:
        hs = run_parallel_loops(ch, max_k=4, kv_mode="none")
        logits_ref = model.lm_head(hs[2]).float()
        p_ref = F.softmax(logits_ref[0, :-1], dim=-1)
        top_ref = logits_ref[0, :-1].argmax(-1)
        for k in range(1, 5):
            lg = model.lm_head(hs[k]).float()
            nlls[k].append(nll_of(lg, ch))
            log_pk = F.log_softmax(lg[0, :-1], dim=-1)
            kl = F.kl_div(log_pk, p_ref, reduction="batchmean").item()
            kls[k].append(kl)
            agrees[k].append((lg[0, :-1].argmax(-1) == top_ref).float().mean().item())
            a, b = hs[k - 1].float(), hs[k].float()
            coss[k].append(F.cosine_similarity(a, b, dim=-1).mean().item())
            rels[k].append(((b - a).norm(dim=-1) / (b.norm(dim=-1) + 1e-8)).mean().item())

    for k in range(1, 5):
        mn = sum(nlls[k]) / len(nlls[k])
        print(
            f"  K={k}: NLL={mn:.4f}  PPL={math.exp(mn):8.2f}  "
            f"KL(ref||k)={sum(kls[k])/len(kls[k]):.4f}  "
            f"top1_agree={100*sum(agrees[k])/len(agrees[k]):5.1f}%  "
            f"cos(h{k-1},h{k})={sum(coss[k])/len(coss[k]):.4f}  "
            f"rel_diff={sum(rels[k])/len(rels[k]):.4f}",
            flush=True,
        )

    # 2) Mode A: Loop 1 reuses Loop 0's KV cache (22-layer KV, parallel)
    print("\n=== 2. Mode A: Loop k reuses Loop 0's KV (22-layer KV, 12x256) ===", flush=True)
    for k_eval in (2, 3):
        vals, kvals, avals = [], [], []
        for ch in chunks:
            hs_ref = run_parallel_loops(ch, max_k=2, kv_mode="none")
            logits_ref = model.lm_head(hs_ref[2]).float()
            p_ref = F.softmax(logits_ref[0, :-1], dim=-1)
            top_ref = logits_ref[0, :-1].argmax(-1)

            hs = run_parallel_loops(ch, max_k=k_eval, kv_mode="reuse0")
            lg = model.lm_head(hs[k_eval]).float()
            vals.append(nll_of(lg, ch))
            kvals.append(F.kl_div(F.log_softmax(lg[0, :-1], dim=-1), p_ref, reduction="batchmean").item())
            avals.append((lg[0, :-1].argmax(-1) == top_ref).float().mean().item())
        mn = sum(vals) / len(vals)
        print(f"  reuse0 K={k_eval}: NLL={mn:.4f}  PPL={math.exp(mn):8.2f}  KL={sum(kvals)/len(kvals):.4f}  top1_agree={100*sum(avals)/len(avals):5.1f}%", flush=True)

    # 3) Mode B: True autoregressive DEQ single-KV cache (past tokens store final loop z* KV)
    print("\n=== 3. Mode B: True AR Equilibrium KV (22-layer z* KV, 4x128 tokens) ===", flush=True)
    ar_chunks = [c[:, :128] for c in chunks[:4]]
    for name, mode, K in [
        ("stock_ar K=2 (44-KV sanity)", "stock_ar", 2),
        ("deq_final_kv K=2 (22-KV)", "deq", 2),
        ("deq_final_kv K=3 (22-KV)", "deq", 3),
    ]:
        vals, kvals, avals = [], [], []
        for ch in ar_chunks:
            hs_ref = run_parallel_loops(ch, max_k=2, kv_mode="none")
            logits_ref = model.lm_head(hs_ref[2]).float()
            p_ref = F.softmax(logits_ref[0, :-1], dim=-1)
            top_ref = logits_ref[0, :-1].argmax(-1)

            h_out = run_ar_decode(ch, K=K, kv_mode=mode)
            lg = model.lm_head(h_out).float()
            vals.append(nll_of(lg, ch))
            kvals.append(F.kl_div(F.log_softmax(lg[0, :-1], dim=-1), p_ref, reduction="batchmean").item())
            avals.append((lg[0, :-1].argmax(-1) == top_ref).float().mean().item())
        mn = sum(vals) / len(vals)
        print(f"  {name:30s}: NLL={mn:.4f}  PPL={math.exp(mn):8.2f}  KL={sum(kvals)/len(kvals):.4f}  top1_agree={100*sum(avals)/len(avals):5.1f}%", flush=True)

    # 4) Quick greedy generation sample at K=1, K=2, K=3 (stock) and K=2 (deq_final_kv)
    print("\n=== 4. Quick greedy generations (no-think) ===", flush=True)
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Explain Bayes' theorem in two short sentences."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    pids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}

    for label, K, mode in [("stock K=1", 1, "none"), ("stock K=2", 2, "none"), ("stock K=3", 3, "none"), ("reuse0 K=2", 2, "reuse0")]:
        ids = pids.clone()
        for _ in range(45):
            hs = run_parallel_loops(ids, max_k=K, kv_mode=mode)
            nxt = model.lm_head(hs[K])[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], 1)
            if nxt.item() in eos:
                break
        txt = tok.decode(ids[0, pids.shape[1]:], skip_special_tokens=True).replace("\n", " ")
        print(f"  [{label:10s}] {txt[:220]}", flush=True)

    # Also generate with true AR deq_final_kv K=2!
    kv = CustomKV("deq")
    ids = pids.clone()
    # prefill token-by-token (only ~35 prompt tokens!)
    for t in range(ids.shape[1]):
        pos = torch.tensor([[t]], device="cuda")
        h = base.embed_tokens(ids[:, t:t + 1])
        for loop_idx in range(2):
            kv.loop_idx = loop_idx
            kv.commit = (loop_idx == 1)
            for layer in base.layers:
                h = layer(h, attention_mask=None, position_ids=pos, past_key_value=kv, use_cache=False)[0]
            h = base.norm(h)
    gen = []
    nxt = model.lm_head(h)[:, -1].argmax(-1, keepdim=True)
    for step in range(45):
        if nxt.item() in eos:
            break
        gen.append(nxt.item())
        pos = torch.tensor([[pids.shape[1] + step]], device="cuda")
        h = base.embed_tokens(nxt)
        for loop_idx in range(2):
            kv.loop_idx = loop_idx
            kv.commit = (loop_idx == 1)
            for layer in base.layers:
                h = layer(h, attention_mask=None, position_ids=pos, past_key_value=kv, use_cache=False)[0]
            h = base.norm(h)
        nxt = model.lm_head(h)[:, -1].argmax(-1, keepdim=True)
    print(f"  [{'deq_kv K=2':10s}] {tok.decode(gen, skip_special_tokens=True).replace(chr(10), ' ')[:220]}", flush=True)


@app.local_entrypoint()
def main():
    probe.remote()
