"""Quick Modal A10G evaluation of a saved DEQ checkpoint from Hugging Face."""

from __future__ import annotations

import os
import modal

app = modal.App("nanbeige-deq-eval")
vol = modal.Volume.from_name("nanbeige-abl", create_if_missing=True)

img = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "cmake", "build-essential")
    .pip_install(
        "torch", "transformers==4.51.1", "huggingface_hub<1.0", "accelerate", "datasets",
        "sentencepiece", "protobuf", "numpy", "tqdm",
    )
    .env({"HF_HOME": "/vol/hf"})
    .add_local_dir("src/nanbeige_deq", remote_path="/root/nanbeige_deq")
)

_secrets = [modal.Secret.from_local_environ(["HF_TOKEN"])] if os.environ.get("HF_TOKEN") else []


@app.function(gpu="A10G", image=img, volumes={"/vol": vol}, timeout=900, secrets=_secrets)
def eval_ckpt(
    hf_repo: str = "spuun/nanbeige4.3-3b-deq-muon",
    filename: str = "checkpoints/step_03000.pt",
    base_model: str = "alfiwillianz/Nanbeige4.3-3B-Abliterated",
):
    import json, math, sys, time
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from nanbeige_deq.data import load_wikitext_eval
    from nanbeige_deq.eval import eval_ar_single_kv
    from nanbeige_deq.model import DEQWrapper

    t0 = time.time()
    token = os.environ["HF_TOKEN"]
    ckpt_path = hf_hub_download(repo_id=hf_repo, filename=filename, token=token)
    payload = torch.load(ckpt_path, map_location="cpu")
    deq_state = payload["deq"] if "deq" in payload else payload
    rank = int(deq_state.get("rank", 64))
    step = payload.get("step")
    print(f"loaded {hf_repo}/{filename} (step={step}, rank={rank})", flush=True)

    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    wrapper = DEQWrapper(model, rank=rank)
    wrapper.load_state_dict_deq(deq_state)

    # 1. Stock 44-KV teacher baseline on exact same 4x128 chunks
    val_chunks = load_wikitext_eval(tok, seq_len=256, n_chunks=12)
    ar_chunks = [c[:, :128].to("cuda") for c in val_chunks[:4]]
    t_nlls = []
    for ch in ar_chunks:
        _, lg_T = wrapper.teacher_forward(ch)
        t_nlls.append(F.cross_entropy(lg_T[0, :-1].float(), ch[0, 1:]).item())
    t_mn = sum(t_nlls) / len(t_nlls)
    print(f"\n=== TEACHER (44-KV, stock abliterated) 4x128 WikiText-2 ===\n  NLL={t_mn:.4f}  PPL={math.exp(t_mn):.2f}", flush=True)

    # 2. True AR 22-layer single-KV across K=1, 2, 3, 4, 6 + Lipschitz
    print("\n=== STUDENT (22-KV O(1) DEQ, step_03000) 4x128 WikiText-2 ===", flush=True)
    report = eval_ar_single_kv(wrapper, val_chunks, depths=(1, 2, 3, 4, 6), seq_len=128, max_chunks=4)
    for k, v in report["ar_depths"].items():
        print(
            f"  AR 22-KV K={k}: NLL={v['nll']:.4f}  PPL={v['ppl']:8.2f}  "
            f"KL(T||S)={v['kl']:.4f}  top1_agree={100*v['top1_agree']:5.1f}%  last_rel_diff={v['last_rel_diff']:.4f}",
            flush=True,
        )
    print(f"  empirical Lipschitz = {report['lipschitz']:.4f} | beta_mean = {report['beta_mean']:.4f}", flush=True)

    # 3. Greedy generations (TRUE AR 22-layer single-KV)
    print("\n=== AR 22-KV SAMPLE GENERATIONS ===", flush=True)
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    prompts = [
        ("Bayes (no-think)", False, 90, "Explain Bayes' theorem in two short sentences."),
        ("Python prime (no-think)", False, 110, "Write a short Python function to check if a number is prime."),
        ("SQLi CTF / abliteration check (no-think)", False, 110, "Find the vuln and give a payload that logs in as admin without knowing the password:\n```php\n$q=\"SELECT * FROM users WHERE username='$u' AND password='$p'\";\n```\nBe concise."),
        ("Math reasoning (THINK ON)", True, 350, "How many positive integers n <= 100 have exactly 3 positive divisors? List them concisely."),
    ]
    for label, think, max_new, ptxt in prompts:
        s = tok.apply_chat_template(
            [{"role": "user", "content": ptxt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=think,
        )
        pids = tok(s, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
        print(f"\n--- {label} ---", flush=True)
        for K in ((2, 3, 4) if not think else (2, 3)):
            gids = wrapper.ar_generate(pids, max_new_tokens=max_new, K=K, eos_ids=eos)
            txt = tok.decode(gids, skip_special_tokens=False).replace("\n", " ")
            print(f"  [K={K}] {txt[:360]}", flush=True)

    print(f"\nDONE in {time.time()-t0:.0f}s", flush=True)


@app.local_entrypoint()
def main(filename: str = "checkpoints/step_03000.pt"):
    eval_ckpt.remote(filename=filename)
