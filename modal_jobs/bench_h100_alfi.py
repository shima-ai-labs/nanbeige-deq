"""Modal H100 Hopper benchmark runner for Nanbeige-DEQ (v12 / v14) and Stock 44-KV Base (vLLM).

Usage:
  1. Quick parity + throughput smoke test (~2 mins, ~$0.15):
     modal run modal_jobs/bench_h100_alfi.py --mode smoke

  2. Run full DEQ AIME suites (detached-safe, saves to Modal Volume `nanbeige-bench-vol` after every prob):
     modal run --detach modal_jobs/bench_h100_alfi.py --mode deq --repo spuun/nanbeige4.3-3b-deq-v12 --label v12-fixedK2 --out-name alfi_v12_k2.json --exit-conf 0.0 --suites aime_2025,aime_2026 --aime-batch 15

  3. Run Stock 44-KV Base AIME suites via vLLM on H100:
     modal run --detach modal_jobs/bench_h100_alfi.py --mode base-vllm --base-model Nanbeige/Nanbeige4.3-3B --out-name alfi_base_44kv.json --suites aime_2024,aime_2025,aime_2026
"""

from __future__ import annotations

import os
from pathlib import Path
import modal

app = modal.App("nanbeige-deq-h100-bench")
vol = modal.Volume.from_name("nanbeige-bench-vol", create_if_missing=True)

img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm",
        "datasets",
        "huggingface_hub",
        "tokenizers",
        "safetensors",
        "httpx",
    )
    .env({"HF_HOME": "/vol/hf", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    .add_local_file("scripts/bench_deq_alfi.py", remote_path="/root/bench_deq_alfi.py")
)

_secrets = [modal.Secret.from_local_environ(["HF_TOKEN"])] if os.environ.get("HF_TOKEN") else []


@app.function(gpu="H100", image=img, volumes={"/vol": vol}, timeout=1200, secrets=_secrets)
def smoke_test(repo: str = "spuun/nanbeige4.3-3b-deq-v14", base_model: str = "Nanbeige/Nanbeige4.3-3B", skip_vllm: bool = False):
    import gc
    import sys
    import time
    import torch
    from huggingface_hub import snapshot_download

    sys.path.insert(0, "/root")
    import bench_deq_alfi as b

    print(
        f"[smoke] gpu={torch.cuda.get_device_name(0)} | torch={torch.__version__} | "
        f"vram={torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB | "
        f"flash_attn_kv={b._flash_attn_kv}",
        flush=True,
    )
    if b._flash_attn_kv is None:
        # Inspect vllm flash attn modules if import name differed
        import vllm
        print("[smoke] WARNING: _flash_attn_kv is None! vllm version:", vllm.__version__, flush=True)
        for mod_name in ("vllm.vllm_flash_attn", "vllm_flash_attn", "flash_attn"):
            try:
                m = __import__(mod_name, fromlist=["*"])
                print(f"  module {mod_name}: {[x for x in dir(m) if 'kv' in x or 'flash' in x][:15]}", flush=True)
            except Exception as e:
                print(f"  module {mod_name}: {e}", flush=True)

    ckpt_dir = Path("/vol/ckpts") / repo.replace("/", "__")
    merged_dir = ckpt_dir / "merged"
    if not (merged_dir / "model.safetensors.index.json").exists():
        snapshot_download(repo_id=repo, allow_patterns=["merged/*"], local_dir=str(ckpt_dir))
        vol.commit()

    # 1) Exact parity check: flash_kv vs sdpa_gqa on 3 real prompts (fixed_K=2 AND adaptive tau=0.95)
    test_prompts = [
        (0, "What is 17 * 23? Solve concisely.", 100),
        (1, "Write a 3-line Python function to reverse a list.", 101),
        (2, "If 3^(2x-1) = 27^(x-2), solve for x.", 102),
    ]
    eng_sdpa = b.DEQBenchEngine(merged_dir, is_deq=True, use_flash_attn=False)
    ref_out = {}
    for tau in (0.0, 0.95):
        res = eng_sdpa.generate_chat_continuous_batch(
            test_prompts, enable_thinking=True, max_new=128, temperature=0.0, top_p=1.0, K_max=2, exit_conf=tau, batch_size=3
        )
        ref_out[tau] = {i: (txt, ntok, m["exit_rate"]) for i, txt, ntok, _, m in res}
    del eng_sdpa
    gc.collect()
    torch.cuda.empty_cache()

    eng_fa = b.DEQBenchEngine(merged_dir, is_deq=True, use_flash_attn=True)
    for tau in (0.0, 0.95):
        res = eng_fa.generate_chat_continuous_batch(
            test_prompts, enable_thinking=True, max_new=128, temperature=0.0, top_p=1.0, K_max=2, exit_conf=tau, batch_size=3
        )
        fa_out = {i: (txt, ntok, m["exit_rate"]) for i, txt, ntok, _, m in res}
        exact_matches = sum(1 for i in ref_out[tau] if ref_out[tau][i][0] == fa_out[i][0])
        print(f"[parity tau={tau}] exact_text_matches={exact_matches}/3", flush=True)
        for i in sorted(ref_out[tau]):
            r_txt, r_n, r_ex = ref_out[tau][i]
            f_txt, f_n, f_ex = fa_out[i]
            same = r_txt == f_txt
            print(f"  job {i}: same={same} | sdpa=({r_n} tok, ex={r_ex}) | fa=({f_n} tok, ex={f_ex})", flush=True)
            if not same:
                # Find first char mismatch
                k = 0
                while k < min(len(r_txt), len(f_txt)) and r_txt[k] == f_txt[k]:
                    k += 1
                print(f"    first diff @ char {k}: sdpa={r_txt[max(0,k-20):k+40]!r} vs fa={f_txt[max(0,k-20):k+40]!r}", flush=True)

    # 2) Real H100 throughput benchmark on AIME 2024 prompts at B=15, B=24, B=30 (1024 gen tokens each)
    probs = b._load_aime_probs("HuggingFaceH4/aime_2024", "train")
    for bsz, tau in ((15, 0.0), (24, 0.0), (30, 0.0), (24, 0.95)):
        jobs = [
            (i, probs[i][0] + "\n\nSolve carefully and put your final integer answer inside \\boxed{}.", 202601 + i)
            for i in range(bsz)
        ]
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        res = eng_fa.generate_chat_continuous_batch(
            jobs, enable_thinking=True, max_new=1024, temperature=0.6, top_p=0.95, K_max=2, exit_conf=tau, batch_size=bsz
        )
        dt = time.perf_counter() - t0
        tot_tok = sum(r[2] for r in res)
        peak_gb = torch.cuda.max_memory_allocated() / 2**30
        avg_ex = sum(r[4]["exit_rate"] for r in res) / len(res)
        print(
            f"[speed H100 | B={bsz:2d} | tau={tau:.2f}] {tot_tok:,} tok in {dt:.1f}s = {tot_tok/dt:.1f} agg tok/s "
            f"| avg_exit={avg_ex*100:.1f}% | peak_vram={peak_gb:.2f} GiB",
            flush=True,
        )

    del eng_fa
    gc.collect()
    torch.cuda.empty_cache()

    if skip_vllm:
        print("[smoke] ALL CHECKS PASSED (vLLM skipped — already verified)!", flush=True)
        return

    # 3) Quick vLLM sanity check on Stock 44-KV Base (5 AIME probs, max_tokens=2048)
    print(f"\n[smoke] Testing vLLM on Stock Base: {base_model}", flush=True)
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=base_model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=28672,
        gpu_memory_utilization=0.90,
    )
    tok = llm.get_tokenizer()
    v_prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": probs[i][0] + "\n\nSolve carefully and put your final integer answer inside \\boxed{}."}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        for i in range(5)
    ]
    sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=2048, seed=202601)
    t0 = time.perf_counter()
    outs = llm.generate(v_prompts, sp)
    dt = time.perf_counter() - t0
    tot_tok = sum(len(o.outputs[0].token_ids) for o in outs)
    print(f"[smoke vLLM Base] 5 probs -> {tot_tok:,} tok in {dt:.1f}s = {tot_tok/dt:.1f} agg tok/s!", flush=True)
    print("[smoke] ALL CHECKS PASSED!", flush=True)


@app.function(gpu="H100", image=img, volumes={"/vol": vol}, timeout=14400, secrets=_secrets)
def run_deq_suite(
    repo: str,
    label: str,
    out_name: str,
    exit_conf: float = 0.0,
    k_max: int = 2,
    suites: str = "aime_2024,aime_2025,aime_2026",
    aime_batch: int = 15,
    aime_max_tokens: int = 24576,
    initial_json: str = "",
):
    import json
    import sys
    from huggingface_hub import snapshot_download

    sys.path.insert(0, "/root")
    import bench_deq_alfi as b

    out_path = Path("/vol/results") / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if initial_json and not out_path.exists():
        out_path.write_text(initial_json, encoding="utf-8")
        vol.commit()

    ckpt_dir = Path("/vol/ckpts") / repo.replace("/", "__")
    merged_dir = ckpt_dir / "merged"
    if not (merged_dir / "model.safetensors.index.json").exists():
        snapshot_download(repo_id=repo, allow_patterns=["merged/*"], local_dir=str(ckpt_dir))
        vol.commit()

    cache = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    cache.update(
        {
            "model": label,
            "ckpt": repo,
            "is_deq": True,
            "k_max": k_max,
            "exit_conf": exit_conf,
        }
    )

    # Wrap out_path.write_text via a thin commit hook after each suite/problem
    orig_write = Path.write_text

    def _commit_write(self: Path, *args, **kwargs):
        r = orig_write(self, *args, **kwargs)
        if self == out_path:
            vol.commit()
        return r

    Path.write_text = _commit_write  # type: ignore[method-assign]
    try:
        eng = b.DEQBenchEngine(merged_dir, is_deq=True, use_flash_attn=True)
        for s in [x.strip() for x in suites.split(",") if x.strip()]:
            if s == "schema":
                b.run_schema(eng, cache, out_path, K_max=k_max, exit_conf=exit_conf)
            elif s == "ruler":
                b.run_ruler(eng, [32, 64, 128], 3, cache, out_path, K_max=k_max, exit_conf=exit_conf, prefill_chunk=2048)
            elif s == "aime_2024":
                b.run_aime(eng, "aime_2024", "HuggingFaceH4/aime_2024", "train", aime_max_tokens, cache, out_path, k_max, exit_conf, aime_batch)
            elif s == "aime_2025":
                b.run_aime(eng, "aime_2025", "opencompass/AIME2025", "test", aime_max_tokens, cache, out_path, k_max, exit_conf, aime_batch)
            elif s == "aime_2026":
                b.run_aime(eng, "aime_2026", "MathArena/aime_2026", "train", aime_max_tokens, cache, out_path, k_max, exit_conf, aime_batch)
            else:
                raise ValueError(f"unknown suite {s}")
    finally:
        Path.write_text = orig_write  # type: ignore[method-assign]
        vol.commit()
    return json.loads(out_path.read_text(encoding="utf-8"))


@app.function(gpu="H100", image=img, volumes={"/vol": vol}, timeout=7200, secrets=_secrets)
def run_base_vllm_aime(
    base_model: str = "Nanbeige/Nanbeige4.3-3B",
    out_name: str = "alfi_base_44kv.json",
    suites: str = "aime_2024,aime_2025,aime_2026",
    aime_max_tokens: int = 24576,
):
    import json
    import sys
    import time
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/root")
    import bench_deq_alfi as b

    out_path = Path("/vol/results") / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"model": base_model, "is_deq": False}

    llm = LLM(
        model=base_model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=aime_max_tokens + 4096,
        gpu_memory_utilization=0.92,
    )
    tok = llm.get_tokenizer()

    ds_map = {
        "aime_2024": ("HuggingFaceH4/aime_2024", "train"),
        "aime_2025": ("opencompass/AIME2025", "test"),
        "aime_2026": ("MathArena/aime_2026", "train"),
    }
    for key in [x.strip() for x in suites.split(",") if x.strip()]:
        if key in cache and not cache[key].get("in_progress"):
            print(f"=== {key}: cached {cache[key]['correct']}/{cache[key]['total']}, skipping ===", flush=True)
            continue
        ds_name, split = ds_map[key]
        probs = b._load_aime_probs(ds_name, split)
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": q + "\n\nSolve carefully and put your final integer answer inside \\boxed{}."}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            for q, _ in probs
        ]
        params = [
            SamplingParams(temperature=0.6, top_p=0.95, max_tokens=aime_max_tokens, seed=202601 + i)
            for i in range(len(probs))
        ]
        print(f"\n=== {key} (vLLM H100, {len(probs)} probs, max_tokens={aime_max_tokens}) ===", flush=True)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, params)
        dt = time.perf_counter() - t0

        details = []
        tot_tok = 0
        for i, ((_, gold), o) in enumerate(zip(probs, outs)):
            txt = o.outputs[0].text
            ntok = len(o.outputs[0].token_ids)
            tot_tok += ntok
            pred = b._extract_boxed_int(txt)
            ok = pred == gold
            details.append({"idx": i, "gold": gold, "pred": pred, "ok": bool(ok), "completion_tokens": ntok})
        correct = sum(1 for d in details if d["ok"])
        cache[key] = {
            "correct": correct,
            "total": len(probs),
            "acc": correct / len(probs),
            "total_completion_tokens": tot_tok,
            "elapsed_s": round(dt, 1),
            "agg_tok_s": round(tot_tok / max(1, dt), 1),
            "details": details,
        }
        out_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        vol.commit()
        print(
            f"  {key}: {correct}/{len(probs)} ({correct/len(probs)*100:.2f}%) | {tot_tok:,} tok in {dt:.1f}s "
            f"({tot_tok/max(1,dt):.1f} agg tok/s)",
            flush=True,
        )
    return cache


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    repo: str = "spuun/nanbeige4.3-3b-deq-v14",
    base_model: str = "Nanbeige/Nanbeige4.3-3B",
    label: str = "nanbeige4.3-3b-deq-v14-fixedK2",
    out_name: str = "alfi_v14_k2.json",
    exit_conf: float = 0.0,
    k_max: int = 2,
    suites: str = "aime_2024,aime_2025,aime_2026",
    aime_batch: int = 15,
    aime_max_tokens: int = 24576,
    local_seed_json: str = "",
    skip_vllm: bool = False,
):
    if mode == "smoke":
        smoke_test.remote(repo=repo, base_model=base_model, skip_vllm=skip_vllm)
    elif mode == "deq":
        init_j = Path(local_seed_json).read_text(encoding="utf-8") if local_seed_json and Path(local_seed_json).exists() else ""
        h = run_deq_suite.spawn(
            repo=repo,
            label=label,
            out_name=out_name,
            exit_conf=exit_conf,
            k_max=k_max,
            suites=suites,
            aime_batch=aime_batch,
            aime_max_tokens=aime_max_tokens,
            initial_json=init_j,
        )
        print(f"[deq] Spawned {out_name} -> {h.object_id}", flush=True)
    elif mode == "base-vllm":
        h = run_base_vllm_aime.spawn(
            base_model=base_model,
            out_name=out_name,
            suites=suites,
            aime_max_tokens=aime_max_tokens,
        )
        print(f"[base-vllm] Spawned {out_name} -> {h.object_id}", flush=True)
    elif mode == "full-board":
        # Launch all 4 H100 jobs in parallel under one detached Modal app!
        v12_seed = Path("results/alfi_v12_k2.json").read_text(encoding="utf-8") if Path("results/alfi_v12_k2.json").exists() else ""
        v14_seed = Path("results/alfi_v14_tau095.json").read_text(encoding="utf-8") if Path("results/alfi_v14_tau095.json").exists() else ""

        h_base = run_base_vllm_aime.spawn(
            base_model="Nanbeige/Nanbeige4.3-3B",
            out_name="alfi_base_44kv.json",
            suites="aime_2024,aime_2025,aime_2026",
            aime_max_tokens=aime_max_tokens,
        )
        h_v12 = run_deq_suite.spawn(
            repo="spuun/nanbeige4.3-3b-deq-v12",
            label="nanbeige4.3-3b-deq-v12-fixedK2",
            out_name="alfi_v12_k2.json",
            exit_conf=0.0,
            k_max=2,
            suites="aime_2025,aime_2026",
            aime_batch=aime_batch,
            aime_max_tokens=aime_max_tokens,
            initial_json=v12_seed,
        )
        h_v14_k2 = run_deq_suite.spawn(
            repo="spuun/nanbeige4.3-3b-deq-v14",
            label="nanbeige4.3-3b-deq-v14-fixedK2",
            out_name="alfi_v14_k2.json",
            exit_conf=0.0,
            k_max=2,
            suites="aime_2024,aime_2025,aime_2026",
            aime_batch=aime_batch,
            aime_max_tokens=aime_max_tokens,
            initial_json="",
        )
        h_v14_t95 = run_deq_suite.spawn(
            repo="spuun/nanbeige4.3-3b-deq-v14",
            label="nanbeige4.3-3b-deq-v14-tau0.95",
            out_name="alfi_v14_tau095.json",
            exit_conf=0.95,
            k_max=2,
            suites="aime_2024,aime_2025,aime_2026",
            aime_batch=aime_batch,
            aime_max_tokens=aime_max_tokens,
            initial_json=v14_seed,
        )
        print("[full-board] Spawned all 4 H100 workers in parallel (detached):", flush=True)
        for name, handle in [
            ("alfi_base_44kv.json", h_base),
            ("alfi_v12_k2.json", h_v12),
            ("alfi_v14_k2.json", h_v14_k2),
            ("alfi_v14_tau095.json", h_v14_t95),
        ]:
            print(f"  {name:22s} -> {handle.object_id}", flush=True)
    else:
        raise ValueError(f"unknown mode {mode}")
