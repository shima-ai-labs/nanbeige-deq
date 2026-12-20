"""Zero-router adaptive early-exit benchmark suite: threshold sweep on Alpaca KL, ARC-C, and GSM50 (with real wall-clock tok/s)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_card import format_prompt, parse_arc_answer, parse_gsm8k_num
from nanbeige_deq.model import DEQWrapper


@torch.no_grad()
def ar_generate_adaptive_single(
    wrapper: DEQWrapper,
    prompt_ids: list[int],
    eos_ids: set[int],
    max_new_tokens: int = 512,
    K_max: int = 2,
    exit_conf: float = 0.95,
    device: str = "cuda",
) -> tuple[list[int], int, int, int, float]:
    """
    Single-stream exact adaptive early-exit AR generation.
    When exit_conf <= 0.0, disables early exit (fixed K=K_max).
    Returns (gen_ids, n_k1_gen, total_k_gen, total_tok_gen, gen_elapsed_s).
    """
    kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    p_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    z = None
    plen = len(prompt_ids)
    for t in range(plen):
        if exit_conf > 0.0:
            z, _, _ = wrapper.ar_step_token_adaptive(p_t[:, t : t + 1], t, kv_cache, K_max=K_max, exit_conf=exit_conf)
        else:
            z, _ = wrapper.ar_step_token(p_t[:, t : t + 1], t, kv_cache, K=K_max)

    gen: list[int] = []
    n_k1 = 0
    sum_k = 0
    nxt = wrapper.model.lm_head(z)[:, -1].argmax(-1, keepdim=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(max_new_tokens):
        tid = int(nxt.item())
        if tid in eos_ids:
            break
        gen.append(tid)
        if exit_conf > 0.0:
            z, ku, _ = wrapper.ar_step_token_adaptive(nxt, plen + step, kv_cache, K_max=K_max, exit_conf=exit_conf)
        else:
            z, _ = wrapper.ar_step_token(nxt, plen + step, kv_cache, K=K_max)
            ku = K_max
        if ku == 1:
            n_k1 += 1
        sum_k += ku
        nxt = wrapper.model.lm_head(z)[:, -1].argmax(-1, keepdim=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return gen, n_k1, sum_k, len(gen), dt


@torch.no_grad()
def cache_teacher_alpaca(teacher, tok, n_nt: int = 48, n_th: int = 32) -> list[tuple[bool, torch.Tensor, torch.Tensor]]:
    ds = load_dataset("mlabonne/harmless_alpaca", split="test")
    rows = [ds[i] for i in range(min(n_nt + n_th, len(ds)))]
    t_wrap = DEQWrapper(teacher, rank=0, mode="full", teacher_model=teacher, use_init_proj=False)
    cached = []
    for i, r in enumerate(rows):
        txt = r.get("text") or r.get("instruction") or ""
        ids = format_prompt(tok, txt, enable_thinking=(i >= n_nt))[:128]
        t_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
        _, lg_T = t_wrap.teacher_forward(t_ids)
        cached.append((i < n_nt, t_ids.cpu(), lg_T[0].float().cpu()))
    return cached


@torch.no_grad()
def eval_alpaca_adaptive(
    wrapper: DEQWrapper,
    tok,
    taus: list[float],
    n_nt: int = 48,
    n_th: int = 32,
    K_max: int = 2,
    cached: list[tuple[bool, torch.Tensor, torch.Tensor]] | None = None,
) -> dict:
    if cached is None:
        ds = load_dataset("mlabonne/harmless_alpaca", split="test")
        rows = [ds[i] for i in range(min(n_nt + n_th, len(ds)))]
        cached = []
        for i, r in enumerate(rows):
            txt = r.get("text") or r.get("instruction") or ""
            ids = format_prompt(tok, txt, enable_thinking=(i >= n_nt))[:128]
            t_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
            _, lg_T = wrapper.teacher_forward(t_ids)
            cached.append((i < n_nt, t_ids.cpu(), lg_T[0].float().cpu()))

    out = {}
    for tau in taus:
        label = f"tau={tau:.2f}" if tau > 0 else f"fixed_K={K_max}"
        kls_nt, kls_th, t1_nt, t1_th, exs, aks = [], [], [], [], [], []
        for is_nt, t_ids_cpu, lg_T_cpu in cached:
            t_ids = t_ids_cpu.to("cuda")
            lg_T = lg_T_cpu.to("cuda")
            p_T = F.softmax(lg_T, dim=-1)
            if tau > 0:
                h_s, ak, ex = wrapper.ar_forward_adaptive(t_ids, K_max=K_max, exit_conf=tau)
            else:
                h_s, _ = wrapper.ar_forward(t_ids, K=K_max)
                ak, ex = float(K_max), 0.0
            lg_s = wrapper.model.lm_head(h_s).float()[0]
            kl = F.kl_div(F.log_softmax(lg_s, dim=-1), p_T, reduction="batchmean").item()
            t1 = (lg_s.argmax(-1) == lg_T.argmax(-1)).float().mean().item()
            if is_nt:
                kls_nt.append(kl)
                t1_nt.append(t1)
            else:
                kls_th.append(kl)
                t1_th.append(t1)
            exs.append(ex)
            aks.append(ak)
        kl_all = (sum(kls_nt) + sum(kls_th)) / max(1, len(cached))
        out[label] = {
            "kl_all": round(kl_all, 4),
            "kl_nt": round(sum(kls_nt) / max(1, len(kls_nt)), 4),
            "kl_th": round(sum(kls_th) / max(1, len(kls_th)), 4),
            "top1_nt": round(sum(t1_nt) / max(1, len(t1_nt)), 4),
            "top1_th": round(sum(t1_th) / max(1, len(t1_th)), 4),
            "exit_rate": round(sum(exs) / max(1, len(exs)), 4),
            "avg_k": round(sum(aks) / max(1, len(aks)), 3),
        }
        print(f"  [Alpaca {label}] {out[label]}", flush=True)
    return out


@torch.no_grad()
def eval_arc_adaptive(wrapper: DEQWrapper, tok, taus: list[float], n: int = 200, K_max: int = 2) -> dict:
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    rows = [ds[i] for i in range(min(n, len(ds)))]
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    items = []
    for r in rows:
        choices = "\n".join(f"{l}. {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
        q = (
            f"Answer the following multiple-choice question. Reply with only the letter of the correct answer.\n\n"
            f"Question: {r['question']}\n{choices}\n\nAnswer:"
        )
        items.append((format_prompt(tok, q, enable_thinking=False), [l.upper() for l in r["choices"]["label"]], r["answerKey"].upper()))

    out = {}
    for tau in taus:
        label = f"tau={tau:.2f}" if tau > 0 else f"fixed_K={K_max}"
        correct = 0
        tot_k1 = tot_k = tot_tok = 0
        tot_s = 0.0
        for p_ids, lbls, gold in items:
            gen, k1, sk, nt, dt = ar_generate_adaptive_single(
                wrapper, p_ids, eos, max_new_tokens=16, K_max=K_max, exit_conf=tau
            )
            if parse_arc_answer(tok.decode(gen, skip_special_tokens=True), lbls) == gold:
                correct += 1
            tot_k1 += k1
            tot_k += sk
            tot_tok += nt
            tot_s += dt
        out[label] = {
            "n": len(items),
            "correct": correct,
            "acc": round(correct / max(1, len(items)), 4),
            "exit_rate": round(tot_k1 / max(1, tot_tok), 4),
            "avg_k": round(tot_k / max(1, tot_tok), 3),
            "tok_s": round(tot_tok / max(1e-6, tot_s), 2),
        }
        print(f"  [ARC-C {label}] {out[label]}", flush=True)
    return out


@torch.no_grad()
def eval_gsm50_adaptive(wrapper: DEQWrapper, tok, taus: list[float], n: int = 50, K_max: int = 2, max_new: int = 512) -> dict:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = [ds[i] for i in range(min(n, len(ds)))]
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    items = []
    for r in rows:
        q = f"Solve the following math problem step by step. Put your final numeric answer after #### at the end.\n\n{r['question']}"
        items.append((format_prompt(tok, q, enable_thinking=False), parse_gsm8k_num(r["answer"])))

    out = {}
    fixed_tok_s = None
    for tau in taus:
        label = f"tau={tau:.2f}" if tau > 0 else f"fixed_K={K_max}"
        correct = 0
        tot_k1 = tot_k = tot_tok = 0
        tot_s = 0.0
        for p_ids, gold in items:
            gen, k1, sk, nt, dt = ar_generate_adaptive_single(
                wrapper, p_ids, eos, max_new_tokens=max_new, K_max=K_max, exit_conf=tau
            )
            if parse_gsm8k_num(tok.decode(gen, skip_special_tokens=True)) == gold and gold != "":
                correct += 1
            tot_k1 += k1
            tot_k += sk
            tot_tok += nt
            tot_s += dt
        tps = tot_tok / max(1e-6, tot_s)
        if tau <= 0:
            fixed_tok_s = tps
        out[label] = {
            "n": len(items),
            "correct": correct,
            "acc": round(correct / max(1, len(items)), 4),
            "exit_rate": round(tot_k1 / max(1, tot_tok), 4),
            "avg_k": round(tot_k / max(1, tot_tok), 3),
            "gen_tokens": tot_tok,
            "tok_s": round(tps, 2),
        }
        print(f"  [GSM50 {label}] {out[label]}", flush=True)

    if fixed_tok_s and fixed_tok_s > 0:
        for v in out.values():
            v["speedup_vs_fixed"] = round(v["tok_s"] / fixed_tok_s, 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="alfiwillianz/Nanbeige4.3-3B-Abliterated")
    ap.add_argument("--taus", default="0.85,0.90,0.95,0.98,0.0", help="Comma-separated thresholds (0.0 = fixed_K)")
    ap.add_argument("--k-max", type=int, default=2)
    ap.add_argument("--arc-n", type=int, default=200)
    ap.add_argument("--gsm-n", type=int, default=50)
    ap.add_argument("--out", default="bench_early_exit_report.json")
    ap.add_argument("--hf-repo", default=None)
    args = ap.parse_args()

    taus = [float(x) for x in args.taus.split(",") if x.strip()]
    payload = torch.load(args.ckpt, map_location="cpu")
    deq_state = payload["deq"] if "deq" in payload else payload
    mode = deq_state.get("mode", "full")
    rank = int(deq_state.get("rank", 0))
    has_init = deq_state.get("init_proj") is not None

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    def _load(mid):
        try:
            return AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
        except TypeError:
            return AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda")

    # Load teacher alone first to cache Alpaca logits on CPU, then free VRAM before loading student (fits 24GB L4 easily!)
    import gc
    teacher = _load(args.model)
    teacher.eval()
    cached_alp = cache_teacher_alpaca(teacher, tok)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    student = _load(args.model)
    wrapper = DEQWrapper(student, rank=rank, mode=mode, teacher_model=None, use_init_proj=has_init)
    wrapper.load_state_dict_deq(deq_state)
    student.eval()
    print(
        f"[early-exit-bench] kv_commit_loop={wrapper.kv_commit_loop}, kv_split_layer={getattr(wrapper, 'kv_split_layer', 0)}",
        flush=True,
    )

    report = {
        "ckpt": args.ckpt,
        "step": payload.get("step"),
        "kv_commit_loop": wrapper.kv_commit_loop,
        "kv_split_layer": getattr(wrapper, "kv_split_layer", 0),
        "k_max": args.k_max,
        "alpaca_kl": eval_alpaca_adaptive(wrapper, tok, taus=taus, K_max=args.k_max, cached=cached_alp),
        "arc_challenge": eval_arc_adaptive(wrapper, tok, taus=[t for t in taus if t in (0.0, 0.90, 0.95, 0.98)], n=args.arc_n, K_max=args.k_max),
        "gsm50": eval_gsm50_adaptive(wrapper, tok, taus=taus, n=args.gsm_n, K_max=args.k_max),
    }

    out_p = Path(args.out)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[early-exit-bench] saved {out_p}", flush=True)
    print(json.dumps(report, indent=2), flush=True)

    if args.hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_file(path_or_fileobj=str(out_p), path_in_repo=out_p.name, repo_id=args.hf_repo)
        print(f"[hf] uploaded {out_p.name} -> {args.hf_repo}", flush=True)


if __name__ == "__main__":
    main()
