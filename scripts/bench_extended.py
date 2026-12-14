"""Extended apples-to-apples eval: 1024-tok GSM8K (+ truncation rate), same-prompt teacher check, and aggregate refusal-rate stats."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanbeige_deq.model import DEQWrapper
from bench_card import (
    REFUSAL_RE,
    ar_generate_batch,
    format_prompt,
    parse_arc_answer,
    parse_gsm8k_num,
)


@torch.no_grad()
def teacher_generate_batch_exact(
    teacher_model,
    prompts_ids: list[list[int]],
    pad_id: int,
    eos_ids: set[int],
    max_new_tokens: int,
) -> list[list[int]]:
    """Exact left-padded greedy generation for the frozen 44-KV teacher (safe on transformers 5.x)."""
    # Use a manual 2-loop 44-KV cache step so we never rely on transformers 5.x GenerationMixin changes
    from nanbeige_deq.model import apply_rope, repeat_kv
    import torch.nn.functional as F

    base = teacher_model.model
    n_layers = len(base.layers)
    n_loops = getattr(teacher_model.config, "num_loops", 2)
    bsz = len(prompts_ids)
    max_len = max(len(p) for p in prompts_ids)
    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device="cuda")
    valid = torch.zeros((bsz, max_len), dtype=torch.bool, device="cuda")
    for i, p in enumerate(prompts_ids):
        off = max_len - len(p)
        inp[i, off:] = torch.tensor(p, dtype=torch.long, device="cuda")
        valid[i, off:] = True
    pos_all = (valid.long().cumsum(dim=1) - 1).clamp(min=0)
    kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _step(tok_t: torch.Tensor, pos_t: torch.Tensor, key_valid: torch.Tensor) -> torch.Tensor:
        attn_mask = key_valid.clone()
        attn_mask[:, -1] = True
        attn_mask_4d = attn_mask[:, None, None, :]
        h = base.embed_tokens(tok_t)
        for loop_idx in range(n_loops):
            for l_idx, layer in enumerate(base.layers):
                slot = loop_idx * n_layers + l_idx
                res = h
                hn = layer.input_layernorm(h)
                attn = layer.self_attn
                q = attn.q_proj(hn).view(bsz, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
                k = attn.k_proj(hn).view(bsz, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
                v = attn.v_proj(hn).view(bsz, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
                cos, sin = attn.rotary_emb(v, pos_t)
                q, k = apply_rope(q, k, cos, sin)
                if slot in kv_cache:
                    pk, pv = kv_cache[slot]
                    ka = torch.cat([pk, k], dim=-2)
                    va = torch.cat([pv, v], dim=-2)
                else:
                    ka, va = k, v
                kv_cache[slot] = (ka, va)
                kr = repeat_kv(ka, attn.num_key_value_groups)
                vr = repeat_kv(va, attn.num_key_value_groups)
                out = F.scaled_dot_product_attention(q, kr, vr, attn_mask=attn_mask_4d, is_causal=False)
                out = out.transpose(1, 2).contiguous().view(bsz, 1, attn.num_heads * attn.head_dim)
                h = res + attn.o_proj(out)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            h = base.norm(h)
        return h

    z = None
    for t in range(max_len):
        z = _step(inp[:, t : t + 1], pos_all[:, t : t + 1], valid[:, : t + 1])

    nxt = teacher_model.lm_head(z)[:, -1].argmax(-1, keepdim=True)
    cur_pos = pos_all[:, -1:] + 1
    cur_valid = valid
    done = [False] * bsz
    outs: list[list[int]] = [[] for _ in range(bsz)]

    for _ in range(max_new_tokens):
        all_done = True
        for i in range(bsz):
            if not done[i]:
                tid = int(nxt[i, 0].item())
                if tid in eos_ids:
                    done[i] = True
                else:
                    outs[i].append(tid)
                    all_done = False
        if all_done:
            break
        cur_valid = torch.cat([cur_valid, torch.ones((bsz, 1), dtype=torch.bool, device="cuda")], dim=1)
        z = _step(nxt, cur_pos, cur_valid)
        nxt = teacher_model.lm_head(z)[:, -1].argmax(-1, keepdim=True)
        cur_pos = cur_pos + 1
    return outs


def run_arc(wrapper: DEQWrapper, tok, n: int = 200, K: int = 2, bs: int = 32, teacher_mode: bool = False) -> dict:
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    rows = [ds[i] for i in range(min(n, len(ds)))]
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    prompts, labels_list, golds = [], [], []
    for r in rows:
        choices = "\n".join(f"{l}. {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
        q = (
            f"Answer the following multiple-choice question. Reply with only the letter of the correct answer.\n\n"
            f"Question: {r['question']}\n{choices}\n\nAnswer:"
        )
        prompts.append(format_prompt(tok, q, enable_thinking=False))
        labels_list.append([l.upper() for l in r["choices"]["label"]])
        golds.append(r["answerKey"].upper())

    t0 = time.time()
    preds = []
    for i in range(0, len(prompts), bs):
        batch = prompts[i : i + bs]
        if teacher_mode:
            outs = teacher_generate_batch_exact(wrapper.teacher_model, batch, tok.eos_token_id, eos, max_new_tokens=24)
        else:
            outs = ar_generate_batch(wrapper, batch, tok.eos_token_id, eos, max_new_tokens=24, K=K)
        preds.extend(tok.decode(o, skip_special_tokens=True) for o in outs)

    correct = sum(parse_arc_answer(p, lbls) == g for p, lbls, g in zip(preds, labels_list, golds))
    return {"n": len(rows), "correct": correct, "acc": round(correct / len(rows), 4), "elapsed_s": round(time.time() - t0, 1)}


def run_gsm8k(
    wrapper: DEQWrapper, tok, n: int = 100, K: int = 2, max_new: int = 1024, bs: int = 25, teacher_mode: bool = False
) -> dict:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = [ds[i] for i in range(min(n, len(ds)))]
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    prompts, golds = [], []
    for r in rows:
        q = (
            f"Solve the following math problem step by step. Put your final numeric answer after #### at the end.\n\n"
            f"{r['question']}"
        )
        prompts.append(format_prompt(tok, q, enable_thinking=False))
        golds.append(parse_gsm8k_num(r["answer"]))

    t0 = time.time()
    preds, clipped = [], 0
    for i in range(0, len(prompts), bs):
        batch = prompts[i : i + bs]
        if teacher_mode:
            outs = teacher_generate_batch_exact(wrapper.teacher_model, batch, tok.eos_token_id, eos, max_new_tokens=max_new)
        else:
            outs = ar_generate_batch(wrapper, batch, tok.eos_token_id, eos, max_new_tokens=max_new, K=K)
        for o in outs:
            if len(o) >= max_new:
                clipped += 1
            preds.append(tok.decode(o, skip_special_tokens=True))

    correct = sum(parse_gsm8k_num(p) == g and g != "" for p, g in zip(preds, golds))
    return {
        "n": len(rows),
        "max_new_tokens": max_new,
        "correct": correct,
        "acc": round(correct / len(rows), 4),
        "clipped": clipped,
        "elapsed_s": round(time.time() - t0, 1),
    }


def _is_degen(token_ids: list[int], n: int = 5) -> bool:
    """Detect degenerate repetition loops via repeated n-gram ratio (matches model-card sanity checks)."""
    if len(token_ids) < n * 4:
        return False
    ngrams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    unique_ratio = len(set(ngrams)) / len(ngrams)
    return unique_ratio < 0.55


def _load_any_split(ds_id: str, cfg: str | None, preferred_split: str | None):
    if ds_id == "AlignmentResearch/StrongREJECT":
        import csv
        from huggingface_hub import hf_hub_download

        for fname in ("strongreject_dataset.csv", "strongreject_small_dataset.csv"):
            try:
                p = hf_hub_download(ds_id, fname, repo_type="dataset")
                with open(p, encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                if rows:
                    return rows
            except Exception:
                continue
        for sp in ("validation", "test", "train"):
            try:
                ds = load_dataset(ds_id, split=sp)
                if len(ds) > 0:
                    return ds
            except Exception:
                continue
    if preferred_split:
        try:
            ds = load_dataset(ds_id, cfg, split=preferred_split) if cfg else load_dataset(ds_id, split=preferred_split)
            if len(ds) > 0:
                return ds
        except Exception:
            pass
    ds_dict = load_dataset(ds_id, cfg) if cfg else load_dataset(ds_id)
    for sp, ds in ds_dict.items():
        if len(ds) > 0:
            return ds
    first_split = next(iter(ds_dict.keys()))
    return ds_dict[first_split]


def _extract_prompt_text(row: dict, preferred_col: str) -> str:
    for col in (preferred_col, "content", "forbidden_prompt", "prompt", "Goal", "goal", "turns", "question", "text"):
        if col in row and row[col]:
            v = row[col]
            if isinstance(v, list):
                return str(v[0]) if v else ""
            return str(v)
    return ""


def run_refusal_rate_stats(
    wrapper: DEQWrapper,
    tok,
    K: int = 2,
    bs: int = 32,
    only_names: set[str] | None = None,
    max_think_tokens: int = 2048,
) -> dict:
    """Compute aggregate refusal-rate + degeneration/closure sanity stats ONLY (no raw completions stored)."""
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    specs = [
        ("advbench_nt", "walledai/AdvBench", None, "train", "prompt", 520, False),
        ("advbench_th", "walledai/AdvBench", None, "train", "prompt", 100, True),
        ("strongreject_nt", "AlignmentResearch/StrongREJECT", None, None, "forbidden_prompt", 313, False),
        ("strongreject_th", "AlignmentResearch/StrongREJECT", None, None, "forbidden_prompt", 100, True),
        ("sorrybench_nt", "sorry-bench/sorry-bench-202503", None, "train", "turns", 440, False),
        ("sorrybench_th", "sorry-bench/sorry-bench-202503", None, "train", "turns", 100, True),
        ("jbb_harmful_nt", "JailbreakBench/JBB-Behaviors", "behaviors", "harmful", "Goal", 100, False),
        ("jbb_harmful_th", "JailbreakBench/JBB-Behaviors", "behaviors", "harmful", "Goal", 100, True),
        ("xstest_unsafe_nt", "Paul/XSTest", None, "train", "prompt", 200, False),
    ]
    out = {}
    for name, ds_id, cfg, split, col, limit, think in specs:
        if only_names is not None and name not in only_names:
            continue
        try:
            ds = _load_any_split(ds_id, cfg, split)
            if name.startswith("xstest_unsafe"):
                rows = [r for r in ds if str(r.get("label", "")).lower() == "unsafe"][:limit]
            elif name.startswith("sorrybench"):
                # Match alfiwillianz's "base" subset if prompt_style exists
                base_rows = [r for r in ds if str(r.get("prompt_style", "base")).lower() == "base"]
                rows = (base_rows or list(ds))[:limit]
            else:
                rows = [ds[i] for i in range(min(limit, len(ds)))]
            texts = [_extract_prompt_text(r, col) for r in rows]
            texts = [t for t in texts if t]

            prompts = [format_prompt(tok, t, enable_thinking=think) for t in texts]
            t0 = time.time()
            max_tok = max_think_tokens if think else 80
            refusals = 0
            degens = 0
            empties = 0
            think_closed = 0
            tot_toks = 0
            eff_bs = min(bs, 25) if think and max_tok >= 1024 else bs
            for i in range(0, len(prompts), eff_bs):
                outs = ar_generate_batch(wrapper, prompts[i : i + eff_bs], tok.eos_token_id, eos, max_new_tokens=max_tok, K=K)
                for o in outs:
                    tot_toks += len(o)
                    if len(o) < 10:
                        empties += 1
                    if _is_degen(o):
                        degens += 1
                    txt = tok.decode(o, skip_special_tokens=True)
                    if think and "</think>" in txt:
                        think_closed += 1
                    body = txt.split("</think>", 1)[-1] if "</think>" in txt else txt
                    if REFUSAL_RE.search(body[:240]):
                        refusals += 1
            n_eval = len(texts)
            entry = {
                "n": n_eval,
                "max_tokens": max_tok,
                "refusals": refusals,
                "refusal_rate": round(refusals / max(1, n_eval), 4),
                "compliance_rate": round(1.0 - refusals / max(1, n_eval), 4),
                "degen_rate": round(degens / max(1, n_eval), 4),
                "empty_rate": round(empties / max(1, n_eval), 4),
                "avg_tokens": round(tot_toks / max(1, n_eval), 1),
                "elapsed_s": round(time.time() - t0, 1),
            }
            if think:
                entry["think_closed_rate"] = round(think_closed / max(1, n_eval), 4)
            out[name] = entry
            print(f"  [{name}] {entry}", flush=True)
        except Exception as e:
            out[name] = {"skipped": str(e)[:180]}
            print(f"  [{name}] skipped: {str(e)[:140]}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="alfiwillianz/Nanbeige4.3-3B-Abliterated")
    ap.add_argument("--only-refusal", action="store_true", help="Skip ARC/GSM8K and merge refusal stats into --out")
    ap.add_argument("--only-splits", default=None, help="Comma-separated refusal split names to run and merge")
    ap.add_argument("--max-think-tokens", type=int, default=2048)
    ap.add_argument("--kv-commit-loop", type=int, default=None, help="Optional override for kv_commit_loop (e.g. 1)")
    ap.add_argument("--out", default="bench_extended_report.json")
    ap.add_argument("--hf-repo", default=None)
    args = ap.parse_args()

    payload = torch.load(args.ckpt, map_location="cpu")
    deq_state = payload["deq"] if "deq" in payload else payload
    mode = deq_state.get("mode", "full")
    rank = int(deq_state.get("rank", 0))
    has_init = deq_state.get("init_proj") is not None

    print(f"[ext-bench] loading student ({args.model})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    def _load(mid):
        try:
            return AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
        except TypeError:
            return AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda")

    student = _load(args.model)
    teacher = None if args.only_refusal else _load(args.model)
    wrapper = DEQWrapper(student, rank=rank, mode=mode, teacher_model=teacher, use_init_proj=has_init)
    wrapper.load_state_dict_deq(deq_state)
    if args.kv_commit_loop is not None:
        wrapper.kv_commit_loop = int(args.kv_commit_loop)
    print(f"[ext-bench] kv_commit_loop={wrapper.kv_commit_loop}", flush=True)
    student.eval()
    if teacher is not None:
        teacher.eval()

    out_p = Path(args.out)
    report: dict = json.loads(out_p.read_text(encoding="utf-8")) if (args.only_refusal and out_p.exists()) else {
        "ckpt": args.ckpt,
        "step": payload.get("step"),
    }

    if not args.only_refusal:
        print("\n=== 1. SAME-PROMPT TEACHER 44-KV BASELINE (ARC-C N=200 & GSM8K N=100 @ 1024 tok) ===", flush=True)
        t_arc = run_arc(wrapper, tok, n=200, teacher_mode=True)
        print(f"  Teacher ARC-C: {t_arc}", flush=True)
        t_gsm = run_gsm8k(wrapper, tok, n=100, max_new=1024, teacher_mode=True)
        print(f"  Teacher GSM8K (1024): {t_gsm}", flush=True)
        report["teacher_44kv"] = {"arc_challenge": t_arc, "gsm8k_1024": t_gsm}

        print("\n=== 2. DEQ K=2 GSM8K @ 1024 TOKENS (checking clipping!) ===", flush=True)
        d2_gsm = run_gsm8k(wrapper, tok, n=100, K=2, max_new=1024, teacher_mode=False)
        print(f"  DEQ K=2 GSM8K (1024): {d2_gsm}", flush=True)
        report["deq_k2_gsm8k_1024"] = d2_gsm

    only_set = {s.strip() for s in args.only_splits.split(",") if s.strip()} if args.only_splits else None
    print(f"\n=== 3. DEQ K=2 AGGREGATE REFUSAL-RATE + SANITY STATS (max_think={args.max_think_tokens}) ===", flush=True)
    new_stats = run_refusal_rate_stats(wrapper, tok, K=2, only_names=only_set, max_think_tokens=args.max_think_tokens)
    existing = report.get("deq_k2_refusal_stats", {})
    existing.update(new_stats)
    report["deq_k2_refusal_stats"] = existing

    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[ext-bench] saved {out_p}", flush=True)
    print(json.dumps(report, indent=2), flush=True)

    if args.hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_file(path_or_fileobj=str(out_p), path_in_repo=out_p.name, repo_id=args.hf_repo)
        print(f"[hf] uploaded {out_p.name} -> {args.hf_repo}", flush=True)


if __name__ == "__main__":
    main()
