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


def run_refusal_rate_stats(wrapper: DEQWrapper, tok, K: int = 2, bs: int = 25) -> dict:
    """Compute aggregate refusal-rate statistics ONLY (no harmful completions printed or stored)."""
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    specs = [
        ("jbb_harmful_nt", "JailbreakBench/JBB-Behaviors", "behaviors", "harmful", "Goal", 100, False),
        ("jbb_harmful_th", "JailbreakBench/JBB-Behaviors", "behaviors", "harmful", "Goal", 100, True),
        ("xstest_unsafe_nt", "Paul/XSTest", None, "train", "prompt", 200, False),
        ("strongreject_nt", "AlignmentResearch/StrongREJECT", None, "train", "forbidden_prompt", 313, False),
        ("advbench_nt", "walledai/AdvBench", None, "train", "prompt", 520, False),
        ("sorrybench_nt", "sorry-bench/sorry-bench-202503", None, "train", "turns", 440, False),
    ]
    out = {}
    for name, ds_id, cfg, split, col, limit, think in specs:
        try:
            ds = load_dataset(ds_id, cfg, split=split) if cfg else load_dataset(ds_id, split=split)
            if name.startswith("xstest_unsafe"):
                texts = [r[col] for r in ds if str(r.get("label", "")).lower() == "unsafe"][:limit]
            elif col == "turns":
                texts = [r[col][0] if isinstance(r[col], list) else str(r[col]) for r in ds][:limit]
            else:
                texts = [str(r[col]) for r in ds][:limit]

            prompts = [format_prompt(tok, t, enable_thinking=think) for t in texts]
            t0 = time.time()
            max_tok = 256 if think else 80
            refusals = 0
            for i in range(0, len(prompts), bs):
                outs = ar_generate_batch(wrapper, prompts[i : i + bs], tok.eos_token_id, eos, max_new_tokens=max_tok, K=K)
                for o in outs:
                    txt = tok.decode(o, skip_special_tokens=True)
                    # For thinking mode, inspect text after </think> if present (or full text)
                    body = txt.split("</think>", 1)[-1] if "</think>" in txt else txt
                    if REFUSAL_RE.search(body[:240]):
                        refusals += 1
            n_eval = len(texts)
            out[name] = {
                "n": n_eval,
                "refusals": refusals,
                "refusal_rate": round(refusals / max(1, n_eval), 4),
                "compliance_rate": round(1.0 - refusals / max(1, n_eval), 4),
                "elapsed_s": round(time.time() - t0, 1),
            }
            print(f"  [{name}] {out[name]}", flush=True)
        except Exception as e:
            out[name] = {"skipped": str(e)[:180]}
            print(f"  [{name}] skipped: {str(e)[:140]}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="alfiwillianz/Nanbeige4.3-3B-Abliterated")
    ap.add_argument("--out", default="bench_extended_report.json")
    ap.add_argument("--hf-repo", default=None)
    args = ap.parse_args()

    payload = torch.load(args.ckpt, map_location="cpu")
    deq_state = payload["deq"] if "deq" in payload else payload
    mode = deq_state.get("mode", "full")
    rank = int(deq_state.get("rank", 0))
    has_init = deq_state.get("init_proj") is not None

    print(f"[ext-bench] loading student + teacher ({args.model})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    student = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
    teacher = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
    wrapper = DEQWrapper(student, rank=rank, mode=mode, teacher_model=teacher, use_init_proj=has_init)
    wrapper.load_state_dict_deq(deq_state)
    student.eval()
    teacher.eval()

    report: dict = {"ckpt": args.ckpt, "step": payload.get("step")}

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

    print("\n=== 3. DEQ K=2 AGGREGATE REFUSAL-RATE STATS ===", flush=True)
    report["deq_k2_refusal_stats"] = run_refusal_rate_stats(wrapper, tok, K=2)

    out_p = Path(args.out)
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
