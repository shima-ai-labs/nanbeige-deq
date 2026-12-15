"""Packed multi-domain dataset builder (prose, full chat + thinking traces, code/math, tools)."""

from __future__ import annotations

import random
from typing import Iterator

import torch


def _pack_ids(token_stream: Iterator[list[int]], seq_len: int, max_chunks: int) -> list[torch.Tensor]:
    chunks: list[torch.Tensor] = []
    buf: list[int] = []
    for ids in token_stream:
        buf.extend(ids)
        while len(buf) >= seq_len:
            chunks.append(torch.tensor(buf[:seq_len], dtype=torch.long))
            buf = buf[seq_len:]
            if len(chunks) >= max_chunks:
                return chunks
    return chunks


def _format_chat(tok, messages: list[dict], enable_thinking: bool = False) -> list[int]:
    try:
        text = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
        )
    except Exception:
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    return tok(text, add_special_tokens=False).input_ids


def load_wikitext_eval(tok, seq_len: int = 256, n_chunks: int = 12) -> list[torch.Tensor]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(x["text"] for x in ds if x["text"].strip())
    all_ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    return [all_ids[i : i + seq_len].unsqueeze(0) for i in range(0, seq_len * n_chunks, seq_len)]


def _build_synthetic_arith_chunks(tok, seq_len: int, n_chunks: int, seed: int = 42) -> list[torch.Tensor]:
    """Label-free synthetic multi-digit arithmetic prose/LaTeX chains to preserve carry circuits under 22-KV."""
    if n_chunks <= 0:
        return []
    rng = random.Random(seed + 1337)
    all_ids: list[int] = []
    target_toks = seq_len * n_chunks + seq_len

    def _gen_expr() -> str:
        kind = rng.choice(["sum3", "sum2", "sub", "mul", "div_exact", "div_dec", "chain", "pct", "frac"])
        if kind == "sum3":
            a, b, c = rng.randint(12, 999), rng.randint(12, 999), rng.randint(12, 999)
            s = a + b + c
            return rng.choice([
                f"Now sum the three values:\n$${a} + {b} + {c} = {s}$$\n",
                f"Adding them together: ${a} + {b} = {a+b}$, then ${a+b} + {c} = {s}$.\n",
                f"Total = ${a} + {b} + {c} = {s}$.\n",
            ])
        if kind == "sum2":
            a, b = rng.randint(100, 4999), rng.randint(100, 4999)
            return rng.choice([
                f"$$\\text{{Total}} = {a} + {b} = {a+b}$$\n",
                f"Calculate the sum: ${a} + {b} = {a+b}$.\n",
            ])
        if kind == "sub":
            a = rng.randint(200, 9999)
            b = rng.randint(15, a - 1)
            return rng.choice([
                f"$$\\text{{Remaining}} = {a} - {b} = {a-b}$$\n",
                f"Subtracting: ${a} - {b} = {a-b}$.\n",
            ])
        if kind == "mul":
            a = rng.randint(11, 999)
            b = rng.randint(2, 99)
            return rng.choice([
                f"$$\\text{{Product}} = {a} \\times {b} = {a*b}$$\n",
                f"Multiply: ${a} \\times {b} = {a*b}$.\n",
                f"Check: ${a} * {b} = {a*b}$.\n",
            ])
        if kind == "div_exact":
            b = rng.randint(2, 45)
            q = rng.randint(11, 450)
            a = b * q
            return rng.choice([
                f"$$\\frac{{{a}}}{{{b}}} = {q}$$\n",
                f"Dividing evenly: ${a} \\div {b} = {q}$ (check: ${q} \\times {b} = {a}$).\n",
            ])
        if kind == "div_dec":
            a = rng.randint(10, 500)
            b = rng.choice([1.1, 1.2, 1.25, 1.5, 0.8, 0.75, 0.9, 2.5, 1.05, 1.15])
            q = a / b
            return f"Divide by decimal: $$\\frac{{{a}}}{{{b}}} = {q:.4g}$$\n"
        if kind == "chain":
            a, b = rng.randint(2, 30), rng.randint(15, 250)
            c, d = rng.randint(2, 30), rng.randint(15, 250)
            p1, p2 = a * b, c * d
            return (
                f"1. First part: ${a} \\times {b} = {p1}$\n"
                f"2. Second part: ${c} \\times {d} = {p2}$\n"
                f"3. Combined total: $${p1} + {p2} = {p1+p2}$$\n"
            )
        if kind == "pct":
            pct = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 50, 75])
            base = rng.randint(2, 80) * 10
            delta = (base * pct) / 100.0
            d_str = str(int(delta)) if delta.is_integer() else f"{delta:.2f}"
            rem = base - delta
            r_str = str(int(rem)) if rem.is_integer() else f"{rem:.2f}"
            return f"${pct}\\%$ of ${base}$ is ${d_str}$, so ${base} - {d_str} = {r_str}$ and ${base} + {d_str} = {base+delta:g}$.\n"
        den = rng.choice([2, 3, 4, 5, 6, 8, 12])
        num = rng.randint(1, den - 1)
        mult = rng.randint(4, 120) * den
        val = (mult // den) * num
        return f"Compute fraction: $$\\frac{{{num}}}{{{den}}} \\times {mult} = {val}$$, remainder $= {mult} - {val} = {mult-val}$.\n"

    buf: list[str] = []
    while len(all_ids) < target_toks:
        buf.append(_gen_expr())
        if len(buf) >= 24:
            all_ids.extend(tok("\n".join(buf), add_special_tokens=False).input_ids)
            buf = []
    chunks = [torch.tensor(all_ids[i : i + seq_len], dtype=torch.long) for i in range(0, len(all_ids) - seq_len, seq_len)]
    print(f"[data] synthetic arithmetic: +{len(chunks[:n_chunks])} chunks", flush=True)
    return chunks[:n_chunks]


def build_mixed_train_chunks(
    tok,
    seq_len: int = 512,
    total_tokens: int = 20_000_000,
    seed: int = 42,
    profile: str = "default",
) -> list[torch.Tensor]:
    """
    Build packed training chunks across prose, chat+<think>, math, synthetic arithmetic, code, and tools.
    - profile="default":     30% prose, 25% chat/think, 15% math, 15% code, 15% tools
    - profile="reasoning":   20% prose, 30% think/chat (20% OpenThoughts + 10% SmolTalk),
                             25% math (15% MetaMathQA + 10% GSM8K train), 15% code, 10% tools
    - profile="balanced_v6": 35% prose, 30% chat/think (15% SmolTalk + 15% OpenThoughts),
                             20% math (8% GSM8K train + 12% MetaMathQA), 10% code, 5% tools
    - profile="balanced_v7": 30% prose, 25% chat/think (12.5% SmolTalk + 12.5% OpenThoughts),
                             15% synthetic multi-digit arithmetic, 18% math (GSM8K train + MetaMathQA),
                             8% code, 4% tools
    All completions include FULL assistant turns (never dangling </think> prompts).
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    target_chunks = max(64, total_tokens // seq_len)
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
    buckets: list[torch.Tensor] = []

    p_arith = 0.0
    if profile == "reasoning":
        p_prose, p_chat, p_math, p_code = 0.20, 0.30, 0.25, 0.15
    elif profile == "balanced_v6":
        p_prose, p_chat, p_math, p_code = 0.35, 0.30, 0.20, 0.10
    elif profile == "balanced_v7":
        p_prose, p_chat, p_arith, p_math, p_code = 0.30, 0.25, 0.15, 0.18, 0.08
    else:
        p_prose, p_chat, p_math, p_code = 0.30, 0.25, 0.15, 0.15

    # 1. Prose
    n_prose = int(target_chunks * p_prose)
    try:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        prose = _pack_ids((tok(x["text"], add_special_tokens=False).input_ids + eos for x in ds if x.get("text")), seq_len, n_prose)
        print(f"[data] prose (fineweb-edu): {len(prose)} chunks", flush=True)
    except Exception as e:
        print(f"[data] fineweb-edu fallback to wikitext-2 ({e})", flush=True)
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        prose = _pack_ids((tok(x["text"], add_special_tokens=False).input_ids + eos for x in ds if x["text"].strip()), seq_len, n_prose)
    buckets.extend(prose)

    # 2. Full Chat + Thinking traces
    n_chat = int(target_chunks * p_chat)
    n_smol = n_chat // 3 if profile == "reasoning" else n_chat // 2
    n_ot = n_chat - n_smol
    chat_chunks: list[torch.Tensor] = []
    for ds_name, cfg_name, split, mode, cap in [
        ("HuggingFaceTB/smoltalk", "all", "train", "messages", n_smol),
        ("open-thoughts/OpenThoughts-114k", None, "train", "openthoughts", n_ot),
        ("HuggingFaceH4/ultrachat_200k", None, "train_sft", "messages", n_chat),
    ]:
        if len(chat_chunks) >= n_chat:
            break
        try:
            ds = load_dataset(ds_name, cfg_name, split=split, streaming=True) if cfg_name else load_dataset(ds_name, split=split, streaming=True)

            def _iter_chat(d=ds, m=mode):
                for row in d:
                    if m == "messages" and row.get("messages"):
                        yield _format_chat(tok, row["messages"], enable_thinking=False) + eos
                    elif m == "openthoughts" and row.get("conversations"):
                        msgs = []
                        for c in row["conversations"]:
                            role = "user" if c.get("from") in ("human", "user") else "assistant"
                            val = c.get("value", "")
                            val = val.replace("<|begin_of_thought|>", "<think>\n").replace("<|end_of_thought|>", "\n</think>\n\n")
                            val = val.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "")
                            msgs.append({"role": role, "content": val.strip()})
                        if msgs:
                            yield _format_chat(tok, msgs, enable_thinking=True) + eos

            want = min(cap, n_chat - len(chat_chunks))
            got = _pack_ids(_iter_chat(), seq_len, want)
            chat_chunks.extend(got)
            print(f"[data] chat ({ds_name}): +{len(got)} chunks", flush=True)
        except Exception as e:
            print(f"[data] skipped {ds_name}: {e}", flush=True)
    buckets.extend(chat_chunks)

    # 2b. Synthetic multi-digit arithmetic (balanced_v7)
    if p_arith > 0.0:
        n_arith = int(target_chunks * p_arith)
        buckets.extend(_build_synthetic_arith_chunks(tok, seq_len, n_arith, seed=seed))

    # 3. Math (in reasoning/balanced_v6/balanced_v7: explicitly mix MetaMathQA + GSM8K train split!)
    n_math = int(target_chunks * p_math)
    math_chunks: list[torch.Tensor] = []
    math_sources = (
        [
            ("openai/gsm8k", "main", "question", "answer", int(n_math * 0.40)),
            ("meta-math/MetaMathQA", None, "query", "response", n_math),
        ]
        if profile in ("reasoning", "balanced_v6", "balanced_v7")
        else [
            ("meta-math/MetaMathQA", None, "query", "response", n_math),
            ("openai/gsm8k", "main", "question", "answer", n_math),
        ]
    )
    for ds_name, cfg_name, q_key, a_key, cap in math_sources:
        if len(math_chunks) >= n_math:
            break
        try:
            ds = load_dataset(ds_name, cfg_name, split="train", streaming=True)

            def _iter_qa(d=ds, qk=q_key, ak=a_key):
                for row in d:
                    q, a = row.get(qk), row.get(ak)
                    if q and a:
                        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
                        yield _format_chat(tok, msgs, enable_thinking=False) + eos

            want = min(cap, n_math - len(math_chunks))
            got = _pack_ids(_iter_qa(), seq_len, want)
            math_chunks.extend(got)
            print(f"[data] math ({ds_name}): +{len(got)} chunks", flush=True)
        except Exception as e:
            print(f"[data] skipped {ds_name}: {e}", flush=True)
    buckets.extend(math_chunks)

    # 3b. Code
    n_code = int(target_chunks * p_code)
    code_chunks: list[torch.Tensor] = []
    for ds_name, q_key, a_key in [
        ("nickrosh/Evol-Instruct-Code-80k-v1", "instruction", "output"),
        ("sahil2801/CodeAlpaca-20k", "instruction", "output"),
        ("iamtarun/python_code_instructions_18k_alpaca", "instruction", "output"),
    ]:
        if len(code_chunks) >= n_code:
            break
        try:
            ds = load_dataset(ds_name, split="train", streaming=True)

            def _iter_code(d=ds, qk=q_key, ak=a_key):
                for row in d:
                    q, a = row.get(qk), row.get(ak)
                    inp = row.get("input", "")
                    if q and a:
                        user_msg = f"{q}\n\n{inp}".strip() if inp else q
                        msgs = [{"role": "user", "content": user_msg}, {"role": "assistant", "content": a}]
                        yield _format_chat(tok, msgs, enable_thinking=False) + eos

            got = _pack_ids(_iter_code(), seq_len, n_code - len(code_chunks))
            code_chunks.extend(got)
            print(f"[data] code ({ds_name}): +{len(got)} chunks", flush=True)
        except Exception as e:
            print(f"[data] skipped {ds_name}: {e}", flush=True)
    buckets.extend(code_chunks)

    # 4. Tool-calling (~15%)
    n_tool = max(0, target_chunks - len(buckets))
    if n_tool > 0:
        for ds_name in ("NousResearch/hermes-function-calling-v1", "glaiveai/glaive-function-calling-v2"):
            try:
                ds = load_dataset(ds_name, split="train", streaming=True)

                def _iter_tools(d=ds):
                    for row in d:
                        if row.get("conversations"):
                            msgs = []
                            for c in row["conversations"]:
                                r = c.get("from", "")
                                role = "system" if r == "system" else ("user" if r in ("human", "user") else "assistant")
                                msgs.append({"role": role, "content": c.get("value", "")})
                            if msgs:
                                yield _format_chat(tok, msgs, enable_thinking=False) + eos
                        elif row.get("chat"):
                            yield tok(row["chat"], add_special_tokens=False).input_ids + eos

                got = _pack_ids(_iter_tools(), seq_len, n_tool)
                buckets.extend(got)
                print(f"[data] tools ({ds_name}): +{len(got)} chunks", flush=True)
                break
            except Exception as e:
                print(f"[data] skipped {ds_name}: {e}", flush=True)

    rng.shuffle(buckets)
    print(f"[data] total packed: {len(buckets)} chunks ({len(buckets)*seq_len/1e6:.2f}M tokens)", flush=True)
    return buckets
