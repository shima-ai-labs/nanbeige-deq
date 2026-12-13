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


def build_mixed_train_chunks(
    tok,
    seq_len: int = 512,
    total_tokens: int = 20_000_000,
    seed: int = 42,
) -> list[torch.Tensor]:
    """
    Build packed training chunks across:
      - ~35% prose (FineWeb-Edu sample-10BT streaming, fallback WikiText-103/2)
      - ~30% full chat & reasoning completions (OpenThoughts / SmolTalk / UltraChat)
      - ~20% code & math (MetaMathQA / OpenCodeInstruct / GSM8K)
      - ~15% tool-calling (Glaive / xLAM fallback to chat)
    All completions include FULL assistant turns (never dangling </think> prompts).
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    target_chunks = max(64, total_tokens // seq_len)
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
    buckets: list[torch.Tensor] = []

    # 1. Prose (~30%)
    n_prose = int(target_chunks * 0.30)
    try:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        prose = _pack_ids((tok(x["text"], add_special_tokens=False).input_ids + eos for x in ds if x.get("text")), seq_len, n_prose)
        print(f"[data] prose (fineweb-edu): {len(prose)} chunks", flush=True)
    except Exception as e:
        print(f"[data] fineweb-edu fallback to wikitext-2 ({e})", flush=True)
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        prose = _pack_ids((tok(x["text"], add_special_tokens=False).input_ids + eos for x in ds if x["text"].strip()), seq_len, n_prose)
    buckets.extend(prose)

    # 2. Full Chat + Thinking traces (~25%, split 50/50 non-think chat + <think> reasoning)
    n_chat = int(target_chunks * 0.25)
    chat_chunks: list[torch.Tensor] = []
    for ds_name, cfg_name, split, mode, cap in [
        ("HuggingFaceTB/smoltalk", "all", "train", "messages", n_chat // 2),
        ("open-thoughts/OpenThoughts-114k", None, "train", "openthoughts", n_chat - n_chat // 2),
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

    # 3. Math (~15%)
    n_math = int(target_chunks * 0.15)
    math_chunks: list[torch.Tensor] = []
    for ds_name, cfg_name, q_key, a_key in [
        ("meta-math/MetaMathQA", None, "query", "response"),
        ("openai/gsm8k", "main", "question", "answer"),
    ]:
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

            got = _pack_ids(_iter_qa(), seq_len, n_math - len(math_chunks))
            math_chunks.extend(got)
            print(f"[data] math ({ds_name}): +{len(got)} chunks", flush=True)
        except Exception as e:
            print(f"[data] skipped {ds_name}: {e}", flush=True)
    buckets.extend(math_chunks)

    # 3b. Code (~15%)
    n_code = int(target_chunks * 0.15)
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
