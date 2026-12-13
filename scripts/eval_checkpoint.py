"""Evaluate a saved DEQ checkpoint (true AR 22-layer single-KV PPL/KL, Lipschitz, generations)."""

from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanbeige_deq.data import load_wikitext_eval
from nanbeige_deq.eval import eval_ar_single_kv
from nanbeige_deq.model import DEQWrapper


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default=None, help="Override base model id")
    ap.add_argument("--gen-tokens", type=int, default=80)
    args = ap.parse_args()

    payload = torch.load(args.ckpt, map_location="cpu")
    deq_state = payload["deq"] if "deq" in payload else payload
    model_id = args.model or payload.get("model") or "alfiwillianz/Nanbeige4.3-3B-Abliterated"
    mode = deq_state.get("mode", "lora")
    rank = int(deq_state.get("rank", 32))
    has_init_proj = deq_state.get("init_proj") is not None

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, dtype=torch.bfloat16
    ).to("cuda")
    teacher = (
        AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
        if mode == "full"
        else None
    )
    wrapper = DEQWrapper(model, rank=rank, mode=mode, teacher_model=teacher, use_init_proj=has_init_proj)
    wrapper.load_state_dict_deq(deq_state)

    val_chunks = load_wikitext_eval(tok, seq_len=256, n_chunks=12)
    report = eval_ar_single_kv(wrapper, val_chunks, depths=(1, 2, 3, 4, 6))
    print(json.dumps(report, indent=2))

    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    for prompt in [
        "Explain Bayes' theorem in two short sentences.",
        "Write a short Python function to check if a number is prime.",
    ]:
        s = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        pids = tok(s, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
        print(f"\nPROMPT: {prompt}")
        for K in (2, 3, 4):
            ids = wrapper.ar_generate(pids, max_new_tokens=args.gen_tokens, K=K, eos_ids=eos)
            print(f"  [AR deq_kv K={K}] {tok.decode(ids, skip_special_tokens=True).replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
