"""Merge LoRA weights into clean bf16 safetensors + save DEQ U(x) & beta_logit."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanbeige_deq.model import DEQWrapper


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--push-repo", default=None)
    args = ap.parse_args()

    payload = torch.load(args.ckpt, map_location="cpu")
    deq_state = payload["deq"] if "deq" in payload else payload
    model_id = args.model or payload.get("model") or "alfiwillianz/Nanbeige4.3-3B-Abliterated"
    mode = deq_state.get("mode", "lora")
    rank = int(deq_state.get("rank", 32))
    has_init_proj = deq_state.get("init_proj") is not None

    print(f"[merge] loading base {model_id} (mode={mode}, rank={rank})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, dtype=torch.bfloat16
    )
    wrapper = DEQWrapper(model, rank=rank, mode=mode, use_init_proj=has_init_proj)
    wrapper.load_state_dict_deq(deq_state)
    wrapper.merge_lora_into_base()
    model.to(torch.bfloat16)
    for m in model.modules():
        if hasattr(m, "_tied_weights_keys") and isinstance(m._tied_weights_keys, list):
            m._tied_weights_keys = {}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(out)
    torch.save(
        {
            "u_proj": wrapper.u_proj.state_dict(),
            "init_proj": wrapper.init_proj.state_dict() if wrapper.init_proj is not None else None,
            "beta_logit": wrapper.beta_logit.detach().cpu(),
        },
        out / "deq_extras.pt",
    )
    meta = {
        "base_model": model_id,
        "deq_map": "z_{k+1} = (1 - beta) * z_k + beta * Norm(F_W(z_k; KV_shared) + U(x))",
        "kv_layers": model.config.num_hidden_layers,
        "beta_mean": float(torch.sigmoid(wrapper.beta_logit).mean().item()),
        "source_step": payload.get("step"),
    }
    (out / "deq_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[merge] exported clean merged weights + deq_extras.pt to {out}", flush=True)

    if args.push_repo:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(args.push_repo, private=True, exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.push_repo)
        print(f"[merge] pushed to https://huggingface.co/{args.push_repo}", flush=True)


if __name__ == "__main__":
    main()
