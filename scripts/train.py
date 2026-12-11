"""Resumable Restoring-Spring DEQ trainer (tuned for 96 GB RTX 6000 / A100)."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanbeige_deq.data import build_mixed_train_chunks, load_wikitext_eval
from nanbeige_deq.eval import eval_ar_single_kv, eval_parallel_depths
from nanbeige_deq.losses import SpringLossConfig, compute_spring_losses
from nanbeige_deq.model import DEQWrapper


def load_model_cuda(model_id: str):
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, dtype=torch.bfloat16
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=torch.bfloat16
        )
    return model.to("cuda")


def maybe_pull_latest_hf(out_dir: Path, hf_repo: str | None) -> Path | None:
    if not hf_repo:
        return None
    token = os.environ.get("HF_TOKEN")
    if not token:
        return None
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi(token=token)
        files = [f for f in api.list_repo_files(hf_repo) if f.startswith("checkpoints/step_") and f.endswith(".pt")]
        if not files:
            return None
        latest_remote = sorted(files)[-1]
        print(f"[hf] pulling latest checkpoint {latest_remote} from {hf_repo}...", flush=True)
        dl = hf_hub_download(repo_id=hf_repo, filename=latest_remote, token=token, local_dir=str(out_dir / "_hf_dl"))
        return Path(dl)
    except Exception as e:
        print(f"[hf] no remote checkpoint pulled ({e})", flush=True)
        return None


def maybe_push_hf(local_path: Path, hf_repo: str | None, path_in_repo: str) -> None:
    if not hf_repo:
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[hf] HF_TOKEN not set; skipping checkpoint upload", flush=True)
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(hf_repo, private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(local_path), path_in_repo=path_in_repo, repo_id=hf_repo)
        print(f"[hf] backed up {path_in_repo} -> {hf_repo}", flush=True)
    except Exception as e:
        print(f"[hf] backup failed (non-fatal): {e}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="alfiwillianz/Nanbeige4.3-3B-Abliterated")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--total-tokens", type=int, default=20_000_000)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--optimizer", choices=("adamw", "muon"), default="muon")
    ap.add_argument("--scheduler", choices=("onecycle", "cosine"), default="onecycle")
    ap.add_argument("--pct-start", type=float, default=0.05)
    ap.add_argument("--ckpt-mode", choices=("none", "loop", "layer"), default="loop")
    ap.add_argument("--w-kl", type=float, default=1.0)
    ap.add_argument("--w-hid", type=float, default=0.2)
    ap.add_argument("--w-drift", type=float, default=0.1)
    ap.add_argument("--w-spring", type=float, default=0.25)
    ap.add_argument("--spring-sigma", type=float, default=0.20)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--hf-repo", default=None, help="Optional private HF repo for periodic checkpoint backup")
    ap.add_argument("--skip-final-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[init] loading {args.model}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = load_model_cuda(args.model)
    wrapper = DEQWrapper(model, rank=args.rank)
    trainable = wrapper.trainable_parameters()
    print(f"[init] trainable params: {sum(p.numel() for p in trainable)/1e6:.2f}M (r={args.rank})", flush=True)

    if args.optimizer == "muon":
        p2d = [p for p in trainable if p.ndim == 2]
        p1d = [p for p in trainable if p.ndim != 2]
        opts = [
            torch.optim.Muon(p2d, lr=args.lr, weight_decay=0.01, momentum=0.95, nesterov=True, adjust_lr_fn="match_rms_adamw"),
            torch.optim.AdamW(p1d, lr=min(args.lr, 1e-4), weight_decay=0.0),
        ]
    else:
        opts = [torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)]

    if args.scheduler == "onecycle":
        scheds = [
            torch.optim.lr_scheduler.OneCycleLR(
                o, max_lr=o.defaults["lr"], total_steps=args.steps,
                pct_start=args.pct_start, anneal_strategy="cos",
                div_factor=10.0, final_div_factor=25.0,
            )
            for o in opts
        ]
    else:
        scheds = [
            torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=args.steps, eta_min=o.defaults["lr"] * 0.05)
            for o in opts
        ]

    start_step = 0
    resume_path = Path(args.resume) if args.resume else (out_dir / "latest.pt")
    if not resume_path.exists():
        pulled = maybe_pull_latest_hf(out_dir, args.hf_repo)
        if pulled is not None:
            resume_path = pulled
    if resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu")
        wrapper.load_state_dict_deq(ckpt["deq"])
        if "opts" in ckpt and len(ckpt["opts"]) == len(opts):
            for o, sd in zip(opts, ckpt["opts"]):
                o.load_state_dict(sd)
        elif "opt" in ckpt and len(opts) == 1:
            opts[0].load_state_dict(ckpt["opt"])
        if "scheds" in ckpt and len(ckpt["scheds"]) == len(scheds):
            for s, sd in zip(scheds, ckpt["scheds"]):
                s.load_state_dict(sd)
        elif "sched" in ckpt and len(scheds) == 1:
            scheds[0].load_state_dict(ckpt["sched"])
        start_step = int(ckpt.get("step", 0))
        print(f"[resume] restored from {resume_path} at step {start_step}", flush=True)

    train_chunks = build_mixed_train_chunks(tok, seq_len=args.seq_len, total_tokens=args.total_tokens, seed=args.seed)
    val_chunks = load_wikitext_eval(tok, seq_len=256, n_chunks=12)

    loss_cfg = SpringLossConfig(
        w_kl=args.w_kl,
        w_hid=args.w_hid,
        w_drift=args.w_drift,
        w_spring=args.w_spring,
        spring_sigma=args.spring_sigma,
        ckpt_mode=args.ckpt_mode,
    )

    metrics_path = out_dir / "metrics.jsonl"

    def log_metric(record: dict) -> None:
        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(record) + "\n")

    if start_step == 0:
        p0 = eval_parallel_depths(wrapper, val_chunks)
        b0 = torch.sigmoid(wrapper.beta_logit).mean().item()
        print(f"[STEP 0] beta={b0:.3f} | {p0}", flush=True)
        log_metric({"type": "eval", "step": 0, "beta_mean": b0, "depths": {str(k): v for k, v in p0.items()}})

    toks_per_step = args.batch_size * args.grad_accum * args.seq_len
    for step in range(start_step + 1, args.steps + 1):
        for o in opts:
            o.zero_grad()
        acc = {"loss": 0.0, "kl": 0.0, "hid": 0.0, "drift": 0.0, "spring": 0.0}

        for _ in range(args.grad_accum):
            batch = torch.stack([random.choice(train_chunks) for _ in range(args.batch_size)], dim=0).to("cuda")
            loss, m = compute_spring_losses(wrapper, batch, loss_cfg)
            (loss / args.grad_accum).backward()
            for k in acc:
                acc[k] += m[k] / args.grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        for o, s in zip(opts, scheds):
            o.step()
            s.step()

        elapsed = time.time() - t0
        tok_s = ((step - start_step) * toks_per_step) / max(elapsed, 1e-3)
        vram_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        b_mean = torch.sigmoid(wrapper.beta_logit).mean().item()
        lr_now = scheds[0].get_last_lr()[0]

        log_metric({
            "type": "step",
            "step": step,
            "tokens_seen": step * toks_per_step,
            "elapsed_s": round(elapsed, 1),
            "tok_s": round(tok_s, 1),
            "vram_gb": round(vram_gb, 2),
            "beta_mean": round(b_mean, 4),
            "grad_norm": round(grad_norm, 4),
            "lr": lr_now,
            **{k: round(v, 5) for k, v in acc.items()},
        })

        if step % args.log_every == 0 or step == start_step + 1:
            eta_m = ((args.steps - step) * toks_per_step) / max(tok_s, 1.0) / 60.0
            print(
                f"step {step:4d}/{args.steps} ({elapsed:6.0f}s, {tok_s:6.0f} tok/s, ETA {eta_m:4.1f}m, {vram_gb:4.1f}GB) | "
                f"kl={acc['kl']:.4f} drift={acc['drift']:.4f} spring={acc['spring']:.4f} "
                f"gnorm={grad_norm:.2f} beta={b_mean:.3f} lr={lr_now:.1e}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            pe = eval_parallel_depths(wrapper, val_chunks)
            ar_quick = eval_ar_single_kv(wrapper, val_chunks, depths=(2, 3), seq_len=128, max_chunks=2)
            b_mean = torch.sigmoid(wrapper.beta_logit).mean().item()
            ar2, ar3 = ar_quick["ar_depths"][2], ar_quick["ar_depths"][3]
            summary = (
                f"AR22 K=2: PPL={ar2['ppl']:.1f} KL={ar2['kl']:.3f} top1={100*ar2['top1_agree']:.1f}% | "
                f"K=3: PPL={ar3['ppl']:.1f} d={ar3['last_rel_diff']:.3f} | lip={ar_quick['lipschitz']:.3f}"
            )
            print(f"[EVAL step {step}] beta={b_mean:.3f} | {summary}", flush=True)
            log_metric({
                "type": "eval",
                "step": step,
                "beta_mean": b_mean,
                "depths": {str(k): v for k, v in pe.items()},
                "ar": {str(k): v for k, v in ar_quick["ar_depths"].items()},
                "lipschitz": ar_quick["lipschitz"],
            })

        if step % args.save_every == 0 or step == args.steps:
            latest = out_dir / "latest.pt"
            payload = {
                "step": step,
                "model": args.model,
                "args": vars(args),
                "deq": wrapper.state_dict_deq(),
                "opts": [o.state_dict() for o in opts],
                "scheds": [s.state_dict() for s in scheds],
            }
            torch.save(payload, latest)
            print(f"[ckpt] saved {latest} (step {step})", flush=True)
            maybe_push_hf(latest, args.hf_repo, f"checkpoints/step_{step:05d}.pt")
            maybe_push_hf(metrics_path, args.hf_repo, "metrics.jsonl")

    if not args.skip_final_eval:
        print("\n=== FINAL TRUE AR 22-LAYER SINGLE-KV EVAL ===", flush=True)
        report = eval_ar_single_kv(wrapper, val_chunks, depths=(1, 2, 3, 4, 6))

        # Auto-run AR 22-layer single-KV greedy generations at K=2, 3, 4
        print("\n=== FINAL AR 22-LAYER SINGLE-KV SAMPLE GENERATIONS ===", flush=True)
        eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
        sample_prompts = [
            "Explain Bayes' theorem in two short sentences.",
            "Write a short Python function to check if a number is prime.",
            "What does a single-byte XOR cipher do, and how do you break it in Python?",
        ]
        samples = {}
        for ptxt in sample_prompts:
            s = tok.apply_chat_template(
                [{"role": "user", "content": ptxt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            pids = tok(s, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
            samples[ptxt] = {}
            for K in (2, 3, 4):
                gids = wrapper.ar_generate(pids, max_new_tokens=96, K=K, eos_ids=eos)
                gtxt = tok.decode(gids, skip_special_tokens=True).replace("\n", " ")
                samples[ptxt][f"K={K}"] = gtxt
                print(f"  [{ptxt[:28]} | K={K}] {gtxt[:180]}", flush=True)
        report["samples"] = samples

        print(json.dumps(report, indent=2), flush=True)
        (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        maybe_push_hf(out_dir / "eval_report.json", args.hf_repo, "eval_report.json")

        # Auto-merge LoRA into clean bf16 safetensors + deq_extras.pt and push to HF
        print("\n=== AUTO-MERGE & EXPORT ===", flush=True)
        merged_dir = out_dir / "merged"
        merged_dir.mkdir(parents=True, exist_ok=True)
        wrapper.merge_lora_into_base()
        model.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="5GB")
        tok.save_pretrained(merged_dir)
        torch.save(
            {"u_proj": wrapper.u_proj.state_dict(), "beta_logit": wrapper.beta_logit.detach().cpu()},
            merged_dir / "deq_extras.pt",
        )
        deq_meta = {
            "base_model": args.model,
            "deq_map": "z_{k+1} = (1 - beta) * z_k + beta * Norm(F_W(z_k; KV_shared) + U(x))",
            "kv_layers": model.config.num_hidden_layers,
            "beta_mean": float(torch.sigmoid(wrapper.beta_logit).mean().item()),
            "steps": args.steps,
            "lipschitz": report.get("lipschitz"),
        }
        (merged_dir / "deq_config.json").write_text(json.dumps(deq_meta, indent=2), encoding="utf-8")
        print(f"[merge] exported merged bf16 model + deq_extras.pt to {merged_dir}", flush=True)
        if args.hf_repo and os.environ.get("HF_TOKEN"):
            try:
                from huggingface_hub import HfApi

                api = HfApi(token=os.environ["HF_TOKEN"])
                api.upload_folder(folder_path=str(merged_dir), repo_id=args.hf_repo, path_in_repo="merged")
                print(f"[hf] uploaded merged model -> {args.hf_repo}/merged", flush=True)
            except Exception as e:
                print(f"[hf] merged upload failed (non-fatal): {e}", flush=True)


if __name__ == "__main__":
    main()
