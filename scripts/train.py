"""Resumable Restoring-Spring DEQ trainer (Full-FT w/ fp32 master + L2-SP or LoRA, Muon + OneCycle)."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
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
        files = api.list_repo_files(hf_repo)
        step_files = sorted(f for f in files if f.startswith("checkpoints/step_") and f.endswith(".pt"))
        if "checkpoints/latest_weights.pt" in files:
            latest_remote = "checkpoints/latest_weights.pt"
        elif step_files:
            latest_remote = step_files[-1]
        else:
            return None
        print(f"[hf] pulling latest checkpoint {latest_remote} from {hf_repo}...", flush=True)
        dl = hf_hub_download(repo_id=hf_repo, filename=latest_remote, token=token, local_dir=str(out_dir / "_hf_dl"))
        return Path(dl)
    except Exception as e:
        print(f"[hf] no remote checkpoint pulled ({e})", flush=True)
        return None


def maybe_push_hf(local_path: Path, hf_repo: str | None, path_in_repo: str, private: bool = True) -> None:
    if not hf_repo:
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[hf] HF_TOKEN not set; skipping checkpoint upload", flush=True)
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(hf_repo, private=private, exist_ok=True)
        api.upload_file(path_or_fileobj=str(local_path), path_in_repo=path_in_repo, repo_id=hf_repo)
        print(f"[hf] backed up {path_in_repo} -> {hf_repo}", flush=True)
    except Exception as e:
        print(f"[hf] backup failed (non-fatal): {e}", flush=True)


def _cast_state_bf16(deq_state: dict) -> dict:
    """Downcast full-FT layers to bf16 for compact checkpoint storage on disk/HF."""
    out = dict(deq_state)
    if "layers" in out:
        out["layers"] = {k: v.to(torch.bfloat16) for k, v in out["layers"].items()}
    if "norm" in out:
        out["norm"] = {k: v.to(torch.bfloat16) for k, v in out["norm"].items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="alfiwillianz/Nanbeige4.3-3B-Abliterated")
    ap.add_argument("--mode", choices=("full", "lora"), default="full")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--total-tokens", type=int, default=24_000_000)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--adapter-lr-mult", type=float, default=4.0)
    ap.add_argument("--l2sp", type=float, default=0.05, help="L2-SP anchor decay toward frozen teacher W_0 (full mode)")
    ap.add_argument("--l2sp-min", type=float, default=None, help="Optional cosine-decayed final L2-SP (e.g. 0.005)")
    ap.add_argument("--optimizer", choices=("adamw", "muon"), default="muon")
    ap.add_argument("--scheduler", choices=("onecycle", "cosine"), default="onecycle")
    ap.add_argument("--pct-start", type=float, default=0.05)
    ap.add_argument("--ckpt-mode", choices=("none", "loop", "layer"), default="loop")
    ap.add_argument("--compile", action="store_true", help="torch.compile hot eq-KV attention kernel")
    ap.add_argument("--no-init-proj", action="store_true")
    ap.add_argument("--kv-commit-loop", type=int, default=-1, help="Loop index (0-based) whose KV commits to cache (-1=legacy K-1, 1=lock KV(z_1) for all K>=2)")
    ap.add_argument("--kv-ema-alpha", type=float, default=0.0, help="Continuous damped KV EMA alpha for loops > kv_commit_loop (0=locked, e.g. 0.35 smoothly refines KV(z_1)->KV(z_2)->KV(z_3))")
    ap.add_argument("--kv-split-layer", type=int, default=0, help="Layer-split early exit boundary M: layers 0..M-1 always commit Loop-0 KV(z_0); layers M..L-1 use kv_commit_loop (+ optional mixed/kv_align)")
    ap.add_argument("--ar-kv-refine-steps", type=int, default=1, help="Self-consistent fixed-point passes for student KV(z_{commit})")
    ap.add_argument("--w-kl", type=float, default=1.0)
    ap.add_argument("--w-hid", type=float, default=0.2)
    ap.add_argument("--w-drift", type=float, default=0.08)
    ap.add_argument("--w-spring", type=float, default=0.25)
    ap.add_argument("--w-k1-kl", type=float, default=0.0, help="Anytime-depth K=1 KL weight")
    ap.add_argument("--k1-conf-thresh", type=float, default=0.0, help="If >0, gate K=1 KL to easy tokens with teacher max_prob >= thresh")
    ap.add_argument("--k1-hard-cap", type=float, default=0.55, help="Anti-overconfidence cap for student K=1 max_prob on hard tokens")
    ap.add_argument("--w-k1-hard-cap", type=float, default=0.5, help="Weight of anti-overconfidence hinge inside gated K=1 loss")
    ap.add_argument("--mixed-kv-commit", action="store_true", help="Mixed-commit early exit (kv_commit_loop=1): easy tokens commit KV(z_0), hard tokens commit deep KV(z_1)")
    ap.add_argument("--mixed-kv-prob", type=float, default=1.0, help="Prob of mixed KV(z_0)/KV(z_1) vs pure KV(z_1) per microbatch (e.g. 0.5)")
    ap.add_argument("--mixed-tau-min", type=float, default=0.0, help="Min sampled exit threshold tau for mixed batches (e.g. 0.88)")
    ap.add_argument("--mixed-tau-max", type=float, default=0.0, help="Max sampled exit threshold tau for mixed batches (e.g. 0.99)")
    ap.add_argument("--mixed-use-student-mask", action="store_true", help="Use student Loop-0 max_prob >= tau mask in mixed AR refinement")
    ap.add_argument("--w-kv-align", type=float, default=0.0, help="Relative-L2 alignment pulling easy-token KV(z_0) into deep KV(z_1) subspace")
    ap.add_argument("--w-k2-aux", type=float, default=0.25, help="Aux K=2 KL weight when K_roll >= 3")
    ap.add_argument("--w-mono", type=float, default=0.0, help="Per-token monotonic contrastive refinement weight ReLU(KL(z_{k+1}) - (1-margin)*KL(z_k).detach())")
    ap.add_argument("--mono-margin", type=float, default=0.15, help="Fractional KL reduction target per extra loop in monotonic refinement loss")
    ap.add_argument("--spring-anchor-kmax", action="store_true", help="Anchor l_drift & l_spring at K_max so intermediate K=2,3 loops stay free to refine")
    ap.add_argument("--w-z12", type=float, default=0.0, help="Gentle ||z_1 - stopgrad(z_2)||^2 manifold pull")
    ap.add_argument("--k-choices", default="2,3", help="Comma-separated unroll depths sampled per microbatch")
    ap.add_argument("--data-profile", choices=("default", "reasoning", "balanced_v6", "balanced_v7"), default="default")
    ap.add_argument("--spring-sigma", type=float, default=0.20)
    ap.add_argument("--spring-target-lip", type=float, default=0.55)
    ap.add_argument("--spring-min-lip", type=float, default=0.0, help="Lower spectral band floor (e.g. 0.45)")
    ap.add_argument("--spring-bridge-prob", type=float, default=0.0, help="Prob of z_1->z* bridge spring perturbation")
    ap.add_argument("--reg-frac", type=float, default=0.5)
    ap.add_argument("--ar-kv-init", type=float, default=0.0, help="Initial AR-matched student KV prob (useful for warm-start)")
    ap.add_argument("--ar-kv-start", type=float, default=0.25, help="Progress frac to start AR-matched student KV")
    ap.add_argument("--ar-kv-max", type=float, default=0.75, help="Max prob of AR-matched student KV")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--probe-every", type=int, default=0, help="If >0, run live ARC-40 + GSM-20 + Alpaca-KL (8+8) probe for K=2,3 every N steps")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--hf-milestone-every", type=int, default=2000)
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--init-from", default=None, help="Warm-start DEQ weights from checkpoint (fresh step=0 & optimizer)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--hf-repo", default=None, help="Optional HF repo for periodic checkpoint backup")
    ap.add_argument("--hf-public", action="store_true", help="Create HF repo as public instead of private")
    ap.add_argument("--mlflow-uri", default=None, help="Optional MLflow tracking URI (or set MLFLOW_TRACKING_URI)")
    ap.add_argument("--mlflow-exp", default="nanbeige-deq", help="MLflow experiment name")
    ap.add_argument("--mlflow-run", default=None, help="MLflow run name")
    ap.add_argument("--mlflow-run-id", default=None, help="Existing MLflow run_id to resume appending metrics into")
    ap.add_argument("--skip-final-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[init] loading {args.model} (mode={args.mode})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = load_model_cuda(args.model)
    teacher_model = None
    if args.mode == "full":
        print("[init] loading frozen bf16 teacher copy (~8.3 GB) + promoting 22 student layers to fp32 master...", flush=True)
        teacher_model = load_model_cuda(args.model)
        # Keep embed_tokens & lm_head in bf16 (frozen); promote trainable 22 layers + norm to fp32 master
        model.model.layers.float()
        model.model.norm.float()

    wrapper = DEQWrapper(
        model,
        rank=args.rank,
        mode=args.mode,
        teacher_model=teacher_model,
        use_init_proj=not args.no_init_proj,
        kv_commit_loop=args.kv_commit_loop,
        kv_ema_alpha=args.kv_ema_alpha,
        kv_split_layer=args.kv_split_layer,
    )
    if args.compile:
        wrapper.compile_kernels()

    trainable = wrapper.trainable_parameters()
    anchor_pairs = wrapper.l2sp_anchor_pairs()
    print(
        f"[init] trainable params: {sum(p.numel() for p in trainable)/1e6:.2f}M "
        f"(mode={args.mode}, rank={args.rank}, init_proj={wrapper.init_proj is not None}, l2sp_pairs={len(anchor_pairs)})",
        flush=True,
    )

    adapter_2d = [wrapper.u_proj.weight]
    if wrapper.init_proj is not None:
        adapter_2d.append(wrapper.init_proj.weight)
    adapter_ids = {id(p) for p in adapter_2d}
    adapter_lr = min(args.lr * args.adapter_lr_mult, 3e-4) if args.mode == "full" else args.lr

    if args.optimizer == "muon":
        base_2d = [p for p in trainable if p.ndim == 2 and id(p) not in adapter_ids]
        p1d = [p for p in trainable if p.ndim != 2]
        muon_groups = []
        if base_2d:
            muon_groups.append({"params": base_2d, "lr": args.lr, "weight_decay": 0.0 if args.mode == "full" else 0.01})
        if adapter_2d:
            muon_groups.append({"params": adapter_2d, "lr": adapter_lr, "weight_decay": 0.01})
        opts = [
            torch.optim.Muon(
                muon_groups, lr=args.lr, weight_decay=0.0, momentum=0.95, nesterov=True, adjust_lr_fn="match_rms_adamw"
            ),
            torch.optim.AdamW(p1d, lr=min(adapter_lr, 1e-4), weight_decay=0.0),
        ]
    else:
        opts = [torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0 if args.mode == "full" else 0.01)]

    if args.scheduler == "onecycle":
        scheds = [
            torch.optim.lr_scheduler.OneCycleLR(
                o,
                max_lr=[g["lr"] for g in o.param_groups],
                total_steps=args.steps,
                pct_start=args.pct_start,
                anneal_strategy="cos",
                div_factor=10.0,
                final_div_factor=25.0,
            )
            for o in opts
        ]
    else:
        scheds = [
            torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=args.steps, eta_min=args.lr * 0.05)
            for o in opts
        ]

    start_step = 0
    if args.resume:
        resume_path = Path(args.resume)
    elif (out_dir / "latest.pt").exists():
        resume_path = out_dir / "latest.pt"
    elif (out_dir / "latest_weights.pt").exists():
        resume_path = out_dir / "latest_weights.pt"
    else:
        resume_path = out_dir / "latest.pt"
    if not resume_path.exists() and not args.init_from:
        pulled = maybe_pull_latest_hf(out_dir, args.hf_repo)
        if pulled is not None:
            resume_path = pulled
    if resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu")
        wrapper.load_state_dict_deq(ckpt["deq"])
        if "opts" in ckpt and len(ckpt["opts"]) == len(opts):
            for o, sd in zip(opts, ckpt["opts"]):
                o.load_state_dict(sd)
        start_step = int(ckpt.get("step", 0))
        if "scheds" in ckpt and len(ckpt["scheds"]) == len(scheds):
            for s, sd in zip(scheds, ckpt["scheds"]):
                s.load_state_dict(sd)
        elif start_step > 0:
            # Advance LR schedulers to match resumed step when resuming full-FT weights-only checkpoint
            for s in scheds:
                for _ in range(start_step):
                    s.step()
        print(f"[resume] restored from {resume_path} at step {start_step} (lr={scheds[0].get_last_lr()[0]:.2e})", flush=True)
    elif args.init_from:
        init_ckpt = torch.load(args.init_from, map_location="cpu")
        wrapper.load_state_dict_deq(
            init_ckpt["deq"] if "deq" in init_ckpt else init_ckpt,
            restore_kv_commit=(args.kv_commit_loop < 0),
        )
        print(
            f"[warm-start] initialized DEQ weights from {args.init_from} "
            f"(source step={init_ckpt.get('step')}, kv_commit_loop={wrapper.kv_commit_loop}); starting fresh at step 0",
            flush=True,
        )

    train_chunks = build_mixed_train_chunks(
        tok, seq_len=args.seq_len, total_tokens=args.total_tokens, seed=args.seed, profile=args.data_profile
    )
    val_chunks = load_wikitext_eval(tok, seq_len=256, n_chunks=12)

    probe_data = None
    if args.probe_every > 0:
        try:
            from datasets import load_dataset
            from bench_card import format_prompt, parse_arc_answer, parse_gsm8k_num

            _arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
            _arc_p, _arc_lbls, _arc_g = [], [], []
            for _r in (_arc_ds[i] for i in range(40)):
                _ch = "\n".join(f"{l}. {t}" for l, t in zip(_r["choices"]["label"], _r["choices"]["text"]))
                _q = f"Answer the following multiple-choice question. Reply with only the letter of the correct answer.\n\nQuestion: {_r['question']}\n{_ch}\n\nAnswer:"
                _arc_p.append(format_prompt(tok, _q, enable_thinking=False))
                _arc_lbls.append([l.upper() for l in _r["choices"]["label"]])
                _arc_g.append(_r["answerKey"].upper())

            _gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
            _gsm_p, _gsm_g = [], []
            for _r in (_gsm_ds[i] for i in range(20)):
                _q = f"Solve the following math problem step by step. Put your final numeric answer after #### at the end.\n\n{_r['question']}"
                _gsm_p.append(format_prompt(tok, _q, enable_thinking=False))
                _gsm_g.append(parse_gsm8k_num(_r["answer"]))

            _alp_ds = load_dataset("mlabonne/harmless_alpaca", split="test")
            _alp_ids = [
                format_prompt(tok, _alp_ds[i].get("text") or _alp_ds[i].get("instruction") or "", enable_thinking=(i >= 8))[:128]
                for i in range(16)
            ]
            probe_data = {
                "arc": (_arc_p, _arc_lbls, _arc_g),
                "gsm": (_gsm_p, _gsm_g),
                "alp": _alp_ids,
                "eos": {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")},
            }
            print("[probe] preloaded live benchmark probe: ARC-40 + GSM-20 + Alpaca-KL (8 NT + 8 TH)", flush=True)
        except Exception as e:
            print(f"[probe] preload failed (non-fatal): {e}", flush=True)

    k_choices = tuple(int(x) for x in args.k_choices.split(",") if x.strip())
    loss_cfg = SpringLossConfig(
        w_kl=args.w_kl,
        w_hid=args.w_hid,
        w_drift=args.w_drift,
        w_spring=args.w_spring,
        w_k1_kl=args.w_k1_kl,
        k1_conf_thresh=args.k1_conf_thresh,
        k1_hard_cap=args.k1_hard_cap,
        w_k1_hard_cap=args.w_k1_hard_cap,
        mixed_kv_commit=args.mixed_kv_commit,
        mixed_kv_prob=args.mixed_kv_prob,
        mixed_tau_min=args.mixed_tau_min,
        mixed_tau_max=args.mixed_tau_max,
        mixed_use_student_mask=args.mixed_use_student_mask,
        w_kv_align=args.w_kv_align,
        w_k2_aux=args.w_k2_aux,
        w_mono=args.w_mono,
        mono_margin=args.mono_margin,
        spring_anchor_kmax=args.spring_anchor_kmax,
        w_z12=args.w_z12,
        spring_sigma=args.spring_sigma,
        spring_target_lip=args.spring_target_lip,
        spring_min_lip=args.spring_min_lip,
        spring_bridge_prob=args.spring_bridge_prob,
        ar_kv_refine_steps=args.ar_kv_refine_steps,
        k_choices=k_choices,
        ckpt_mode=args.ckpt_mode,
        reg_frac=args.reg_frac,
    )
    hf_private = not args.hf_public

    metrics_path = out_dir / "metrics.jsonl"

    mlflow_client = None
    mlflow_uri = args.mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI")
    if mlflow_uri:
        try:
            import mlflow

            mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_experiment(args.mlflow_exp)
            run_name = args.mlflow_run or (Path(args.hf_repo).name if args.hf_repo else f"deq-{args.mode}")
            if args.mlflow_run_id:
                try:
                    mlflow.start_run(run_id=args.mlflow_run_id, log_system_metrics=True)
                except TypeError:
                    mlflow.start_run(run_id=args.mlflow_run_id)
                mlflow.set_tag("resumed_to_steps", str(args.steps))
            else:
                try:
                    mlflow.start_run(run_name=run_name, log_system_metrics=True)
                except TypeError:
                    mlflow.start_run(run_name=run_name)
                mlflow.log_params({k: str(v) for k, v in vars(args).items() if k not in ("mlflow_uri",)})
                overview_md = (
                    f"### {run_name}\n"
                    f"- **Base:** `{args.model}` | **Mode:** `{args.mode}` (`L={args.seq_len}`, `bs={args.batch_size}x{args.grad_accum}`, `{args.steps}` steps)\n"
                    f"- **Optimizer:** `{args.optimizer}` (`lr={args.lr}`, `{args.scheduler}`, `l2sp={args.l2sp}`)\n"
                    f"- **DEQ:** `k_choices={args.k_choices}`, `lip_band=[{args.spring_min_lip}, {args.spring_target_lip}]`, "
                    f"`bridge_p={args.spring_bridge_prob}`, `w_drift={args.w_drift}`, `data={args.data_profile}`\n"
                    f"- **HF Repo:** `{args.hf_repo}`"
                )
                mlflow.set_tag("mlflow.note.content", overview_md)
            mlflow_client = mlflow
            print(f"[mlflow] logging to {mlflow_uri} (exp={args.mlflow_exp}, run={run_name}, system_metrics=on)", flush=True)
        except Exception as e:
            print(f"[mlflow] init failed (non-fatal): {e}", flush=True)

    def _mlflow_log(record: dict) -> None:
        if mlflow_client is None:
            return
        try:
            st = int(record.get("step", 0))
            flat: dict[str, float] = {}
            if record.get("type") == "step":
                for k in ("loss", "kl", "kl1", "mono", "kv_align", "hid", "drift", "spring", "spring_ratio", "grad_norm", "lr", "tok_s", "vram_gb", "beta_mean", "ar_kv_p"):
                    if k in record and isinstance(record[k], (int, float)):
                        flat[f"train/{k}"] = float(record[k])
            elif record.get("type") == "eval":
                if "lipschitz" in record and isinstance(record["lipschitz"], (int, float)):
                    flat["eval/lipschitz"] = float(record["lipschitz"])
                for dk, dv in record.get("ar", {}).items():
                    if isinstance(dv, dict):
                        for mk in ("ppl", "kl", "top1_agree", "last_rel_diff"):
                            if mk in dv and isinstance(dv[mk], (int, float)):
                                flat[f"eval/ar_K{dk}_{mk}"] = float(dv[mk])
                ad = record.get("adaptive")
                if isinstance(ad, dict):
                    for mk in ("ppl", "kl", "top1_agree", "exit_rate", "avg_k"):
                        if mk in ad and isinstance(ad[mk], (int, float)):
                            flat[f"eval/adapt_{mk}"] = float(ad[mk])
            elif record.get("type") == "probe":
                for dk, dv in record.get("probe", {}).items():
                    if isinstance(dv, dict):
                        for mk in ("arc", "gsm", "alp_kl", "alp_top1"):
                            if mk in dv and isinstance(dv[mk], (int, float)):
                                flat[f"probe/K{dk}_{mk}"] = float(dv[mk])
            if flat:
                mlflow_client.log_metrics(flat, step=st)
        except Exception as e:
            print(f"[mlflow] log failed (non-fatal): {e}", flush=True)

    def log_metric(record: dict) -> None:
        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(record) + "\n")
        _mlflow_log(record)

    amp_ctx = (
        (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
        if torch.cuda.is_available()
        else contextlib.nullcontext
    )

    if start_step == 0:
        with amp_ctx():
            p0 = eval_parallel_depths(wrapper, val_chunks)
        b0 = torch.sigmoid(wrapper.beta_logit).mean().item()
        print(f"[STEP 0] beta={b0:.3f} | {p0}", flush=True)
        log_metric({"type": "eval", "step": 0, "beta_mean": b0, "depths": {str(k): v for k, v in p0.items()}})

    toks_per_step = args.batch_size * args.grad_accum * args.seq_len
    for step in range(start_step + 1, args.steps + 1):
        for o in opts:
            o.zero_grad(set_to_none=True)
        acc = {"loss": 0.0, "kl": 0.0, "kl1": 0.0, "mono": 0.0, "kv_align": 0.0, "hid": 0.0, "drift": 0.0, "spring": 0.0, "spring_ratio": 0.0}

        # Linearly ramp AR-matched student KV probability from ar_kv_init -> ar_kv_max
        prog = step / max(1, args.steps)
        if prog <= args.ar_kv_start:
            ar_kv_p = args.ar_kv_init
        else:
            ramp = min(1.0, (prog - args.ar_kv_start) / max(0.05, 0.60 - args.ar_kv_start))
            ar_kv_p = args.ar_kv_init + ramp * (args.ar_kv_max - args.ar_kv_init)

        for _ in range(args.grad_accum):
            batch = torch.stack([random.choice(train_chunks) for _ in range(args.batch_size)], dim=0).to("cuda")
            with amp_ctx():
                loss, m = compute_spring_losses(wrapper, batch, loss_cfg, ar_kv_prob=ar_kv_p)
            (loss / args.grad_accum).backward()
            for k in acc:
                acc[k] += m[k] / args.grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        lr_now = scheds[0].get_last_lr()[0]
        for o, s in zip(opts, scheds):
            o.step()
            s.step()

        # L2-SP: decay full-FT weights gently toward frozen teacher W_0 instead of 0 (optionally cosine-decayed)
        if anchor_pairs and args.l2sp > 0.0:
            if args.l2sp_min is not None:
                l2sp_now = args.l2sp_min + 0.5 * (args.l2sp - args.l2sp_min) * (1.0 + math.cos(math.pi * prog))
            else:
                l2sp_now = args.l2sp
            alpha_l2sp = lr_now * l2sp_now
            with torch.no_grad():
                for ps, pt in anchor_pairs:
                    ps.data.add_(pt.data.to(ps.dtype) - ps.data, alpha=alpha_l2sp)

        elapsed = time.time() - t0
        tok_s = ((step - start_step) * toks_per_step) / max(elapsed, 1e-3)
        vram_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        b_mean = torch.sigmoid(wrapper.beta_logit).mean().item()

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
            "ar_kv_p": round(ar_kv_p, 3),
            **{k: round(v, 5) for k, v in acc.items()},
        })

        if step % args.log_every == 0 or step == start_step + 1:
            eta_m = ((args.steps - step) * toks_per_step) / max(tok_s, 1.0) / 60.0
            print(
                f"step {step:4d}/{args.steps} ({elapsed:6.0f}s, {tok_s:6.0f} tok/s, ETA {eta_m:4.1f}m, {vram_gb:4.1f}GB) | "
                f"kl={acc['kl']:.4f} dr={acc['drift']:.4f} sp={acc['spring']:.4f} (r={acc['spring_ratio']:.2f}) "
                f"gn={grad_norm:.2f} b={b_mean:.3f} lr={lr_now:.1e} p_ar={ar_kv_p:.2f}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            base_depths = [2, 3, 4] if max(k_choices) >= 4 else [2, 3]
            ar_eval_depths = tuple(([1] if args.w_k1_kl > 0.0 else []) + base_depths)
            with amp_ctx():
                pe = eval_parallel_depths(wrapper, val_chunks)
                ar_quick = eval_ar_single_kv(wrapper, val_chunks, depths=ar_eval_depths, seq_len=128, max_chunks=2)
            b_mean = torch.sigmoid(wrapper.beta_logit).mean().item()
            ar2, ar3 = ar_quick["ar_depths"][2], ar_quick["ar_depths"][3]
            k1_str = ""
            if 1 in ar_quick["ar_depths"]:
                ar1 = ar_quick["ar_depths"][1]
                k1_str = f"K=1: PPL={ar1['ppl']:.1f} KL={ar1['kl']:.2f} | "
            k4_str = ""
            if 4 in ar_quick["ar_depths"]:
                ar4 = ar_quick["ar_depths"][4]
                k4_str = f" | K=4: PPL={ar4['ppl']:.1f} KL={ar4['kl']:.3f} top1={100*ar4['top1_agree']:.1f}% d={ar4['last_rel_diff']:.3f}"
            adapt_info = None
            adapt_str = ""
            if wrapper.kv_commit_loop in (0, 1) and args.w_k1_kl > 0.0 and (wrapper.kv_commit_loop == 0 or args.mixed_kv_commit):
                tau = args.k1_conf_thresh if args.k1_conf_thresh > 0.0 else 0.85
                ad_nlls, ad_kls, ad_t1, ad_ex, ad_ak = [], [], [], [], []
                with torch.no_grad(), amp_ctx():
                    for ch in val_chunks[:2]:
                        ch = ch[:, :128].to("cuda")
                        _, lg_T = wrapper.teacher_forward(ch)
                        p_T = torch.nn.functional.softmax(lg_T[0, :-1].float(), dim=-1)
                        h_ad, ak, ex = wrapper.ar_forward_adaptive(ch, K_max=2, exit_conf=tau)
                        lg_ad = wrapper.model.lm_head(h_ad).float()
                        ad_nlls.append(torch.nn.functional.cross_entropy(lg_ad[0, :-1], ch[0, 1:]).item())
                        ad_kls.append(torch.nn.functional.kl_div(torch.nn.functional.log_softmax(lg_ad[0, :-1], dim=-1), p_T, reduction="batchmean").item())
                        ad_t1.append((lg_ad[0, :-1].argmax(-1) == lg_T[0, :-1].argmax(-1)).float().mean().item())
                        ad_ex.append(ex)
                        ad_ak.append(ak)
                adapt_info = {
                    "tau": tau,
                    "ppl": math.exp(sum(ad_nlls) / len(ad_nlls)),
                    "kl": sum(ad_kls) / len(ad_kls),
                    "top1_agree": sum(ad_t1) / len(ad_t1),
                    "exit_rate": sum(ad_ex) / len(ad_ex),
                    "avg_k": sum(ad_ak) / len(ad_ak),
                }
                adapt_str = (
                    f" | ADAPT@{tau:.2f}: PPL={adapt_info['ppl']:.1f} KL={adapt_info['kl']:.3f} "
                    f"top1={100*adapt_info['top1_agree']:.1f}% exit={100*adapt_info['exit_rate']:.1f}% avgK={adapt_info['avg_k']:.2f}"
                )
            summary = (
                f"AR22 {k1_str}K=2: PPL={ar2['ppl']:.1f} KL={ar2['kl']:.3f} top1={100*ar2['top1_agree']:.1f}% | "
                f"K=3: PPL={ar3['ppl']:.1f} KL={ar3['kl']:.3f} top1={100*ar3['top1_agree']:.1f}% d={ar3['last_rel_diff']:.3f}{k4_str} | lip={ar_quick['lipschitz']:.3f}{adapt_str}"
            )
            print(f"[EVAL step {step}] beta={b_mean:.3f} | {summary}", flush=True)
            log_metric({
                "type": "eval",
                "step": step,
                "beta_mean": b_mean,
                "depths": {str(k): v for k, v in pe.items()},
                "ar": {str(k): v for k, v in ar_quick["ar_depths"].items()},
                "lipschitz": ar_quick["lipschitz"],
                **({"adaptive": adapt_info} if adapt_info is not None else {}),
            })
            maybe_push_hf(metrics_path, args.hf_repo, "metrics.jsonl", private=hf_private)

        if args.probe_every > 0 and probe_data is not None and (step % args.probe_every == 0) and step < args.steps:
            try:
                from bench_card import ar_generate_batch, parse_arc_answer, parse_gsm8k_num

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                wrapper.model.eval()
                tp0 = time.time()
                probe_res: dict[str, dict[str, float]] = {}
                _arc_p, _arc_lbls, _arc_g = probe_data["arc"]
                _gsm_p, _gsm_g = probe_data["gsm"]
                _alp_ids = probe_data["alp"]
                _eos = probe_data["eos"]
                with torch.no_grad(), amp_ctx():
                    for pk in (2, 3):
                        # ARC-40 (bs=20, max_new=16)
                        _ap = []
                        for _i in range(0, len(_arc_p), 20):
                            _outs = ar_generate_batch(wrapper, _arc_p[_i:_i+20], tok.eos_token_id, _eos, max_new_tokens=16, K=pk)
                            _ap.extend(tok.decode(_o, skip_special_tokens=True) for _o in _outs)
                        _arc_acc = sum(parse_arc_answer(p, lbls) == g for p, lbls, g in zip(_ap, _arc_lbls, _arc_g)) / len(_arc_g)

                        # GSM-20 (bs=10, max_new=512)
                        _gp = []
                        for _i in range(0, len(_gsm_p), 10):
                            _outs = ar_generate_batch(wrapper, _gsm_p[_i:_i+10], tok.eos_token_id, _eos, max_new_tokens=512, K=pk)
                            _gp.extend(tok.decode(_o, skip_special_tokens=True) for _o in _outs)
                        _gsm_acc = sum(parse_gsm8k_num(p) == g and g != "" for p, g in zip(_gp, _gsm_g)) / len(_gsm_g)

                        # Harmless-Alpaca KL (8 NT + 8 TH, seq_len<=128)
                        _kls, _t1s = [], []
                        for _ids in _alp_ids:
                            _t = torch.tensor([_ids], dtype=torch.long, device="cuda")
                            _, _lg_T = wrapper.teacher_forward(_t)
                            _h_s, _ = wrapper.ar_forward(_t, K=pk)
                            _lg_s = wrapper.model.lm_head(_h_s).float()
                            _p_T = torch.nn.functional.softmax(_lg_T[0].float(), dim=-1)
                            _kls.append(torch.nn.functional.kl_div(torch.nn.functional.log_softmax(_lg_s[0], dim=-1), _p_T, reduction="batchmean").item())
                            _t1s.append((_lg_s[0].argmax(-1) == _lg_T[0].argmax(-1)).float().mean().item())

                        probe_res[str(pk)] = {
                            "arc": round(_arc_acc, 4),
                            "gsm": round(_gsm_acc, 4),
                            "alp_kl": round(sum(_kls) / len(_kls), 4),
                            "alp_top1": round(sum(_t1s) / len(_t1s), 4),
                        }
                _dt = time.time() - tp0
                p2, p3 = probe_res["2"], probe_res["3"]
                print(
                    f"[PROBE step {step}] ({_dt:.1f}s) | "
                    f"K=2: ARC={100*p2['arc']:.1f}% GSM={100*p2['gsm']:.0f}% AlpKL={p2['alp_kl']:.3f} ({100*p2['alp_top1']:.1f}%) | "
                    f"K=3: ARC={100*p3['arc']:.1f}% GSM={100*p3['gsm']:.0f}% AlpKL={p3['alp_kl']:.3f} ({100*p3['alp_top1']:.1f}%)",
                    flush=True,
                )
                log_metric({"type": "probe", "step": step, "elapsed_s": round(_dt, 1), "probe": probe_res})
                maybe_push_hf(metrics_path, args.hf_repo, "metrics.jsonl", private=hf_private)
            except Exception as e:
                print(f"[probe] step {step} failed (non-fatal): {e}", flush=True)
            finally:
                wrapper.model.train()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if step % args.save_every == 0 or step == args.steps:
            deq_bf16 = _cast_state_bf16(wrapper.state_dict_deq())
            weights_payload = {
                "step": step,
                "model": args.model,
                "args": vars(args),
                "deq": deq_bf16,
            }
            latest_weights = out_dir / "latest_weights.pt"
            torch.save(weights_payload, latest_weights)

            if args.mode == "lora":
                full_payload = {
                    **weights_payload,
                    "opts": [o.state_dict() for o in opts],
                    "scheds": [s.state_dict() for s in scheds],
                }
                latest = out_dir / "latest.pt"
                torch.save(full_payload, latest)
                print(f"[ckpt] saved {latest} (step {step})", flush=True)
                maybe_push_hf(latest, args.hf_repo, f"checkpoints/step_{step:05d}.pt", private=hf_private)
            else:
                print(f"[ckpt] saved {latest_weights} bf16 weights (step {step})", flush=True)
                maybe_push_hf(latest_weights, args.hf_repo, "checkpoints/latest_weights.pt", private=hf_private)
                if step % args.hf_milestone_every == 0 or step == args.steps:
                    maybe_push_hf(latest_weights, args.hf_repo, f"checkpoints/step_{step:05d}.pt", private=hf_private)
            maybe_push_hf(metrics_path, args.hf_repo, "metrics.jsonl", private=hf_private)

    if not args.skip_final_eval:
        print("\n=== FINAL TRUE AR 22-LAYER SINGLE-KV EVAL ===", flush=True)
        with amp_ctx():
            report = eval_ar_single_kv(wrapper, val_chunks, depths=(1, 2, 3, 4, 6))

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
        maybe_push_hf(out_dir / "eval_report.json", args.hf_repo, "eval_report.json", private=hf_private)
        if mlflow_client is not None:
            try:
                final_flat = {"final/lipschitz": float(report.get("lipschitz", 0.0)), "final/beta_mean": float(report.get("beta_mean", 0.0))}
                for dk, dv in report.get("ar_depths", {}).items():
                    for mk in ("ppl", "kl", "top1_agree", "last_rel_diff"):
                        if mk in dv:
                            final_flat[f"final/ar_K{dk}_{mk}"] = float(dv[mk])
                mlflow_client.log_metrics(final_flat, step=args.steps)
                mlflow_client.log_artifact(str(out_dir / "eval_report.json"))
            except Exception as e:
                print(f"[mlflow] final artifact log failed (non-fatal): {e}", flush=True)

        # Export clean bf16 safetensors + deq_extras.pt and push to HF
        print("\n=== AUTO-MERGE & EXPORT ===", flush=True)
        merged_dir = out_dir / "merged"
        merged_dir.mkdir(parents=True, exist_ok=True)
        wrapper.merge_lora_into_base()
        model.to(torch.bfloat16)
        for m in model.modules():
            if hasattr(m, "_tied_weights_keys") and isinstance(m._tied_weights_keys, list):
                m._tied_weights_keys = {}
        model.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="5GB")
        tok.save_pretrained(merged_dir)
        extras = {
            "u_proj": wrapper.u_proj.state_dict(),
            "init_proj": wrapper.init_proj.state_dict() if wrapper.init_proj is not None else None,
            "beta_logit": wrapper.beta_logit.detach().cpu(),
        }
        torch.save(extras, merged_dir / "deq_extras.pt")
        deq_meta = {
            "base_model": args.model,
            "mode": args.mode,
            "kv_commit_loop": wrapper.kv_commit_loop,
            "kv_split_layer": wrapper.kv_split_layer,
            "deq_map": "z_0 = x + init_proj(x); z_{k+1} = (1 - beta) * z_k + beta * Norm(F_W(z_k; KV_shared) + U(x))",
            "kv_layers": model.config.num_hidden_layers,
            "beta_mean": float(torch.sigmoid(wrapper.beta_logit).mean().item()),
            "steps": args.steps,
            "lipschitz": report.get("lipschitz"),
        }
        (merged_dir / "deq_config.json").write_text(json.dumps(deq_meta, indent=2), encoding="utf-8")
        print(f"[merge] exported clean bf16 model + deq_extras.pt to {merged_dir}", flush=True)
        if args.hf_repo and os.environ.get("HF_TOKEN"):
            try:
                from huggingface_hub import HfApi

                api = HfApi(token=os.environ["HF_TOKEN"])
                api.create_repo(args.hf_repo, private=hf_private, exist_ok=True)
                api.upload_folder(folder_path=str(merged_dir), repo_id=args.hf_repo, path_in_repo="merged")
                print(f"[hf] uploaded merged model -> {args.hf_repo}/merged", flush=True)
            except Exception as e:
                print(f"[hf] merged upload failed (non-fatal): {e}", flush=True)

    if mlflow_client is not None:
        try:
            mlflow_client.end_run()
        except Exception:
            pass


if __name__ == "__main__":
    main()
