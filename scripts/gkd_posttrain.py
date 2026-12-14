"""Stage-2 On-Policy GKD (Generalized Knowledge Distillation) for O(1)-KV DEQ models.

Generates real sequential 22-KV AR rollouts from the student, scores the full trajectory
with the frozen 44-KV teacher, and minimizes response-only Generalized JSD / Reverse-KL
plus restoring-spring / zero-drift regularizers to close compounding CoT rollout drift.
"""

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
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_card import ar_generate_batch, format_prompt
from nanbeige_deq.data import load_wikitext_eval
from nanbeige_deq.eval import eval_ar_single_kv
from nanbeige_deq.losses import chunked_jsd_kl_loss
from nanbeige_deq.model import DEQWrapper
from train import _cast_state_bf16, load_model_cuda, maybe_push_hf


def build_gkd_prompt_pool(tok, n_total: int = 2000, seed: int = 42) -> list[tuple[str, list[int]]]:
    """Build balanced prompt pool (40% GSM8K train, 20% ARC-C train, 20% SmolTalk, 20% OpenThoughts)."""
    rng = random.Random(seed)
    pool: list[tuple[str, list[int]]] = []

    def _add(tag: str, ids: list[int], max_len: int = 384) -> None:
        if 8 <= len(ids) <= max_len:
            pool.append((tag, ids))

    # 1. GSM8K train (40%)
    try:
        ds = load_dataset("openai/gsm8k", "main", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for i in idxs[: int(n_total * 0.45)]:
            q = (
                "Solve the following math problem step by step. Put your final numeric answer after #### at the end.\n\n"
                f"{ds[i]['question']}"
            )
            _add("gsm8k", format_prompt(tok, q, enable_thinking=False))
    except Exception as e:
        print(f"[gkd-data] skipped gsm8k: {e}", flush=True)

    # 2. ARC-Challenge train (20%)
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for i in idxs[: int(n_total * 0.25)]:
            r = ds[i]
            choices = "\n".join(f"{l}. {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
            q = (
                "Answer the following multiple-choice question. Reply with only the letter of the correct answer.\n\n"
                f"Question: {r['question']}\n{choices}\n\nAnswer:"
            )
            _add("arc", format_prompt(tok, q, enable_thinking=False))
    except Exception as e:
        print(f"[gkd-data] skipped arc: {e}", flush=True)

    # 3. SmolTalk (20%)
    try:
        ds = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
        got = 0
        for row in ds:
            msgs = row.get("messages") or []
            user_msgs = [m["content"] for m in msgs if m.get("role") == "user" and m.get("content")]
            if user_msgs:
                _add("smoltalk", format_prompt(tok, user_msgs[0], enable_thinking=False))
                got += 1
                if got >= int(n_total * 0.20):
                    break
    except Exception as e:
        print(f"[gkd-data] skipped smoltalk: {e}", flush=True)

    # 4. OpenThoughts (20%, thinking enabled)
    try:
        ds = load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True)
        got = 0
        for row in ds:
            convs = row.get("conversations") or []
            user_msgs = [c.get("value", "") for c in convs if c.get("from") in ("human", "user") and c.get("value")]
            if user_msgs:
                _add("think", format_prompt(tok, user_msgs[0], enable_thinking=True))
                got += 1
                if got >= int(n_total * 0.20):
                    break
    except Exception as e:
        print(f"[gkd-data] skipped openthoughts: {e}", flush=True)

    rng.shuffle(pool)
    print(f"[gkd-data] built prompt pool: {len(pool)} prompts", flush=True)
    return pool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True, help="Starting DEQ checkpoint (e.g. v4 or v6 latest_weights.pt)")
    ap.add_argument("--model", default="alfiwillianz/Nanbeige4.3-3B-Abliterated")
    ap.add_argument("--kv-commit-loop", type=int, default=1, help="Locked KV commit loop (1=KV(z_1) for all K>=2)")
    ap.add_argument("--rounds", type=int, default=60, help="Number of on-policy rollout + GKD update rounds")
    ap.add_argument("--rollout-bs", type=int, default=16, help="Student AR rollouts generated per round")
    ap.add_argument("--train-bs", type=int, default=2, help="Microbatch size for GKD backward passes")
    ap.add_argument("--max-new-tokens", type=int, default=384, help="Max tokens per student rollout")
    ap.add_argument("--max-seq-len", type=int, default=768, help="Truncate prompt+rollout to fit VRAM")
    ap.add_argument("--k-choices", default="2,3", help="DEQ K depths sampled during GKD training")
    ap.add_argument("--rollout-k", type=int, default=2, help="DEQ K depth used to generate student rollouts")
    ap.add_argument("--jsd-beta", type=float, default=0.5, help="0.0=Forward KL, 0.5=Symmetric JSD, 1.0=Reverse KL")
    ap.add_argument("--w-drift", type=float, default=0.02)
    ap.add_argument("--w-spring", type=float, default=0.15)
    ap.add_argument("--spring-min-lip", type=float, default=0.45)
    ap.add_argument("--spring-target-lip", type=float, default=0.65)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--l2sp", type=float, default=0.01)
    ap.add_argument("--l2sp-min", type=float, default=0.002)
    ap.add_argument("--ckpt-mode", choices=("none", "loop", "layer"), default="loop")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--out-dir", default="checkpoints_gkd")
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--hf-public", action="store_true")
    ap.add_argument("--mlflow-uri", default=None)
    ap.add_argument("--mlflow-exp", default="nanbeige-deq")
    ap.add_argument("--mlflow-run", default=None)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    eos_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    pad_id = tok.eos_token_id

    print(f"[gkd] loading student (fp32 master layers) + frozen 44-KV teacher ({args.model})...", flush=True)
    model = load_model_cuda(args.model)
    teacher = load_model_cuda(args.model)
    model.model.layers.float()
    model.model.norm.float()

    ckpt = torch.load(args.init_from, map_location="cpu")
    deq_state = ckpt["deq"] if "deq" in ckpt else ckpt
    wrapper = DEQWrapper(
        model,
        rank=int(deq_state.get("rank", 0)),
        mode=deq_state.get("mode", "full"),
        teacher_model=teacher,
        use_init_proj=deq_state.get("init_proj") is not None,
        kv_commit_loop=args.kv_commit_loop,
    )
    wrapper.load_state_dict_deq(deq_state, restore_kv_commit=False)
    if args.compile:
        wrapper.compile_kernels()

    trainable = wrapper.trainable_parameters()
    anchor_pairs = wrapper.l2sp_anchor_pairs()
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.rounds, eta_min=args.lr * 0.1)

    pool = build_gkd_prompt_pool(tok, n_total=max(1000, args.rounds * args.rollout_bs), seed=args.seed)
    val_chunks = load_wikitext_eval(tok, seq_len=256, n_chunks=12)
    k_choices = tuple(int(x) for x in args.k_choices.split(",") if x.strip())
    hf_private = not args.hf_public
    metrics_path = out_dir / "metrics.jsonl"

    mlflow_client = None
    mlflow_uri = args.mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI")
    if mlflow_uri:
        try:
            import mlflow

            mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_experiment(args.mlflow_exp)
            run_name = args.mlflow_run or "deq-gkd-onpolicy"
            try:
                mlflow.start_run(run_name=run_name, log_system_metrics=True)
            except TypeError:
                mlflow.start_run(run_name=run_name)
            mlflow.log_params({k: str(v) for k, v in vars(args).items() if k != "mlflow_uri"})
            mlflow_client = mlflow
        except Exception as e:
            print(f"[mlflow] init failed (non-fatal): {e}", flush=True)

    amp_ctx = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)
    t0 = time.time()

    for rnd in range(1, args.rounds + 1):
        # 1. Generate ON-POLICY student rollouts using real 22-KV AR decode
        model.eval()
        batch_items = [random.choice(pool) for _ in range(args.rollout_bs)]
        prompts = [p for _, p in batch_items]
        tr0 = time.time()
        with amp_ctx():
            gen_outs = ar_generate_batch(
                wrapper, prompts, pad_id=pad_id, eos_ids=eos_ids, max_new_tokens=args.max_new_tokens, K=args.rollout_k
            )
        rollout_s = time.time() - tr0

        seqs: list[tuple[list[int], int]] = []
        for p, g in zip(prompts, gen_outs):
            if len(g) < 4:
                continue
            full = (p + g)[: args.max_seq_len]
            if len(full) > len(p) + 2:
                seqs.append((full, len(p)))
        if not seqs:
            continue

        # 2. On-policy GKD update over student trajectories (response tokens only!)
        model.train()
        opt.zero_grad(set_to_none=True)
        n_micro = max(1, math.ceil(len(seqs) / args.train_bs))
        tot_jsd = 0.0
        tot_dr = 0.0
        tot_sp = 0.0
        tot_resp_toks = 0

        for i in range(0, len(seqs), args.train_bs):
            sub = seqs[i : i + args.train_bs]
            B = len(sub)
            L = max(len(s) for s, _ in sub)
            inp = torch.full((B, L), pad_id, dtype=torch.long, device="cuda")
            resp_mask = torch.zeros((B, L), dtype=torch.bool, device="cuda")
            for bi, (ids, plen) in enumerate(sub):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device="cuda")
                # Logit at position t predicts token t+1; supervise response tokens [plen-1 .. len(ids)-2]
                resp_mask[bi, max(0, plen - 1) : len(ids) - 1] = True
            tot_resp_toks += int(resp_mask.sum().item())
            pos = torch.arange(L, device="cuda").unsqueeze(0).expand(B, -1)
            K_roll = random.choice(k_choices)

            with amp_ctx():
                z_T, logits_T = wrapper.teacher_forward(inp)
                wrapper.toggle["student"] = True
                x = wrapper.base.embed_tokens(inp)
                with torch.no_grad():
                    # Self-consistent student KV(z_{commit_idx}) — 100% AR-matched!
                    kv_T, _ = wrapper.extract_kv_star_and_step(z_T, x, pos)
                    commit_idx = wrapper.resolve_commit_loop(K_roll)
                    kv_seed = kv_T
                    for _ in range(2):
                        z_prev = wrapper.init_state(x)
                        for _ in range(commit_idx):
                            z_prev = wrapper.deq_step(z_prev, x, pos, kv_star=kv_seed, ckpt_mode="none")
                        kv_seed = wrapper.extract_kv_star(z_prev, pos)
                    kv_star = kv_seed

                z = wrapper.init_state(x)
                for _ in range(K_roll):
                    z = wrapper.deq_step(z, x, pos, kv_star=kv_star, ckpt_mode=args.ckpt_mode)

                l_jsd = chunked_jsd_kl_loss(
                    wrapper.model.lm_head, z, logits_T, jsd_beta=args.jsd_beta, mask=resp_mask
                )
                # Gentle contraction + drift guard on first sequence in microbatch
                z_st = z[:1].detach()
                kv_1 = [(ks[:1], vs[:1]) for ks, vs in kv_star]
                z_dr = wrapper.deq_step(z_st, x[:1], pos[:1], kv_star=kv_1, ckpt_mode=args.ckpt_mode)
                l_drift = F.mse_loss(z_dr.float(), z_st.float())
                sigma = 0.20 * z_st.float().std(dim=-1, keepdim=True).clamp(min=1e-3)
                eps = torch.randn_like(z_st.float()) * sigma
                z_rest = wrapper.deq_step((z_st.float() + eps).to(z_st.dtype), x[:1], pos[:1], kv_star=kv_1, ckpt_mode=args.ckpt_mode)
                r_vec = (z_rest.float() - z_st.float()).norm(dim=-1) / eps.norm(dim=-1).clamp(min=1e-4)
                excess = F.relu(r_vec - args.spring_target_lip).pow(2) + F.relu(args.spring_min_lip - r_vec).pow(2)
                l_spring = excess.mean()

                loss = l_jsd + args.w_drift * l_drift + args.w_spring * l_spring

            (loss / n_micro).backward()
            tot_jsd += l_jsd.item() / n_micro
            tot_dr += l_drift.item() / n_micro
            tot_sp += l_spring.item() / n_micro

        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        lr_now = sched.get_last_lr()[0]
        opt.step()
        sched.step()

        prog = rnd / max(1, args.rounds)
        l2sp_now = args.l2sp_min + 0.5 * (args.l2sp - args.l2sp_min) * (1.0 + math.cos(math.pi * prog))
        if anchor_pairs and l2sp_now > 0.0:
            with torch.no_grad():
                for ps, pt in anchor_pairs:
                    ps.data.add_(pt.data.to(ps.dtype) - ps.data, alpha=lr_now * l2sp_now)

        rec = {
            "type": "gkd_round",
            "step": rnd,
            "jsd": round(tot_jsd, 5),
            "drift": round(tot_dr, 5),
            "spring": round(tot_sp, 5),
            "grad_norm": round(gn, 4),
            "lr": lr_now,
            "resp_tokens": tot_resp_toks,
            "rollout_s": round(rollout_s, 1),
            "elapsed_s": round(time.time() - t0, 1),
        }
        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")
        if mlflow_client is not None:
            try:
                mlflow_client.log_metrics(
                    {"gkd/jsd": tot_jsd, "gkd/drift": tot_dr, "gkd/spring": tot_sp, "gkd/grad_norm": gn, "gkd/lr": lr_now},
                    step=rnd,
                )
            except Exception:
                pass
        print(
            f"[gkd] round {rnd:3d}/{args.rounds} ({rec['elapsed_s']:5.0f}s, gen={rollout_s:.1f}s, resp_toks={tot_resp_toks}) | "
            f"jsd={tot_jsd:.4f} dr={tot_dr:.4f} sp={tot_sp:.4f} gn={gn:.2f} lr={lr_now:.1e}",
            flush=True,
        )

        if rnd % args.eval_every == 0 or rnd == args.rounds:
            model.eval()
            with amp_ctx():
                ar_q = eval_ar_single_kv(wrapper, val_chunks, depths=(2, 3), seq_len=128, max_chunks=2)
            ar2, ar3 = ar_q["ar_depths"][2], ar_q["ar_depths"][3]
            print(
                f"  [EVAL rnd {rnd}] AR22 K=2: PPL={ar2['ppl']:.1f} KL={ar2['kl']:.3f} top1={100*ar2['top1_agree']:.1f}% | "
                f"K=3: PPL={ar3['ppl']:.1f} KL={ar3['kl']:.3f} top1={100*ar3['top1_agree']:.1f}% d={ar3['last_rel_diff']:.3f} | lip={ar_q['lipschitz']:.3f}",
                flush=True,
            )
            if mlflow_client is not None:
                try:
                    mlflow_client.log_metrics(
                        {
                            "eval/ar_K2_ppl": ar2["ppl"],
                            "eval/ar_K2_kl": ar2["kl"],
                            "eval/ar_K2_top1_agree": ar2["top1_agree"],
                            "eval/ar_K3_ppl": ar3["ppl"],
                            "eval/ar_K3_kl": ar3["kl"],
                            "eval/ar_K3_top1_agree": ar3["top1_agree"],
                            "eval/lipschitz": ar_q["lipschitz"],
                        },
                        step=rnd,
                    )
                except Exception:
                    pass

        if rnd % args.save_every == 0 or rnd == args.rounds:
            w_path = out_dir / "latest_weights.pt"
            torch.save({"step": rnd, "deq": _cast_state_bf16(wrapper.state_dict_deq())}, w_path)
            maybe_push_hf(w_path, args.hf_repo, "checkpoints/latest_weights.pt", private=hf_private)
            maybe_push_hf(metrics_path, args.hf_repo, "metrics.jsonl", private=hf_private)

    if mlflow_client is not None:
        try:
            mlflow_client.end_run()
        except Exception:
            pass
    print("[gkd] complete!", flush=True)


if __name__ == "__main__":
    main()
