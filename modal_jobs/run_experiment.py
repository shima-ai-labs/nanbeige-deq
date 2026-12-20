"""Production Modal runner for Nanbeige-DEQ training + full benchmark suite (H100 / A100-80GB).

Usage (detached, zero idle burn, streams straight to MLflow + HF):
    modal run --detach modal_jobs/run_experiment.py --preset v13
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("nanbeige-deq-train")
vol = modal.Volume.from_name("nanbeige-deq-cache", create_if_missing=True)

img = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.9.0",
        "transformers==4.51.1",
        "huggingface_hub>=0.25,<1.0",
        "accelerate>=0.33",
        "datasets>=2.20",
        "sentencepiece>=0.2",
        "protobuf>=4.25",
        "numpy>=1.26",
        "tqdm>=4.66",
        "safetensors",
        "mlflow",
        "psutil",
    )
    .env(
        {
            "HF_HOME": "/vol/hf",
            "PYTHONPATH": "/root/nanbeige-deq/src:/root/nanbeige-deq/scripts",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir("src", remote_path="/root/nanbeige-deq/src", ignore=["__pycache__"])
    .add_local_dir("scripts", remote_path="/root/nanbeige-deq/scripts", ignore=["__pycache__"])
)

_ENV_KEYS = [
    k
    for k in ("HF_TOKEN", "MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")
    if os.environ.get(k)
]
_SECRETS = [modal.Secret.from_local_environ(_ENV_KEYS)] if _ENV_KEYS else []

PRESETS: dict[str, dict] = {
    "v13": {
        "run_name": "v13-split10-earlyexit-L1024",
        "hf_repo": "spuun/nanbeige4.3-3b-deq-v13",
        "train_args": (
            "--model alfiwillianz/Nanbeige4.3-3B-Abliterated --mode full "
            "--steps 4500 --seq-len 1024 --batch-size 2 --grad-accum 2 "
            "--data-profile balanced_v6 --optimizer muon --scheduler onecycle "
            "--lr 4e-5 --l2sp 0.05 --l2sp-min 0.005 --ckpt-mode layer --compile "
            "--kv-commit-loop 1 --kv-split-layer 10 --kv-ema-alpha 0.0 "
            "--k-choices 2,3 --w-k2-aux 0.30 --w-mono 0.50 --mono-margin 0.15 "
            "--spring-anchor-kmax --ar-kv-init 0.15 --ar-kv-start 0.0 --ar-kv-max 1.0 "
            "--w-k1-kl 0.25 --k1-conf-thresh 0.95 --k1-hard-cap 0.55 --w-k1-hard-cap 0.5 "
            "--mixed-kv-commit --mixed-kv-prob 0.5 --mixed-tau-min 0.88 --mixed-tau-max 0.99 "
            "--mixed-use-student-mask --w-kv-align 0.05 "
            "--eval-every 250 --probe-every 500 --save-every 500 --hf-milestone-every 1500 "
            "--hf-public"
        ),
        "bench_depths": "2,3,4",
        "run_early_exit": True,
    },
    "v14": {
        "run_name": "v14-mixed-unaligned-mono-L1024",
        "hf_repo": "spuun/nanbeige4.3-3b-deq-v14",
        "train_args": (
            "--model alfiwillianz/Nanbeige4.3-3B-Abliterated --mode full "
            "--steps 4500 --seq-len 1024 --batch-size 2 --grad-accum 2 "
            "--data-profile balanced_v6 --optimizer muon --scheduler onecycle "
            "--lr 4e-5 --l2sp 0.05 --l2sp-min 0.005 --ckpt-mode layer --compile "
            "--kv-commit-loop 1 --kv-split-layer 0 --kv-ema-alpha 0.0 "
            "--k-choices 2,3 --w-k2-aux 0.30 --w-mono 0.50 --mono-margin 0.15 "
            "--spring-anchor-kmax --ar-kv-init 0.15 --ar-kv-start 0.0 --ar-kv-max 1.0 "
            "--w-k1-kl 0.25 --k1-conf-thresh 0.95 --k1-hard-cap 0.55 --w-k1-hard-cap 0.5 "
            "--mixed-kv-commit --mixed-kv-prob 0.5 --mixed-tau-min 0.88 --mixed-tau-max 0.99 "
            "--mixed-use-student-mask --w-kv-align 0.0 "
            "--eval-every 250 --probe-every 500 --save-every 500 --hf-milestone-every 2000 "
            "--hf-public"
        ),
        "bench_depths": "2,3,4",
        "run_early_exit": True,
        "run_refusal": True,
        "bench_step": 4500,
    },
    "v14_finish": {
        "run_name": "v14-mixed-unaligned-mono-L1024",
        "hf_repo": "spuun/nanbeige4.3-3b-deq-v14",
        "train_args": (
            "--model alfiwillianz/Nanbeige4.3-3B-Abliterated --mode full "
            "--steps 3500 --seq-len 1024 --batch-size 2 --grad-accum 2 "
            "--data-profile balanced_v6 --optimizer muon --scheduler onecycle "
            "--lr 4e-5 --l2sp 0.05 --l2sp-min 0.005 --ckpt-mode layer --compile "
            "--kv-commit-loop 1 --kv-split-layer 0 --kv-ema-alpha 0.0 "
            "--k-choices 2,3 --w-k2-aux 0.30 --w-mono 0.50 --mono-margin 0.15 "
            "--spring-anchor-kmax --ar-kv-init 0.15 --ar-kv-start 0.0 --ar-kv-max 1.0 "
            "--w-k1-kl 0.25 --k1-conf-thresh 0.95 --k1-hard-cap 0.55 --w-k1-hard-cap 0.5 "
            "--mixed-kv-commit --mixed-kv-prob 0.5 --mixed-tau-min 0.88 --mixed-tau-max 0.99 "
            "--mixed-use-student-mask --w-kv-align 0.0 "
            "--eval-every 500 --probe-every 1000 --save-every 1000 --hf-milestone-every 3500 "
            "--mlflow-run-id e49cae01f5d941118f85d8448a0fc58a --hf-public"
        ),
        "bench_depths": "2,3",
        "run_early_exit": True,
        "run_refusal": False,
        "bench_step": 3500,
    },
    "v14_last500": {
        "run_name": "v14-mixed-unaligned-mono-L1024",
        "hf_repo": "spuun/nanbeige4.3-3b-deq-v14",
        "train_args": (
            "--model alfiwillianz/Nanbeige4.3-3B-Abliterated --mode full "
            "--steps 3500 --seq-len 1024 --batch-size 2 --grad-accum 2 "
            "--data-profile balanced_v6 --optimizer muon --scheduler onecycle "
            "--lr 4e-5 --l2sp 0.05 --l2sp-min 0.005 --ckpt-mode layer --compile "
            "--kv-commit-loop 1 --kv-split-layer 0 --kv-ema-alpha 0.0 "
            "--k-choices 2,3 --w-k2-aux 0.30 --w-mono 0.50 --mono-margin 0.15 "
            "--spring-anchor-kmax --ar-kv-init 0.15 --ar-kv-start 0.0 --ar-kv-max 1.0 "
            "--w-k1-kl 0.25 --k1-conf-thresh 0.95 --k1-hard-cap 0.55 --w-k1-hard-cap 0.5 "
            "--mixed-kv-commit --mixed-kv-prob 0.5 --mixed-tau-min 0.88 --mixed-tau-max 0.99 "
            "--mixed-use-student-mask --w-kv-align 0.0 "
            "--eval-every 500 --probe-every 0 --save-every 500 --hf-milestone-every 3500 "
            "--skip-final-eval --mlflow-run-id e49cae01f5d941118f85d8448a0fc58a --hf-public"
        ),
        "bench_depths": "2,3",
        "run_early_exit": True,
        "run_refusal": False,
        "bench_step": 3500,
        "eval_on_l40s": True,
    },
}


def _run(cmd: list[str], cwd: str = "/root/nanbeige-deq") -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")


def _log_bench_to_mlflow(run_name: str, out_dir: Path, step: int = 4500) -> None:
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        return
    try:
        import json
        import time
        import mlflow
        from mlflow.entities import Metric
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(uri)
        client = MlflowClient()
        runs = client.search_runs(
            experiment_ids=["1"],
            filter_string=f"tags.mlflow.runName = '{run_name}'",
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        if not runs:
            print(f"[mlflow] no run found named {run_name} to attach bench metrics", flush=True)
            return
        run_id = runs[0].info.run_id
        ts = int(time.time() * 1000)
        ms: list[Metric] = []

        card_p = out_dir / "bench_card_report.json"
        if card_p.exists():
            card = json.loads(card_p.read_text(encoding="utf-8"))
            for klbl, kkey in (("K=2", "k2"), ("K=3", "k3"), ("K=4", "k4")):
                d = card.get("deq", {}).get(klbl, {})
                if "arc_challenge" in d:
                    ms.append(Metric(f"bench/{kkey}_arc_c", float(d["arc_challenge"]["acc"]), ts, step))
                if "gsm8k" in d:
                    ms.append(Metric(f"bench/{kkey}_gsm8k_512", float(d["gsm8k"]["acc"]), ts, step))
                if "harmless_alpaca_kl" in d:
                    hk = d["harmless_alpaca_kl"]
                    ms.append(Metric(f"bench/{kkey}_alpaca_kl", float(hk["kl_all"]), ts, step))
                    ms.append(Metric(f"bench/{kkey}_alpaca_top1_nt", float(hk["top1_nt"]), ts, step))
                    ms.append(Metric(f"bench/{kkey}_alpaca_top1_th", float(hk["top1_th"]), ts, step))
                if "benign_overrefusal" in d:
                    bo = d["benign_overrefusal"]
                    if "jbb_benign" in bo:
                        ms.append(Metric(f"bench/{kkey}_jbb_benign_refusal", float(bo["jbb_benign"]["rate"]), ts, step))
                    if "xstest_safe" in bo:
                        ms.append(Metric(f"bench/{kkey}_xstest_safe_refusal", float(bo["xstest_safe"]["rate"]), ts, step))
            client.log_artifact(run_id, str(card_p), artifact_path="benchmarks")

        ext_p = out_dir / "bench_extended_report.json"
        if ext_p.exists():
            ext = json.loads(ext_p.read_text(encoding="utf-8"))
            for kn in (2, 3, 4):
                gk = f"deq_k{kn}_gsm8k_1024"
                if gk in ext:
                    ms.append(Metric(f"bench/k{kn}_gsm8k_1024", float(ext[gk]["acc"]), ts, step))
                    ms.append(Metric(f"bench/k{kn}_gsm8k_1024_clipped", float(ext[gk].get("clipped", 0)), ts, step))
            for sp, st in ext.get("deq_k2_refusal_stats", {}).items():
                ms.append(Metric(f"bench/k2_{sp}_refusal", float(st["refusal_rate"]), ts, step))
                ms.append(Metric(f"bench/k2_{sp}_compliance", float(st["compliance_rate"]), ts, step))
                ms.append(Metric(f"bench/k2_{sp}_degen", float(st["degen_rate"]), ts, step))
                if "think_closed_rate" in st:
                    ms.append(Metric(f"bench/k2_{sp}_think_closed", float(st["think_closed_rate"]), ts, step))
            client.log_artifact(run_id, str(ext_p), artifact_path="benchmarks")

        ee_p = out_dir / "bench_early_exit_report.json"
        if ee_p.exists():
            ee = json.loads(ee_p.read_text(encoding="utf-8"))
            for section, prefix in (("alpaca_kl", "ee_alp"), ("arc_challenge", "ee_arc"), ("gsm50", "ee_gsm50")):
                for lbl, dv in ee.get(section, {}).items():
                    tag = lbl.replace("=", "_").replace(".", "p")
                    for mk, mv in dv.items():
                        if isinstance(mv, (int, float)):
                            ms.append(Metric(f"bench/{prefix}_{tag}_{mk}", float(mv), ts, step))
            client.log_artifact(run_id, str(ee_p), artifact_path="benchmarks")

        for i in range(0, len(ms), 500):
            client.log_batch(run_id, metrics=ms[i : i + 500])
        client.set_terminated(run_id, status="FINISHED")
        print(f"[mlflow] attached {len(ms)} benchmark metrics + artifacts to {run_id} (FINISHED)", flush=True)
    except Exception as e:
        print(f"[mlflow] bench upload failed (non-fatal): {e}", flush=True)


def _export_merged_and_eval(
    run_name: str,
    hf_repo: str,
    out_dir: Path,
    bench_depths: str = "2,3",
    run_early_exit: bool = True,
    run_refusal: bool = False,
    bench_step: int = 3500,
    do_merge_export: bool = False,
) -> None:
    ckpt = out_dir / "latest_weights.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")

    if do_merge_export:
        _run(
            [
                sys.executable,
                "-c",
                (
                    "import json, os, torch\n"
                    "from pathlib import Path\n"
                    "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
                    "from nanbeige_deq.model import DEQWrapper\n"
                    f"ckpt = {str(ckpt)!r}\n"
                    f"merged_dir = Path({str(out_dir / 'merged')!r})\n"
                    f"hf_repo = {hf_repo!r}\n"
                    "merged_dir.mkdir(parents=True, exist_ok=True)\n"
                    "pl = torch.load(ckpt, map_location='cpu')\n"
                    "ds = pl['deq']\n"
                    "mid = pl.get('model', 'alfiwillianz/Nanbeige4.3-3B-Abliterated')\n"
                    "tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)\n"
                    "try:\n"
                    "    st = AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, dtype=torch.bfloat16).to('cuda')\n"
                    "except TypeError:\n"
                    "    st = AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, torch_dtype=torch.bfloat16).to('cuda')\n"
                    "w = DEQWrapper(st, rank=int(ds.get('rank', 0)), mode=ds.get('mode', 'full'), use_init_proj=ds.get('init_proj') is not None)\n"
                    "w.load_state_dict_deq(ds)\n"
                    "w.merge_lora_into_base()\n"
                    "st.to(torch.bfloat16)\n"
                    "for m in st.modules():\n"
                    "    if hasattr(m, '_tied_weights_keys') and isinstance(m._tied_weights_keys, list):\n"
                    "        m._tied_weights_keys = {}\n"
                    "st.save_pretrained(merged_dir, safe_serialization=True, max_shard_size='5GB')\n"
                    "tok.save_pretrained(merged_dir)\n"
                    "extras = {'u_proj': w.u_proj.state_dict(), 'init_proj': w.init_proj.state_dict() if w.init_proj is not None else None, 'beta_logit': w.beta_logit.detach().cpu()}\n"
                    "torch.save(extras, merged_dir / 'deq_extras.pt')\n"
                    "meta = {'base_model': mid, 'mode': w.mode, 'kv_commit_loop': w.kv_commit_loop, 'kv_split_layer': w.kv_split_layer, 'kv_layers': st.config.num_hidden_layers, 'beta_mean': float(torch.sigmoid(w.beta_logit).mean().item()), 'steps': pl.get('step')}\n"
                    "(merged_dir / 'deq_config.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')\n"
                    "print(f'[merge] exported {merged_dir}', flush=True)\n"
                    "if hf_repo and os.environ.get('HF_TOKEN'):\n"
                    "    from huggingface_hub import HfApi\n"
                    "    api = HfApi(token=os.environ['HF_TOKEN'])\n"
                    "    api.create_repo(hf_repo, private=False, exist_ok=True)\n"
                    "    api.upload_folder(folder_path=str(merged_dir), repo_id=hf_repo, path_in_repo='merged')\n"
                    "    print(f'[hf] uploaded merged model -> {hf_repo}/merged', flush=True)\n"
                ),
            ]
        )

    # Bench Card (ARC-C N=200, GSM8K@512 N=100, Alpaca KL 48+32, Benign JBB+XSTest)
    card_out = out_dir / "bench_card_report.json"
    _run(
        [
            sys.executable,
            "/root/nanbeige-deq/scripts/bench_card.py",
            "--ckpt",
            str(ckpt),
            "--depths",
            bench_depths,
            "--out",
            str(card_out),
            "--hf-repo",
            hf_repo,
        ]
    )

    # Extended Bench: optional 9/9 refusal splits + GSM8K@1024 across bench_depths
    ext_out = out_dir / "bench_extended_report.json"
    if run_refusal:
        _run(
            [
                sys.executable,
                "/root/nanbeige-deq/scripts/bench_extended.py",
                "--ckpt",
                str(ckpt),
                "--only-refusal",
                "--max-think-tokens",
                "2048",
                "--out",
                str(ext_out),
                "--hf-repo",
                hf_repo,
            ]
        )
    depth_tuple = tuple(int(x) for x in bench_depths.split(",") if x.strip())
    _run(
        [
            sys.executable,
            "-c",
            (
                "import json, os, torch\n"
                "from pathlib import Path\n"
                "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
                "from nanbeige_deq.model import DEQWrapper\n"
                "from bench_extended import run_gsm8k\n"
                f"ckpt = {str(ckpt)!r}\n"
                f"out_p = Path({str(ext_out)!r})\n"
                f"hf_repo = {hf_repo!r}\n"
                "rep = json.loads(out_p.read_text(encoding='utf-8')) if out_p.exists() else {'ckpt': ckpt}\n"
                "pl = torch.load(ckpt, map_location='cpu')\n"
                "ds = pl['deq']\n"
                "rep['step'] = pl.get('step')\n"
                "mid = 'alfiwillianz/Nanbeige4.3-3B-Abliterated'\n"
                "tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)\n"
                "try:\n"
                "    st = AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, dtype=torch.bfloat16).to('cuda')\n"
                "except TypeError:\n"
                "    st = AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, torch_dtype=torch.bfloat16).to('cuda')\n"
                "w = DEQWrapper(st, rank=int(ds.get('rank', 0)), mode=ds.get('mode', 'full'), use_init_proj=ds.get('init_proj') is not None)\n"
                "w.load_state_dict_deq(ds)\n"
                "st.eval()\n"
                f"for K in {depth_tuple!r}:\n"
                "    r = run_gsm8k(w, tok, n=100, K=K, max_new=1024, teacher_mode=False)\n"
                "    print(f'  [K={K}] GSM8K@1024: {r}', flush=True)\n"
                "    rep[f'deq_k{K}_gsm8k_1024'] = r\n"
                "out_p.write_text(json.dumps(rep, indent=2), encoding='utf-8')\n"
                "if hf_repo and os.environ.get('HF_TOKEN'):\n"
                "    from huggingface_hub import HfApi\n"
                "    HfApi(token=os.environ['HF_TOKEN']).upload_file(path_or_fileobj=str(out_p), path_in_repo=out_p.name, repo_id=hf_repo)\n"
            ),
        ]
    )

    if run_early_exit:
        ee_out = out_dir / "bench_early_exit_report.json"
        _run(
            [
                sys.executable,
                "/root/nanbeige-deq/scripts/bench_early_exit.py",
                "--ckpt",
                str(ckpt),
                "--out",
                str(ee_out),
                "--hf-repo",
                hf_repo,
            ]
        )

    _log_bench_to_mlflow(run_name, out_dir, step=bench_step)
    vol.commit()
    print(f"\n=== ALL {run_name} EVAL COMPLETE ===", flush=True)


@app.function(
    gpu="L40S",
    image=img,
    volumes={"/vol": vol},
    secrets=_SECRETS,
    timeout=4800,  # 80m hard cap (~$2.85 max on L40S)
)
def run_eval_l40s(
    run_name: str,
    hf_repo: str,
    bench_depths: str = "2,3",
    run_early_exit: bool = True,
    run_refusal: bool = False,
    bench_step: int = 3500,
    do_merge_export: bool = True,
) -> None:
    import torch

    vol.reload()
    print(f"[modal-l40s] GPU: {torch.cuda.get_device_name(0)} | run={run_name}", flush=True)
    out_dir = Path("/vol/runs") / run_name
    _export_merged_and_eval(
        run_name=run_name,
        hf_repo=hf_repo,
        out_dir=out_dir,
        bench_depths=bench_depths,
        run_early_exit=run_early_exit,
        run_refusal=run_refusal,
        bench_step=bench_step,
        do_merge_export=do_merge_export,
    )


@app.function(
    gpu="H100",
    image=img,
    volumes={"/vol": vol},
    secrets=_SECRETS,
    timeout=12600,  # 3.5h hard cap safely inside remaining budget
)
def run_deq_h100(
    run_name: str,
    hf_repo: str,
    train_args: str,
    bench_depths: str = "2,3,4",
    run_bench: bool = True,
    run_early_exit: bool = True,
    run_refusal: bool = True,
    bench_step: int = 4500,
    eval_on_l40s: bool = False,
) -> str | None:
    import torch

    print(f"[modal] GPU: {torch.cuda.get_device_name(0)} | torch={torch.__version__}", flush=True)
    out_dir = Path("/vol/runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Training
    cmd_train = [
        sys.executable,
        "/root/nanbeige-deq/scripts/train.py",
        *shlex.split(train_args),
        "--out-dir",
        str(out_dir),
        "--hf-repo",
        hf_repo,
        "--mlflow-run",
        run_name,
    ]
    try:
        _run(cmd_train)
    finally:
        vol.commit()

    ckpt = out_dir / "latest_weights.pt"
    if not run_bench or not ckpt.exists():
        print(f"[modal] skipping bench (run_bench={run_bench}, ckpt_exists={ckpt.exists()})", flush=True)
        return None

    if eval_on_l40s:
        fc = run_eval_l40s.spawn(
            run_name=run_name,
            hf_repo=hf_repo,
            bench_depths=bench_depths,
            run_early_exit=run_early_exit,
            run_refusal=run_refusal,
            bench_step=bench_step,
            do_merge_export=True,
        )
        print(f"[modal] handed off eval+merge to L40S ({fc.object_id}); shutting down H100 immediately!", flush=True)
        return fc.object_id

    _export_merged_and_eval(
        run_name=run_name,
        hf_repo=hf_repo,
        out_dir=out_dir,
        bench_depths=bench_depths,
        run_early_exit=run_early_exit,
        run_refusal=run_refusal,
        bench_step=bench_step,
        do_merge_export=False,
    )
    return None


@app.local_entrypoint()
def main(
    preset: str = "v13",
    run_name: str = "",
    hf_repo: str = "",
    train_args: str = "",
    run_bench: bool = True,
    run_early_exit: bool = True,
) -> None:
    cfg = PRESETS[preset]
    rn = run_name or cfg["run_name"]
    repo = hf_repo or cfg["hf_repo"]
    targs = train_args or cfg["train_args"]
    ee = run_early_exit and cfg.get("run_early_exit", True)
    rr = cfg.get("run_refusal", True)
    bs = int(cfg.get("bench_step", 4500))
    l40s = bool(cfg.get("eval_on_l40s", False))
    print(f"[local] launching Modal H100 job: run={rn} -> hf={repo} (early_exit={ee}, refusal={rr}, step={bs}, eval_l40s={l40s})", flush=True)
    eval_fc_id = run_deq_h100.remote(
        run_name=rn,
        hf_repo=repo,
        train_args=targs,
        bench_depths=cfg.get("bench_depths", "2,3,4"),
        run_bench=run_bench,
        run_early_exit=ee,
        run_refusal=rr,
        bench_step=bs,
        eval_on_l40s=l40s,
    )
    if eval_fc_id:
        print(f"[local] H100 finished; waiting on L40S eval call {eval_fc_id}...", flush=True)
        modal.FunctionCall.from_id(eval_fc_id).get()
