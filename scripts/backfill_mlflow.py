"""Backfill existing HF metrics.jsonl runs (v3, v4, v4.5, etc.) into MLflow for side-by-side comparison."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download
import mlflow
from mlflow.entities import Metric


def backfill_repo(client: mlflow.tracking.MlflowClient, exp_id: str, repo_id: str, run_name: str, hf_tok: str | None) -> None:
    p = hf_hub_download(repo_id=repo_id, filename="metrics.jsonl", token=hf_tok, force_download=True)
    rows = [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
    run = client.create_run(experiment_id=exp_id, run_name=run_name, tags={"hf_repo": repo_id})
    rid = run.info.run_id
    batch: list[Metric] = []
    ts_base = 1700000000000

    for r in rows:
        st = int(r.get("step", 0))
        ts = ts_base + st * 1000
        if r.get("type") == "step":
            # Downsample dense step logs to every 10 steps for fast batch upload
            if st % 10 != 0 and st != 1:
                continue
            for k in ("loss", "kl", "kl1", "hid", "drift", "spring", "spring_ratio", "grad_norm", "lr", "tok_s", "vram_gb", "beta_mean", "ar_kv_p"):
                if k in r and isinstance(r[k], (int, float)):
                    batch.append(Metric(f"train/{k}", float(r[k]), ts, st))
        elif r.get("type") == "eval":
            if "lipschitz" in r and isinstance(r["lipschitz"], (int, float)):
                batch.append(Metric("eval/lipschitz", float(r["lipschitz"]), ts, st))
            for dk, dv in r.get("ar", {}).items():
                if isinstance(dv, dict):
                    for mk in ("ppl", "kl", "top1_agree", "last_rel_diff"):
                        if mk in dv and isinstance(dv[mk], (int, float)):
                            batch.append(Metric(f"eval/ar_K{dk}_{mk}", float(dv[mk]), ts, st))

    # MLflow log_batch accepts up to 1000 metrics per request
    for i in range(0, len(batch), 800):
        client.log_batch(rid, metrics=batch[i : i + 800])
    client.set_terminated(rid, status="FINISHED")
    print(f"[backfill] {run_name} ({repo_id}): logged {len(batch)} metric points", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uri", default=os.environ.get("MLFLOW_TRACKING_URI"), required=False)
    ap.add_argument("--exp", default="nanbeige-deq")
    args = ap.parse_args()
    if not args.uri:
        raise SystemExit("Pass --uri or set MLFLOW_TRACKING_URI")

    hf_tok = os.environ.get("HF_TOKEN")
    if not hf_tok:
        tp = Path.home() / ".cache" / "huggingface" / "token"
        if tp.exists():
            hf_tok = tp.read_text(encoding="utf-8").strip()

    mlflow.set_tracking_uri(args.uri)
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(args.exp)
    exp_id = exp.experiment_id if exp else client.create_experiment(args.exp)

    for repo_id, name in [
        ("spuun/nanbeige4.3-3b-deq-v3", "v3-lora-r64"),
        ("spuun/nanbeige4.3-3b-deq-v4", "v4-full-ft-L512"),
        ("spuun/nanbeige4.3-3b-deq-v4.5", "v4.5-anytime-k1-ablation"),
    ]:
        try:
            backfill_repo(client, exp_id, repo_id, name, hf_tok)
        except Exception as e:
            print(f"[backfill] skipped {repo_id}: {e}", flush=True)


if __name__ == "__main__":
    main()
