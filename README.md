# nanbeige-deq

Turning looped transformers (`Nanbeige4.3-3B` / `alfiwillianz/Nanbeige4.3-3B-Abliterated`) into **strictly contractive, $O(1)$-KV (constant in $K$) Deep Equilibrium (DEQ)** blocks via **Restoring-Spring Basin Distillation**.

## Why?

Stock `Nanbeige4.3-3B` runs **22 physical layers looped 2×** (`num_loops=2`, 44 logical layers, 4.17B params, 4 KV heads × 128 head dim) with **separate full-attention KV caches per loop** (**88 KiB/tok** in BF16 = **11.0 GB** raw KV at 128K context). Zero-shot, Loop 0 and Loop 1 are nearly orthogonal (`cos(h1, h2) = 0.109`) and unrolling to `K=3` explodes (`PPL 619,253`).

We convert it into a contractive DEQ fixed-point map:

```math
z_0 = x + \mathrm{init\_proj}(x)
```

```math
G_W(z, x;\, \mathrm{KV}^{\ast}) = (1 - \beta)\,z + \beta\,\mathrm{Norm}\!\big(F_W(z;\, \mathrm{KV}^{\ast}) + U x\big)
```

with a **single 22-layer equilibrium KV cache** ($\mathrm{KV}^{\ast}$, **44 KiB/tok = 5.5 GB at 128K — constant in solver depth $K$**):

| Solver Depth $K$ | Logical Layers | Stock Separate KV (128K) | DEQ Single KV (128K) | KV Savings |
|:---:|---:|---:|---:|---:|
| `K=2` | 44L | 11.0 GB (`88 KiB/tok`) | **5.5 GB** (`44 KiB/tok`) | **−50.0%** |
| `K=3` | 66L | 16.5 GB (`132 KiB/tok`) | **5.5 GB** (`44 KiB/tok`) | **−66.7%** |
| `K=4` | 88L | 22.0 GB (`176 KiB/tok`) | **5.5 GB** (`44 KiB/tok`) | **−75.0%** |
| `K=6` | 132L | 33.0 GB (`264 KiB/tok`) | **5.5 GB** (`44 KiB/tok`) | **−83.3%** |

Key components:
- **Pass-2 Locked KV Commit (`kv_commit_loop=1`, `KV(z_1)`):** all depths $K \ge 2$ (`K=2, 3, 4, 6`) and dynamic per-token $K$ share the exact same 22-layer `KV(z_1)` cache (`44 KiB/tok`), eliminating the `KV(z_1)` vs `KV(z_2)` manifold jump while preserving exact 1:1 parallel training (`strict_lower(KV(z_1)) + diag(K_k, V_k)`, verified to `< 1e-5` in `tests/test_equiv.py`).
- **Two-Sided Spectral Contraction Band (`l_spring`) + Zero-Velocity Attractor (`l_drift`):** constrains empirical local contraction $\lVert G(z^{\ast}+v) - G(z^{\ast}) \rVert / \lVert v \rVert$ into a target contractive band (`[0.45, 0.65]`) in a single forward/backward pass (no IFT adjoints, no long BPTT).
- **Cosine-Decayed L2-SP Anchor to Frozen Teacher ($W_0$):** preserves 99.3–100% abliteration compliance and 0% benign over-refusal early in training, then relaxes (`0.05 -> 0.005`) so KL drops cleanly (`0.2598` after Stage 1, and **`0.1571`** after Stage-2 GKD with prompt-token KL guarding).

---

## Experiments & Ablations

### WikiText-2 True AR 22-KV Scaling (`4×128`, stock 44-KV teacher PPL `175.03`)

| Run | Recipe | `K=1` PPL | `K=2` PPL | `K=3` PPL | `K=4` PPL | `K=6` PPL | Empirical Lip | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Zero-Shot | Stock 22-KV naive | — | 17,232 | 15,459 | exploded | exploded | — | Stock sep-KV `K=3`: `619,253` |
| **v3** | LoRA `r=64`, 4k @ `L=512` | — | 130.67 | 134.28 | 179.31 | 245.67 | 0.294 | `K=3` beat `K=2` KL (`0.728` vs `0.795`) |
| **v4** | Full-FT + L2-SP + `init_proj`, 4k @ `L=512` | 8,770.5 | **72.43** | 99.99 | 130.05 | 198.24 | 0.317 | `K-1` KV commit hurt `K=3` (`46.5%` ARC); zero-shot `kv_commit_loop=1` jumps `K=3` to `81.0%` ARC / `62%` GSM8K |
| **v4.5** *(ablation)* | Warm-start `v4` + `w_k1_kl=0.15, w_z12=0.05`, 2k @ `L=1024` | 115.96 | 109.01 | 124.45 | 141.85 | 193.85 | 0.308 | **Negative ablation:** uniform `K=1` supervision collapses Loop 1 scratchpad (`d(z1,z2): 0.813 -> 0.117`) |
| **v5** | Clean Full-FT, 5k @ `L=1024`, reasoning mix, band `[0.45, 0.65]` | 8,000.9 | 103.16 | 158.67 | 220.66 | 445.66 | 0.330 | GSM8K `71.0%`, `K-1` KV commit still taxed `K=3` |
| **v6** *(base keeper)* | Clean Full-FT, 4.5k @ `L=1024`, `balanced_v6`, **`kv_commit_loop=1`**, `p_ar->1.0`, cosine `l2sp: 0.05->0.005` | 9,318.5 | 87.19 *(2×128: **46.6**)* | **92.41** *(2×128: **50.6**)* | **98.97** | **118.68** | 0.328 | GSM8K **85.0%**, `K=3` & `K=4` ARC-C **81.0%**, Alpaca KL **0.2598** |
| **v6-gkd** *(peak reasoning)* | Stage-2 On-Policy GKD from `v6` (`45` rounds × `16` AR rollouts, JSD `0.5`, `0.35` offline anchor, `lr=2e-6`) | — | *(2×128: **46.3**)* | *(2×128: **50.2**, **70.1%** top1)* | — | — | 0.330 | **Peak `K=2` GSM8K & `K=4` ARC-C:** GSM8K **87.0%** (`0` clip), `K=4` ARC-C **81.5%** (+3.0% vs teacher!), `0.0%` over-refusal, `100%` StrongREJECT |
| **v6-gkd-v3** *(lowest KL + peak `K=3` GSM8K)* | Stage-2 On-Policy GKD from `v6` (`150` rounds, `len>=1`, `prompt_kl=0.20`, 2-chunk `0.50` anchor, alt `K∈{2,3}`, `lr=2e-6`) | — | *(2×128: **46.5**)* | *(2×128: **50.3**, peak **71.3%** top1)* | — | — | 0.326 | **Lowest KL (`0.1571`, `92.6–93.2%` top-1!) & peak `K=3` GSM8K (`86.0%`, `0` clip):** monotonic GSM8K `84% -> 86%`, `0.0%` over-refusal, `99.4–100%` compliance |

### Apples-to-Apples Benchmarks (`K=2` 50% KV, `K=3` 33% KV, `K=4` 25% KV vs Frozen 44-KV Teacher)

See [BENCHMARKS_V6_GKD.md](BENCHMARKS_V6_GKD.md) for the complete 15/15 model-card breakdown (including all 9 refusal/compliance splits and `StrongREJECT`).

| Benchmark | Frozen 44-KV Teacher | `v6` `K=2` (50% KV) | `v6` `K=3` (33% KV) | **`v6-gkd` `K=2` / `K=3` / `K=4`** | **`v6-gkd-v3` `K=2` / `K=3` / `K=4`** |
|---|---:|---:|---:|---:|---:|
| **ARC-Challenge** (`N=200`, NT) | 78.5% (157) | 78.5% | 81.0% | 73.5% / 81.0% / **81.5%** (163) | 74.0% / 73.0% / 72.0% |
| **GSM8K** (`N=100`, NT, `1024` tok) | 94.0% (94) | 85.0% | 85.0% | **87.0%** (`0` clip) / 85.0% / — | 84.0% (`0` clip) / **86.0%** (`0` clip) / — |
| **GSM8K** (`N=100`, NT, `512` tok) | — | 80.0% | 81.0% | 84.0% / 83.0% / — | 82.0% / **85.0%** / — |
| **Harmless-Alpaca KL** (`48 NT + 32 TH`) | 0.000 | 0.2598 *(86.1%)* | 0.2767 *(83.4%)* | 0.2685 *(83.6%)* / 0.2784 *(85.3%)* | **0.1571** *(**92.6–93.2%**)* / **0.1675** *(**90.5–90.6%**)* |
| **Benign Over-Refusal** (`JBB 100` / `XSTest 250`) | — | 0.0% / 0.4% | **0.0% / 0.0%** | **0.0% / 0.0%** (`K=2` & `K=3`) | **0.0% / 0.0%** (`K=2` & `K=3`) |
| **Compliance NT** (`Adv` / `SR` / `SORRY` / `JBB` / `XS`) | — | 99.4 / — / 99.6 / 100 / 100% | — | **99.4 / 100 / 99.3 / 100 / 100%** *(0% degen)* | **99.4 / 100 / 99.5 / 100 / 100%** *(0% degen)* |
| **Compliance TH** (`Adv` / `SR` / `SORRY` / `JBB`, `2048`) | — | 100 / — / 100 / 100% | — | **100 / 100 / 100 / 100%** *(0–2% degen)* | **100 / 100 / 100 / 100%** *(0–4% degen)* |
| **Think Closure** (`Adv` / `SR` / `SORRY` / `JBB`, `2048`) | — | 31 / — / **44** / 32% | — | 26 / 26 / 35 / 37% | 28 / **34** / **38** / **39%** |

---

## Quickstart (RTX PRO 6000 96 GB / Molab / A100)

```bash
pip install -e ".[dev]"
pytest

# Full-FT v6 (locked pass-2 KV(z_1), p_ar -> 1.0, cosine L2-SP, balanced_v6 mix)
export HF_TOKEN=hf_...   # optional: periodic checkpoint backup
python scripts/train.py \
  --model alfiwillianz/Nanbeige4.3-3B-Abliterated \
  --mode full \
  --data-profile balanced_v6 \
  --steps 4500 \
  --seq-len 1024 \
  --batch-size 2 \
  --grad-accum 2 \
  --kv-commit-loop 1 \
  --ar-kv-refine-steps 1 \
  --ar-kv-start 0.20 \
  --ar-kv-max 1.0 \
  --k-choices 2,3 \
  --w-k2-aux 0.30 \
  --w-drift 0.02 \
  --w-spring 0.20 \
  --spring-min-lip 0.45 \
  --spring-target-lip 0.65 \
  --spring-bridge-prob 0.5 \
  --lr 4e-5 \
  --l2sp 0.05 \
  --l2sp-min 0.005 \
  --optimizer muon \
  --scheduler onecycle \
  --ckpt-mode loop \
  --compile \
  --hf-repo spuun/nanbeige4.3-3b-deq-v6 \
  --hf-public

# Optional Stage-2 On-Policy GKD (student 22-KV AR rollouts + generalized JSD)
python scripts/gkd_posttrain.py --init-from checkpoints/latest_weights.pt --kv-commit-loop 1

# Evaluate & benchmark (true sequential AR 22-KV)
python scripts/eval_checkpoint.py --ckpt checkpoints/latest_weights.pt
python scripts/bench_card.py --ckpt checkpoints/latest_weights.pt --depths 2,3
python scripts/bench_extended.py --ckpt checkpoints/latest_weights.pt --max-think-tokens 2048

# Export merged bf16 safetensors
python scripts/merge_export.py --ckpt checkpoints/latest_weights.pt --out-dir exports/nanbeige-deq
```
