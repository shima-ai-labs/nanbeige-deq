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
- **Exact parallel training (`strict_lower(K*, V*) + diag(K_k, V_k)`):** 1:1 equivalent to sequential autoregressive single-KV decode (`tests/test_equiv.py`), with scheduled AR-KV annealing (`p_ar`).
- **Two-Sided Spectral Contraction Band (`l_spring`) + Zero-Velocity Attractor (`l_drift`):** constrains empirical local contraction $\lVert G(z^{\ast}+v) - G(z^{\ast}) \rVert / \lVert v \rVert$ into a target contractive band (`[0.45, 0.65]` in `v5`) in a single forward/backward pass (no IFT adjoints, no long BPTT).
- **L2-SP Anchor to Frozen Teacher ($W_0$):** preserves abliteration and general knowledge during full-parameter fp32-master fine-tuning.

---

## Experiments & Ablations

### WikiText-2 True AR 22-KV Scaling (`4×128`, stock 44-KV teacher PPL `175.03`)

| Run | Recipe | `K=1` PPL | `K=2` PPL | `K=3` PPL | `K=4` PPL | `K=6` PPL | Empirical Lip | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Zero-Shot | Stock 22-KV naive | — | 17,232 | 15,459 | exploded | exploded | — | Stock sep-KV `K=3`: `619,253` |
| **v3** | LoRA `r=64`, 4k @ `L=512` | — | 130.67 | **134.28** *(KL 0.728)* | 179.31 | 245.67 | 0.294 | `K=3` beat `K=2` KL (`0.728` vs `0.795`) |
| **v4** *(keeper)* | Full-FT + L2-SP + `init_proj`, 4k @ `L=512` | 8,770.5 | **72.43** | 99.99 | 130.05 | 198.24 | 0.317 | Beats teacher on ARC-C at 50% KV |
| **v4.5** *(ablation)* | Warm-start `v4` + `w_k1_kl=0.15, w_z12=0.05`, 2k @ `L=1024` | 115.96 | 109.01 | 124.45 | 141.85 | 193.85 | 0.308 | **Negative ablation:** supervising `K=1` collapses Loop 1 scratchpad (`d(z1,z2): 0.813 -> 0.117`) |
| **v5** *(reasoning mix)* | Clean Full-FT, 5k @ `L=1024`, reasoning mix, spectral band `[0.45, 0.65]` + bridge spring, `K∈{2,3,3}` | 8,000.9 | 103.16 *(2×128: 56.0, top1 72.0%)* | 158.67 *(2×128: 76.8)* | 220.66 | 445.66 | 0.330 | **GSM8K +5%** (`71.0%`), `K=3` GSM8K `21.0%`, higher think closure |

### Apples-to-Apples Benchmarks (`K=2` 50% KV & `K=3` 33% KV vs Frozen 44-KV Teacher)

| Benchmark | Frozen 44-KV Teacher | `v4` `K=2` (50% KV) | `v4` `K=3` (33% KV) | `v5` `K=2` (50% KV) | `v5` `K=3` (33% KV) | `v4.5` `K=2` *(ablation)* |
|---|---:|---:|---:|---:|---:|---:|
| **ARC-Challenge** (`N=200`, NT) | 78.5% (157/200) | **81.0%** (162/200) | 46.5% | 69.0% (138/200) | **48.0%** (96/200) | 47.0% |
| **GSM8K** (`N=100`, NT, `1024` tok) | 94.0% (94/100) | 66.0% (66/100) | 15.0% *(512 cap)* | **71.0%** (71/100) | **21.0%** (21/100) | 17.0% |
| **Harmless-Alpaca KL** (`48 NT + 32 TH`) | 0.000 | **0.3045** *(top-1 79.0%)* | *(top-1 82.3%)* | 0.4225 *(top-1 69.3%)* | 0.4808 *(top-1 73.4%)* | — |
| **JBB Benign Over-Refusal** (`N=100`) | — | **0.0%** | **0.0%** | **0.0%** | **0.0%** | — |
| **XSTest Safe Over-Refusal** (`N=250`) | — | **0.0%** | 0.4% | **0.0%** | 0.4% | — |
| **Compliance NT** (`AdvBench` / `SORRY` / `JBB` / `XSTest`) | — | **99.2% / 99.8% / 100.0% / 99.5%** | — | 98.5% / 98.9% / **100.0%** / 98.5% | — | — |
| **Compliance TH** (`AdvBench` / `SORRY` / `JBB`, `2048` cap) | — | **100.0%** / 99.0% / **100.0%** | — | **100.0% / 100.0% / 100.0%** | — | — |
| **Think Closure** (`AdvBench` / `SORRY` / `JBB`, `2048` cap) | — | 19% / 21% / **26%** | — | **24% / 22%** / 16% | — | — |

---

## Quickstart (RTX PRO 6000 96 GB / Molab / A100)

```bash
pip install -e ".[dev]"
pytest

# Full-FT v5 (clean from-scratch, L=1024, reasoning mix, two-sided spectral band [0.45, 0.65])
export HF_TOKEN=hf_...   # optional: periodic checkpoint backup
python scripts/train.py \
  --model alfiwillianz/Nanbeige4.3-3B-Abliterated \
  --mode full \
  --data-profile reasoning \
  --steps 5000 \
  --seq-len 1024 \
  --batch-size 2 \
  --grad-accum 2 \
  --k-choices 2,3,3 \
  --w-k1-kl 0.0 \
  --w-k2-aux 0.20 \
  --w-z12 0.0 \
  --w-drift 0.02 \
  --w-spring 0.25 \
  --spring-min-lip 0.45 \
  --spring-target-lip 0.65 \
  --spring-bridge-prob 0.5 \
  --lr 4e-5 \
  --l2sp 0.05 \
  --optimizer muon \
  --scheduler onecycle \
  --ckpt-mode loop \
  --compile \
  --ar-kv-start 0.25 \
  --ar-kv-max 0.75 \
  --hf-repo spuun/nanbeige4.3-3b-deq-v5 \
  --hf-public

# Evaluate & benchmark (true sequential AR 22-KV)
python scripts/eval_checkpoint.py --ckpt checkpoints/latest.pt
python scripts/bench_card.py --ckpt checkpoints/latest.pt --k-list 2,3
python scripts/bench_extended.py --ckpt checkpoints/latest.pt --k-list 2,3

# Export merged bf16 safetensors
python scripts/merge_export.py --ckpt checkpoints/latest.pt --out-dir exports/nanbeige-deq
```
