# nanbeige-deq

Turning looped transformers (`Nanbeige4.3-3B` / `alfiwillianz/Nanbeige4.3-3B-Abliterated`) into **strictly contractive, $O(1)$-KV Deep Equilibrium (DEQ)** blocks via **Restoring-Spring Basin Distillation**.

## Why?

Stock `Nanbeige4.3-3B` runs 22 physical layers looped 2× (`num_loops=2`, 44 logical layers) with **separate full-attention KV caches per loop** (`176 KiB/token` in FP16 -> ~22 GiB raw KV at 128K). Zero-shot, Loop 0 and Loop 1 are nearly orthogonal (`cos(h1, h2) = 0.109`) and unrolling to `K=3` explodes (`PPL 619,253`).

We convert it into a contractive DEQ map:
$$G_W(z, x;\, \text{KV}^*) = (1 - \beta)\,z + \beta\,\text{Norm}\!\big(F_W(z;\, \text{KV}^*) + U x\big)$$
with a **single 22-layer equilibrium KV cache** ($\text{KV}^*$, **88 KiB/tok — constant in solver depth $K$**):
- **Exact parallel training (`strict_lower(K*, V*) + diag(K_k, V_k)`):** 1:1 equivalent to sequential autoregressive single-KV decode.
- **Restoring-Spring Basin (`l_spring`) + Zero-Velocity Attractor (`l_drift`):** ported from `pudding-seg`, forcing the local Jacobian spectral radius $\rho(J_G(z^*)) < 1$ in a single forward/backward pass (no IFT adjoints, no long BPTT).

---

## Pilot Results (300 steps, ~600K tokens, Rank-32 LoRA, 1× A100-40GB, 22 min)

Evaluated with **true sequential autoregressive 22-layer single-KV decode** (50% of stock KV) on WikiText-2 (`4×128`):

| Depth $K$ | Before (Zero-Shot Single-KV) | After 300 Steps (`AR deq_kv`) | KL vs 44-KV Teacher | Top-1 Agree | Last Rel Diff |
|:---:|---:|---:|---:|---:|---:|
| `K=2` | PPL 17,232 *(blank)* | **PPL 101.6** | 0.78 | 54.7% | 0.666 |
| `K=3` | PPL 15,459 *(stock sep-KV: 619,253)* | **PPL 102.9** | 0.88 | 56.1% | **0.078** |
| `K=4` *(unseen)* | exploded | **PPL 119.5** | 1.06 | 49.6% | **0.035** |
| `K=6` *(unseen, 132 layers)* | exploded | **PPL 180.0** | 1.45 | 43.1% | **0.020** |

- **Empirical local contraction ratio** $\|G(z^*+v) - G(z^*)\| / \|v\| = \mathbf{0.3002}$ ($< 1 \Rightarrow$ strictly contractive; $\bar\beta = 0.801$).

---

## Quickstart (RTX 6000 96 GB / Molab / A100)

```bash
pip install -e ".[dev]"
pytest

# Full resumable run starting from the loop-aware abliterated checkpoint
export HF_TOKEN=hf_...   # optional: periodic checkpoint backup
python scripts/train.py \
  --model alfiwillianz/Nanbeige4.3-3B-Abliterated \
  --steps 4000 \
  --seq-len 512 \
  --batch-size 8 \
  --grad-accum 1 \
  --rank 64 \
  --ckpt-mode loop \
  --save-every 250 \
  --hf-repo spuun/nanbeige4.3-3b-deq-ckpts

# Resume after timeout/disconnect
python scripts/train.py --resume checkpoints/latest.pt ...

# Evaluate & merge clean bf16 safetensors
python scripts/eval_checkpoint.py --ckpt checkpoints/latest.pt
python scripts/merge_export.py --ckpt checkpoints/latest.pt --out-dir exports/nanbeige-deq
```
