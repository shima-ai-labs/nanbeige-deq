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

## Run 3 Results (4,000 steps, 16.4M tokens, Rank-64 LoRA, Muon + OneCycle, RTX PRO 6000)

Evaluated with **true sequential autoregressive 22-layer single-KV decode** (`88 KiB/tok`, 50% of stock KV) on WikiText-2 (`4×128`, stock 44-KV teacher PPL `175.03`):

| Depth $K$ | Before (Zero-Shot Single-KV) | Run 3 (`AR deq_kv`, 4k steps) | KL vs 44-KV Teacher | Top-1 Agree | Last Rel Diff |
|:---:|---:|---:|---:|---:|---:|
| `K=2` (44L) | PPL 17,232 *(blank)* | **PPL 130.67** | 0.795 | 57.7% | 0.588 |
| **`K=3` (66L)** | PPL 15,459 *(stock sep-KV: 619,253)* | **PPL 134.28** | **0.728** | **62.8%** | **0.062** |
| `K=4` *(unseen, 88L)* | exploded | **PPL 179.31** | 0.823 | 59.4% | **0.032** |
| `K=6` *(unseen, 132L)* | exploded | **PPL 245.67** | 1.097 | 52.0% | **0.020** |

- **Empirical local contraction ratio** $\|G(z^*+v) - G(z^*)\| / \|v\| = \mathbf{0.2944}$ ($< 1 \Rightarrow$ strictly contractive; $\bar\beta = 0.804$).
- **`K=3` beats `K=2`** in KL (`0.728` vs `0.795`) and top-1 agreement (`62.8%` vs `57.7%`) with zero extra KV memory.

---

## Quickstart (RTX 6000 96 GB / Molab / A100)

```bash
pip install -e ".[dev]"
pytest

# Full-FT v4 (fp32 master layers + frozen bf16 teacher + L2-SP + init_proj + hinge spring + AR-KV annealing)
export HF_TOKEN=hf_...   # optional: periodic checkpoint backup
python scripts/train.py \
  --model alfiwillianz/Nanbeige4.3-3B-Abliterated \
  --mode full \
  --steps 4000 \
  --seq-len 512 \
  --batch-size 8 \
  --grad-accum 1 \
  --lr 4e-5 \
  --l2sp 0.05 \
  --optimizer muon \
  --scheduler onecycle \
  --ckpt-mode loop \
  --compile \
  --hf-repo spuun/nanbeige4.3-3b-deq-v4

# Resume after timeout/disconnect
python scripts/train.py --resume checkpoints/latest.pt ...

# Evaluate & merge clean bf16 safetensors
python scripts/eval_checkpoint.py --ckpt checkpoints/latest.pt
python scripts/merge_export.py --ckpt checkpoints/latest.pt --out-dir exports/nanbeige-deq
```
