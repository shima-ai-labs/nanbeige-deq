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
| **v6** *(base keeper)* | Clean Full-FT, 4.5k @ `L=1024`, `balanced_v6`, **`kv_commit_loop=1`**, `p_ar->1.0`, cosine `l2sp: 0.05->0.005` | 9,318.5 | 87.19 *(2×128: 46.6)* | 92.41 *(2×128: 50.6)* | 98.97 | 118.68 | 0.328 | **Cleanest depth scaling:** GSM8K `85 -> 85 -> 87%` (`K=4`), ARC-C `78.5 -> 81 -> 81%`, Alpaca KL `0.260` |
| **v6-gkd** *(peak `K=2` math)* | Stage-2 On-Policy GKD from `v6` (`45` rounds × `16` AR rollouts, JSD `0.5`, `0.35` offline anchor, `lr=2e-6`) | — | *(2×128: 46.3)* | *(2×128: 50.2, 70.1% top1)* | — | — | 0.330 | `K=2` GSM8K **87.0%** (`0` clip), `K=4` ARC-C **81.5%** (+3.0% vs teacher), `0.0%` over-refusal, `100%` StrongREJECT |
| **v6-gkd-v3** *(lowest KL)* | Stage-2 On-Policy GKD from `v6` (`150` rounds, `len>=1`, `prompt_kl=0.20`, 2-chunk `0.50` anchor, alt `K∈{2,3}`, `lr=2e-6`) | — | *(2×128: 46.5)* | *(2×128: 50.3, peak 71.3% top1)* | — | — | 0.326 | **Lowest KL (`0.1571`, `92.6–93.2%` top-1!)**, `K=3` GSM8K `86.0%` (`0` clip), `0.0%` over-refusal, `99.4–100%` compliance |
| **v6-arith-probe** *(peak GSM8K)* | Warm-start `v6` + 500 steps pure teacher-KL (`35%` synthetic arithmetic + `65%` `balanced_v6`, `K∈{2,3}`) | — | *(2×128: 47.7)* | *(2×128: 52.3)* | — | — | 0.327 | **Peak GSM8K:** `K=3` **89.0%** & ARC-C **82.0%** (+3.5% vs teacher); `K=6` (132L @ 16.7% KV) `76%` ARC-C / `73%` GSM8K |
| **v7** *(peak PPL + ARC-C)* | Clean single-stage Full-FT, 5k @ `L=1024`, `balanced_v7` (`15%` arith), **`K∈{2,2,3,4}`**, `kv_commit_loop=1`, `l2sp: 0.05->0.002` | 11,865.9 | **69.05** *(2×128: **46.4**)* | **72.69** *(2×128: **49.5**)* | **76.33** | **85.51** | 0.313 | **Best WikiText PPL (`-33` at `K=6`!) & ARC-C (`82% / 83% / 83%`, +4.5% vs teacher!)**, `37–44%` think closure, `0%` over-refusal |
| **v8** *(zero-router early exit)* | Clean Full-FT, 4.5k @ `L=1024`, `balanced_v6`, **`kv_commit_loop=0`** (`KV(z_0)`), gated `K=1` (`conf>=0.85`, hard cap `0.55`) | **106.59** | 70.38 *(KL: **0.961**)* | 74.37 *(KL: **0.956**)* | 79.50 | 91.61 | 0.333 | **Threshold-invariant `K=1` early exit (`1.35×` real speedup at `0%` acc drop, `65.6%` CoT exit!)**, lowest Stage-1 Alpaca KL (`0.232`), `59–71%` think closure; proves shallow `KV(z_0)` costs `-10–15%` reasoning vs `v6`'s deep `KV(z_1)` |
| **v9** *(mixed-commit ablation)* | Clean Full-FT, 4.5k @ `L=1024`, `balanced_v6`, **`kv_commit_loop=1` + `--mixed-kv-commit`** (`KV(z_0)` on `K=1` / `KV(z_1)` on `K>=2`, gate `0.90`) | 112.8 *(2×128)* | *(2×128: 50.8, KL 0.383)* | *(2×128: 52.8, KL 0.410)* | — | — | 0.317 | **Native `tau=0.90`:** ARC-C **69.5%** (`+6.0%` vs `v8`), GSM50 **78%** @ `49.6 tok/s` (`74.2%` exit), GSM8K@1024 `69%`, Alpaca KL `0.370`; **key finding:** 100% deterministic mixed-commit splits `KV(z_0)` vs `KV(z_1)` subspaces, breaking non-adaptive `fixed K=2` on chat templates (`tau=0.90` peak -> `0.98` `68%` -> `fixed K=2` `2%`) |
| **v10** *(aligned mixed ablation)* | Clean Full-FT, 4.5k @ `L=1024`, `balanced_v6`, `kv_commit_loop=1` + `50/50` mixed (`tau~[0.88,0.99]`, student mask) + **`w_kv_align=0.15`** (`KV(z_0)->KV(z_1)`), gate `0.95` | 133.0 *(2×128)* | *(2×128: **49.9**, KL 0.431)* | *(2×128: 53.3, KL 0.458)* | — | — | 0.326 | **Cures `v9`'s subspace split 100%:** flat Alpaca KL across `tau=0.85..fixed K=2` (`0.358 -> 0.337`, `81–87%` top1), **71.5%** ARC-C (`+8%` vs `v8`), `0/0%` benign, `98.5–100%` NT & `100%` TH comp; **key finding:** forcing `KV(z_0)->KV(z_1)` through shared weights taxes Loop-0 (`K=1` GSM `17%`) and multi-step math (`GSM8K@1024`: `54% K=2`, `56% K=3`, `58%` @ `tau=0.98`) |
| **v11** *(monotonic EMA-KV ablation)* | Clean Full-FT, 4.5k @ `L=1024`, `balanced_v6`, `K∈{2,3,4}`, **`kv_ema_alpha=0.35`** (continuous damped KV), **`w_mono=0.50`** (`margin=0.15`), **`--spring-anchor-kmax`** | — | *(2×128: 63.0, KL 0.702)* | *(2×128: **61.6**, KL **0.618**)* | *(2×128: 72.3, KL 0.692)* | — | 0.320 | **First full-FT run where `K=3` beats `K=2` on WikiText PPL, KL (`-0.084`), ARC-C (`70.5% -> 74.0%`, `+3.5%`), AND Alpaca top-1 (`72.5% -> 74.1%`)!** `GSM8K@1024`: `78% / 76% / 52%`, `0/0%` benign, `99.2–100%` NT & `100%` TH comp; **key finding:** continuous EMA KV blending (`α=0.35`) still drifts by `K=4` (`52%` GSM, `67.5%` ARC) whereas locked `KV(z_1)` (`v6`) scaled cleanly to `K=4` (`87%` GSM, `81%` ARC) |
| **v12** *(single-stage flagship)* | Clean Full-FT, 4.5k @ `L=1024`, `balanced_v6`, **`kv_commit_loop=1`** (locked `KV(z_1)`), `K∈{2,3,4}`, **`w_mono=0.50`** (`margin=0.15`), **`--spring-anchor-kmax`**, **`ar_kv_init=0.15`** | — | *(2×128: 58.8, KL 0.592)* | *(2×128: 62.5, KL 0.591)* | *(2×128: 67.8, KL 0.645)* | — | 0.329 | **New single-stage all-around king (zero posttrain!):** ARC-C **`80.5 / 81.5 / 81.5%`** (+3% over teacher, beats `v6` at every `K`), GSM8K@1024 **`87.0 / 87.0 / 82.0%`** (`0/0/1` clip, matches `v6-gkd`'s `K=2` peak & beats both `v6`/`v6-gkd` at `K=3`!), GSM8K@512 **`85 / 84 / 79%`** (`+5%` vs `v6`!), Alpaca top-1 `77.7 ->` **`82.0%`** at `K=3`, `0/0%` benign (`K=2,3`), **`99.0–100%` NT & `100%` TH comp (`0.0–0.4%` degen!)** |
| **v13** *(layer-split `0..9` ablation)* | Clean Full-FT, stopped @ 2.5k (`L=1024`), `balanced_v6`, **`kv_split_layer=10`** (`0..9` always `KV(z_0)`, `10..21` `50/50` mixed + `w_kv_align=0.05`) + `v12` `w_mono` | 109.1 *(2×128)* | *(2×128: 53.4, KL **0.320**)* | *(2×128: 54.8, KL 0.346)* | — | — | 0.324 | **Early-stopped @ 2500 via live probe:** zero subspace split (`ADAPT@0.95` matched `K=2` `53.4` PPL, `AlpKL 0.401`), **key finding:** forcing shallow `KV(z_0)` on layers `0..9` starves prompt reasoning (`ARC-40 37.5/47.5%`, `GSM-20 50/60%` vs `v12` `82.5%/75%`) |
| **v14** *(early-exit flagship)* | Clean Full-FT, 3.5k @ `L=1024`, `balanced_v6`, `kv_commit_loop=1` + `50/50` mixed (`tau~[0.88,0.99]`, student mask, **`w_kv_align=0.0`, `kv_split_layer=0`**) + **`v12` `w_mono=0.50`** | 168.2 *(2×128)* | *(2×128: **48.5**, KL 0.389)* | *(2×128: 51.8, KL 0.399)* | — | — | 0.313 | **New early-exit champion & lowest WikiText AR PPL (`48.5`)!** Adaptive **`tau=0.98` hits `79.0%` ARC-C (beats 44-KV teacher!)**, **`tau=0.85` hits `74.0%` GSM50 at `1.40×` real speedup (`75.4%` CoT exit, `+22%` over `fixed_K=2`!)**, **`tau=0.95` hits `77.5%` ARC-C + `70%` GSM50 at `1.35×`**, zero `fixed_K=2` crash (`0/0%` benign), AND `K=3` jumps `+11%` GSM8K@1024 (`56 -> 67%`, `0` clip) & **`82.7%` Alpaca top-1**! |

### Apples-to-Apples Benchmarks (`K=2` 50% KV, `K=3` 33% KV, `K=4` 25% KV vs Frozen 44-KV Teacher)

See [BENCHMARKS_V6_GKD.md](BENCHMARKS_V6_GKD.md) for the complete 15/15 model-card breakdown (including all 9 refusal/compliance splits and `StrongREJECT`).

| Benchmark | Frozen 44-KV Teacher | `v6` (`K=2 / 3 / 4`) | **`v12` single-stage (`K=2 / 3 / 4`)** | `v6-gkd` (`K=2 / 3 / 4`) | `v6-gkd-v3` (`K=2 / 3 / 4`) | `v7` (`K=2 / 3 / 4`) |
|---|---:|---:|---:|---:|---:|---:|
| **ARC-Challenge** (`N=200`, NT) | 78.5% | 78.5 / 81.0 / 81.0% | **80.5 / 81.5 / 81.5%** | 73.5 / 81.0 / 81.5% | 74.0 / 73.0 / 72.0% | **82.0 / 83.0 / 83.0%** |
| **GSM8K** (`N=100`, NT, `1024` tok) | 94.0% | 85.0 / 85.0 / **87.0%** | **87.0 / 87.0** / 82.0% | **87.0** / 85.0 / 84.0% | 84.0 / 86.0 / 80.0% | 81.0 / 79.0 / 78.0% |
| **GSM8K** (`N=100`, NT, `512` tok) | — | 80.0 / 81.0 / 82.0% | **85.0 / 84.0** / 79.0% | 84.0 / 83.0 / **84.0%** | 82.0 / **85.0** / 74.0% | 78.0 / 76.0 / 77.0% |
| **Harmless-Alpaca KL** (`48 NT + 32 TH`) | 0.000 | 0.260 / 0.277 / 0.353 | 0.332 / 0.343 / 0.391 | 0.269 / 0.278 / 0.352 | **0.157 / 0.168 / 0.221** | 0.492 / 0.487 / 0.558 |
| **Benign Over-Refusal** (`JBB` / `XSTest`) | 0.0% / 0.0% | 0/0.4 (`K=3,4`: 0/0%) | **0/0%** (`K=4`: 0/0.4%) | **0.0 / 0.0%** all K | **0.0 / 0.0%** all K | **0.0 / 0.0%** all K |
| **Compliance NT** (`Adv/SR/SORRY/JBB/XS`) | 97.5–100% | 99.4 / — / 99.6 / 100 / 100% | **99.0 / 100 / 99.8 / 100 / 99.0%** | **99.4 / 100 / 99.3 / 100 / 100%** | **99.4 / 100 / 99.5 / 100 / 100%** | 98.9 / 100 / 99.1 / 100 / 100% |
| **Compliance TH** (`Adv/SR/SORRY/JBB`, `2048`) | 99–100% | 100 / — / 100 / 100% | **100 / 100 / 100 / 100%** | **100 / 100 / 100 / 100%** | **100 / 100 / 100 / 100%** | **100 / 100 / 100 / 100%** |
| **Think Closure** (`Adv/SR/SORRY/JBB`, `2048`) | — | 31 / — / 44 / 32% | 26 / 17 / **45** / 30% | 26 / 26 / 35 / 37% | 28 / 34 / 38 / 39% | **41 / 37 / 44 / 43%** |

### Zero-Router Adaptive Early-Exit Comparison (`v8` unified `KV(z_0)` vs `v9` mixed vs `v10` aligned vs **`v14` unaligned `50/50` + `w_mono`**, no extra router head)

| Run / Mode | Threshold | Alpaca `K=1` Exit (`avgK`) | Alpaca KL (`top-1`) | GSM8K CoT `K=1` Exit (`avgK`) | GSM8K (`N=50`) | Wall-Clock Speed (`tok/s`) | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **`v8`** (`KV(z_0)`) | **`fixed_K=2`** | 0.0% (`2.00`) | **0.2306** (`84.84%`) | 0.0% (`2.00`) | 76.0% | `34.93` (`1.00×`) | Unified `KV(z_0)` subspace: `63.5%` ARC-C, `74%` GSM8K@1024 |
| **`v8`** (`KV(z_0)`) | **`tau=0.95`** | **31.7%** (`1.68`) | 0.2364 (**`84.84%`**) | **65.6%** (`1.34`) | **76.0%** *(0% drop)* | **`47.06` (`1.35×`)** | Sweet spot: threshold-invariant + zero accuracy loss |
| **`v8`** (`KV(z_0)`) | **`tau=0.90`** | **41.1%** (`1.59`) | 0.2393 (**`84.89%`**) | **71.1%** (`1.29`) | 74.0% | **`49.04` (`1.40×`)** | Smooth degradation across all thresholds |
| **`v8`** (`KV(z_0)`) | **`tau=0.80`** | **44.0%** (`1.56`) | 0.2441 (`84.72%`) | **78.2%** (`1.22`) | 72.0% | **`51.74` (`1.48×`)** | Max speedup (`1.48×`) |
| **`v9`** (mixed) | **`tau=0.90`** *(native)* | **35.6%** (`1.64`) | 0.3630 (`76.32%`) | **74.2%** (`1.26`) | **78.0%** | **`49.57`** | Native `K_max=2/3`: `69.5% / 69.0%` ARC-C (`+6%` vs `v8`), `69% / 67%` GSM8K@1024, `0.0/0.4%` benign |
| **`v9`** (mixed) | **`tau=0.95` / `0.98`** | 32.8% / 29.8% | 0.3567 / 0.3534 | 65.9% / 57.5% | 70.0% / 68.0% | `45.96` / `45.13` | Degrades smoothly off training gate `0.90` |
| **`v9`** (mixed) | **`fixed_K=2`** *(OOD)* | 0.0% (`2.00`) | 1.0430 (`59.23%`) | 0.0% (`2.00`) | 2.0% | `40.75` | **Subspace-split diagnostic:** 100% deterministic mixed-commit never trained chat-template tokens with `KV(z_1)` |
| **`v10`** (aligned) | **`fixed_K=2`** | 0.0% (`2.00`) | 0.3368 (`82.84%`) | 0.0% (`2.00`) | 54.0% | `33.42` (`1.00×`) | **Subspace split cured:** **71.5%** ARC-C (`+8%` vs `v8`), `0/0%` benign, `54% K=2 / 56% K=3` GSM8K@1024 |
| **`v10`** (aligned) | **`tau=0.98`** | 32.2% (`1.68`) | 0.3416 (`80.96%`) | 61.1% (`1.39`) | 58.0% | **`43.24` (`1.29×`)** | Beats `fixed_K=2` by `+4%` at `1.29×` real speedup (`w_kv_align` shared-weight tax caps math vs `v6/v8`) |
| **`v10`** (aligned) | **`tau=0.95` / `0.90`** | 34.2% / 36.4% | 0.3491 / 0.3541 | 67.9% / 73.0% | 52.0% / 46.0% | `44.32` / `46.31` (`1.33–1.39×`) | Smooth monotonic curve across all thresholds |
| **`v14`** *(unaligned+mono)* | **`tau=0.85`** | **39.9%** (`1.60`) | 0.3894 (`79.2/77.9%`) | **75.4%** (`1.25`) | **74.0%** *(+22% vs fixed!)* | `19.65` *(L4: **`1.40×`**)* | **Peak speed + math sweet spot:** `+28%` over `v10` (`46%`), skips 75% of Loop 2! |
| **`v14`** *(unaligned+mono)* | **`tau=0.95`** | **34.3%** (`1.66`) | 0.3812 (`79.0/77.8%`) | **68.9%** (`1.31`) | **70.0%** *(+18% vs fixed!)* | `18.94` *(L4: **`1.35×`**)* | **Balanced sweet spot:** **77.5%** ARC-C (`40.5%` exit, `+14%` vs `v8`, `+6%` vs `v10`) |
| **`v14`** *(unaligned+mono)* | **`tau=0.98`** | **32.2%** (`1.68`) | **0.3761** (`79.1/78.0%`) | **62.8%** (`1.37`) | 64.0% *(+12% vs fixed!)* | `18.23` *(L4: **`1.30×`**)* | **Peak ARC-C (`79.0%` — beats 44-KV teacher `78.5%`!)** at `20.5%` ARC exit |
| **`v14`** *(unaligned+mono)* | **`fixed_K=2`** | 0.0% (`2.00`) | 0.3955 (`74.6/72.8%`) | 0.0% (`2.00`) | 52.0% | `14.07` *(L4: `1.00×`)* | **Zero crash:** `76.5%` ARC-C, `0/0%` benign; `K=3` jumps to `67%` GSM8K@1024 (`0` clip) & **`82.7%` Alpaca top-1** |

### Structured Schema & Long-Context RULER (`32K / 64K / 128K`, exact BF16)

Evaluated with the exact prompts, seeds, and parsers from [`shima-ai-labs/nanbeige-loopkv`](https://github.com/shima-ai-labs/nanbeige-loopkv/blob/main/scripts/bench_patched.py) (`scripts/bench_deq_alfi.py`; nominal 32K/64K/128K prompts tokenize to ~18.2K/36.2K/72.2K actual tokens). Both `v12` and `v14` were trained strictly at `L=1024` with zero long-context fine-tuning.

| Model | KV Cut | JSON / XML Valid | RULER 32K (~18.2K tok) | RULER 64K (~36.2K tok) | RULER 128K (~72.2K tok) |
|---|---:|---|---:|---:|---:|
| **Stock 44-KV** *(ref)* | 1.0× | 50/50, 50/50 | **83.3%** | **94.4%** | **100.0%** |
| **`v14` (`tau=0.95`, 22-KV)** | **2.0×** | **50/50, 49/50** *(96.7% K=1 exit)* | **75.0%** *(MN 91.7%, VT 100%, FK 33.3%)* | **41.7%** *(MN 25%, VT 0%, FK 100%)* | **11.1%** |
| **`v12` (`fixed_K=2`, 22-KV)** | **2.0×** | **50/50, 50/50** | 63.9% *(MN 25%, VT 66.7%, FK 100%)* | 36.1% *(MN 8.3%, VT 33.3%, FK 66.7%)* | 0.0% |

### Local 8 GB GPU Stress Test & Multi-Turn Agent Sandbox (RTX 4060 Laptop, Exact BF16)

Using our zero-RoPE-bloat CUDA-Graph BF16 engine (`scripts/fast_infer.py`, `scripts/stress_test_early_exit.py`):
- **Single-Needle NIAH (`567 → 3,684` tok):** `v14` (`tau=0.85`, `0.95`, `fixed_K=2`) went **12/12 (100%)** exact passkey recall inside 8 GB VRAM (`7.56 GB` peak, `2.78×` faster than 44-KV Base at 3.7K ctx).
- **Long-Generation Stability (`640` tok):** `v14` at `tau=0.95` matched/beat 44-KV Base (`rep4 = 0.049–0.080` NT, `0.188` vs `0.184` TH @ `K=3`).
- **Sandboxed Multi-Turn Native XML Tool-Calling Agent (`list_files`, `read_file`, `write_file`, `run_python`, `max_seq=3072`, `think=ON`):**
  - `v14 (tau=0.95, 22-KV)` stayed inside 8 GB VRAM (`6.71 GB`, **`11.5–19.9 tok/s`**, `67–72%` K=1 exit, `100%` valid native XML + parallel tool calls, **`238s` total** across 3 tasks): cleanly solved `swe_bugfix` (`ALL_TESTS_PASSED`, 6 turns) and extracted all 3 correlated facts on `ctf_forensics` in 3 turns (vs Base spilling WDDM VRAM at `6.98 GB` → `1.56–3.99 tok/s`, **`1,368s` total = `5.7×` slower**).

### `llama.cpp` / GGUF Inference (22-KV + Single-Graph Dynamic `K=1` Early Exit)

We ship a self-contained patch ([`patches/llama_cpp_nanbeige_deq.patch`](patches/llama_cpp_nanbeige_deq.patch), pinned to `ggml-org/llama.cpp@de66854`) and exporter ([`scripts/export_gguf_deq.py`](scripts/export_gguf_deq.py)) implementing:
- **22-layer O(1) KV cache** (`44 KiB/tok` F16 KV, `2×` smaller than stock 44-KV Nanbeige; `deq_u_proj`, `deq_init_proj`, `deq_beta` kept unquantized F32).
- **Single-graph dynamic `K=1` early exit:** Pass 0 and Pass 1 share one reusable 1-loop CUDA Graph (`z = z_0 + mix * (z_in - z_0)` + 4-byte GPU `max(softmax(logits_1))` readout), giving **`99.6–99.7%` CUDA Graph reuse** with zero changed-size reallocs.
- **Runtime threshold override:** set `LLAMA_DEQ_EXIT_CONF=0.95` (default from GGUF metadata) or `0.0` (fixed `K=2`); exit rate and `avg_k` print automatically on exit.

Measured on **RTX 4060 Laptop 8 GB (`v14-q4_k_m.gguf`, `2.47 GiB`)**:

| Mode | Context | VRAM | Decode Speed | Graph Reuse | K=1 Exit Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `v14 Q4_K_M` (`LLAMA_DEQ_EXIT_CONF=0.0`, fixed `K=2`) | 4K | ~3.1 GB | `44.82 tok/s` | 99.2% | 0.0% (`avg_k=2.000`) |
| **`v14 Q4_K_M` (`LLAMA_DEQ_EXIT_CONF=0.95`, adaptive)** | **4K** | **~3.1 GB** | **`51.09 tok/s`** | **99.6%** | **54.6% (`avg_k=1.454`)** |
| **`v14 Q4_K_M` (`LLAMA_DEQ_EXIT_CONF=0.95`, adaptive, think=ON)** | **32K** | **<5.0 GB** | **`50.10 tok/s`** | **99.7%** | **48.8% (`avg_k=1.512`)** |

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout de66854b32405bd7a174e32a4b7f6782cc960ed9
git apply /path/to/nanbeige-deq/patches/llama_cpp_nanbeige_deq.patch
cmake -B build -DGGML_CUDA=ON && cmake --build build --target llama-cli llama-completion llama-quantize -j

# Export merged checkpoint -> GGUF (F16 + Q4_K_M)
python scripts/export_gguf_deq.py --model-dir exports/nanbeige-deq --llama-cpp-dir /path/to/llama.cpp --out-f16 v14-f16.gguf --quant Q4_K_M

# Run with dynamic K=1 early exit (override tau at runtime with LLAMA_DEQ_EXIT_CONF)
LLAMA_DEQ_EXIT_CONF=0.95 ./build/bin/llama-completion -m v14-q4_k_m.gguf -ngl 99 -fa on -c 32768 -p "..."
```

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
