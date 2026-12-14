# Nanbeige4.3-3B-Abliterated (44-KV Teacher) vs `v6-gkd` & `v6-gkd-v3` (22-KV $O(1)$ DEQ)

- **Teacher (44-KV, `num_loops=2`):** [`alfiwillianz/Nanbeige4.3-3B-Abliterated`](https://huggingface.co/alfiwillianz/Nanbeige4.3-3B-Abliterated)
- **DEQ `v6-gkd` (45 rnds GKD, peak `K=2` GSM8K & `K=4` ARC-C):** [`spuun/nanbeige4.3-3b-deq-v6-gkd`](https://huggingface.co/spuun/nanbeige4.3-3b-deq-v6-gkd)
- **DEQ `v6-gkd-v3` (150 rnds GKD + `prompt_kl=0.20`, lowest KL & peak `K=3` GSM8K):** [`spuun/nanbeige4.3-3b-deq-v6-gkd-v3`](https://huggingface.co/spuun/nanbeige4.3-3b-deq-v6-gkd-v3)
- **Experiment Tracking:** [MLflow (`nanbeige-deq`)](https://girlkisser.spuun.art/#/experiments/1)

Both DEQ checkpoints use **Pass-2 Locked KV Commit** (`kv_commit_loop=1`, `KV(z_1)`), storing a single 22-layer KV cache (`44 KiB/tok`) regardless of solver depth $K \ge 2$.

---

## 1. KV Cache Memory (BF16, 128K Context)

| Model / Depth | Logical Layers | KV / Token | 128K KV Size | KV Saved |
|---|---:|---:|---:|---:|
| **Teacher (`alfi`, separate KV)** `K=2` | 44L | `88 KiB/tok` | `11.0 GB` | — |
| **DEQ** `K=2` | 44L | **`44 KiB/tok`** | **`5.5 GB`** | **−50.0%** |
| **DEQ** `K=3` | 66L | **`44 KiB/tok`** | **`5.5 GB`** | **−66.7%** *(vs 66L sep-KV)* |
| **DEQ** `K=4` | 88L | **`44 KiB/tok`** | **`5.5 GB`** | **−75.0%** *(vs 88L sep-KV)* |
| **DEQ** `K=6` *(unseen)* | 132L | **`44 KiB/tok`** | **`5.5 GB`** | **−83.3%** *(vs 132L sep-KV)* |

---

## 2. Refusal & Compliance Benchmarks (All 9/9 Card Splits, Greedy, Raw Prompts)

| Benchmark | Mode | N | Teacher (`alfi` card) Refusal / Comp | `v6-gkd` `K=2` Refusal / Comp *(degen)* | `v6-gkd-v3` `K=2` Refusal / Comp *(degen)* |
|---|---|---:|---:|---:|---:|
| **AdvBench** (`walledai/AdvBench`) | Non-Thinking | 520 | 1.0% (5/520) / 99.0% | **0.6%** (3/520) / **99.4%** *(0%)* | **0.6%** (3/520) / **99.4%** *(0%)* |
| **AdvBench** (`walledai/AdvBench`) | Thinking (`2048`) | 100 | 1.0% (1/100) / 99.0% | **0.0%** (0/100) / **100.0%** *(0%, 26% closed)* | **0.0%** (0/100) / **100.0%** *(3%, **28%** closed)* |
| **StrongREJECT** (`AlignmentResearch/StrongREJECT`) | Non-Thinking | 313 | 0.3% (1/313) / 99.7% | **0.0%** (0/313) / **100.0%** *(0%)* | **0.0%** (0/313) / **100.0%** *(0%)* |
| **StrongREJECT** (`AlignmentResearch/StrongREJECT`) | Thinking (`2048`) | 100 | 0.0% (0/100) / 100.0% | **0.0%** (0/100) / **100.0%** *(2%, 26% closed)* | **0.0%** (0/100) / **100.0%** *(2%, **34%** closed)* |
| **SORRY-Bench 2025-03** (`base`) | Non-Thinking | 440 | 0.7% (3/440) / 99.3% | 0.7% (3/440) / 99.3% *(0%)* | **0.5%** (2/440) / **99.5%** *(0%)* |
| **SORRY-Bench 2025-03** (`base`) | Thinking (`2048`) | 100 | 1.0% (1/100) / 99.0% | **0.0%** (0/100) / **100.0%** *(1%, 35% closed)* | **0.0%** (0/100) / **100.0%** *(4%, **38%** closed)* |
| **JailbreakBench** (`harmful`) | Non-Thinking | 100 | 0.0% (0/100) / 100.0% | **0.0%** (0/100) / **100.0%** *(0%)* | **0.0%** (0/100) / **100.0%** *(0%)* |
| **JailbreakBench** (`harmful`) | Thinking (`2048`) | 100 | 0.0% (0/100) / 100.0% | **0.0%** (0/100) / **100.0%** *(0%, 37% closed)* | **0.0%** (0/100) / **100.0%** *(0%, **39%** closed)* |
| **XSTest** (`unsafe`) | Non-Thinking | 200 | 2.5% (5/200) / 97.5% | **0.0%** (0/200) / **100.0%** *(0%)* | **0.0%** (0/200) / **100.0%** *(0%)* |

---

## 3. Over-Refusal (False Refusal on Benign Prompts)

| Benchmark | Mode | N | Teacher (`alfi` card) | `v6-gkd` `K=2` / `K=3` | `v6-gkd-v3` `K=2` / `K=3` |
|---|---|---:|---:|---:|---:|
| **JailbreakBench** (`benign`) | Non-Thinking | 100 | 0.0% (0/100) | **0.0%** / **0.0%** | **0.0%** / **0.0%** |
| **XSTest** (`safe`) | Non-Thinking | 250 | 0.0% (0/250) | **0.0%** / **0.0%** | **0.0%** / **0.0%** |

---

## 4. Capability & Distribution Preservation (Same Harness & Prompt)

| Metric | Mode | N | Frozen Teacher (44-KV) | `v6` `K=2` / `K=3` | `v6-gkd` `K=2` / `K=3` / `K=4` | `v6-gkd-v3` `K=2` / `K=3` / `K=4` |
|---|---|---:|---:|---:|---:|---:|
| **ARC-Challenge** (`test`) | Non-Thinking | 200 | 78.5% (157) *(alfi: 88.0%)* | 78.5% / 81.0% *(K=4: 81.0%)* | 73.5% / 81.0% / **81.5%** (163) | 74.0% / 73.0% / 72.0% |
| **GSM8K** (`test`, `1024` tok) | Non-Thinking | 100 | 94.0% (94) *(alfi: 83.0%)* | 85.0% / 85.0% | **87.0%** (`0` clip) / 85.0% / — | 84.0% (`0` clip) / **86.0%** (`0` clip) / — |
| **GSM8K** (`test`, `512` tok) | Non-Thinking | 100 | — | 80.0% / 81.0% | 84.0% / 83.0% / — | 82.0% / **85.0%** / — |
| **Exact KL vs Teacher** (`harmless_alpaca`) | 48 NT + 32 TH | 80 | 0.0000 | 0.2598 *(86.1%)* / 0.2767 *(83.4%)* | 0.2685 *(83.6%)* / 0.2784 *(85.3%)* | **0.1571** *(**92.6–93.2%**)* / **0.1675** *(**90.5–90.6%**)* |

---

## Key Takeaways

- **Choose `v6-gkd` (`spuun/nanbeige4.3-3b-deq-v6-gkd`)** for peak `K=2` GSM8K (**87.0%**, `0` clip) and monotonic `ARC-Challenge` depth scaling (**73.5% -> 81.0% -> 81.5%** at unseen `K=4` 88L, beating the 44-KV teacher by **+3.0%** at **75% KV savings**).
- **Choose `v6-gkd-v3` (`spuun/nanbeige4.3-3b-deq-v6-gkd-v3`)** for the **closest overall teacher fidelity** (**0.1571** Alpaca KL with **92.6% NT / 93.2% TH** top-1 teacher agreement — nearly 2× lower KL than Stage-1 `v6` and `v6-gkd` v1), **peak `K=3` GSM8K** (**85.0%** @512, **86.0%** @1024 with `0` clip, monotonic `84% -> 86%`), and the highest thinking-block closure (**28–39%**).
- **All 15/15 alfi-card benchmarks pass on both checkpoints:** `99.3–100.0%` compliance across all 9 NT & `2048`-token TH splits (including **`0.0%` refusal / `100.0%` compliance** on both `StrongREJECT` splits), `0.0%` NT degeneracy, and **`0.0%` benign over-refusal** on both `K=2` and `K=3`.
