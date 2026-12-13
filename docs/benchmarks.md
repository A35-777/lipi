# Lipi Benchmark Methodology & Comparison (`v1.0.0` vs `Lipi Next v2.0.0`)

> **Attribution & Verification Status:** All metrics below are **author-reported** evaluations run by the repository author (`A35-777`) on identical inputs across competing models (`Lipi Next v2.0.0`, `Lipi v1.0.0`, `IndicLID-FTR`, `IndicLID-FTN`, `GlotLID-v4-small`, and a reproduced `287.09 MiB` `fastText` supervised baseline) on CPU (`AMD PRO A12-9800B R7`, 4 cores, 8 GB RAM). No independent third-party audit has been conducted yet.

All evaluations follow strict zero-leakage split isolation (`leak_report == 0` verified across all train/test pairs in `data/next/next_split_stats.json`).

## Reproducibility

Raw datasets and generated splits under `data/` are excluded from git (`.gitignore`) due to corpus size. To reproduce the full benchmark suite from a fresh clone:

```bash
# 1. Install SDK + evaluation dependencies (in a virtual environment)
pip install -e ./packages/python
pip install numpy scikit-learn psutil huggingface_hub httpx pyarrow matplotlib

# 2. Acquire permissive datasets & build leak-free v1 + Next splits
python training/datasets/acquire_data.py
python training/preprocessing/clean_and_split.py
python training/data_pipeline/acquire_next.py
python training/data_pipeline/build_next_splits.py

# 3. Reproduce all Lipi Next v2.0.0 + v1.0.0 benchmarks, span evaluations & comparison tables
python scripts/reproduce_benchmark_next.py

# 4. Optional: re-run fastText / IndicLID / GlotLID competitor evaluations (Python 3.12 + fasttext)
python training/evaluation/eval_competitors_next.py
```

Historical immutable `v1.0.0` baselines are preserved in `benchmarks/v1.0.0/`. New benchmarks are in `benchmarks/next/` and `benchmarks/comparisons/`. See [`docs/datasets.md`](datasets.md) for dataset licenses and provenance audits, and [`README.md#honest-limitations`](../README.md#honest-limitations) for known edge cases.

---

## Four Separated Benchmark Categories

### 1. Original Benchmark + Cleaned Bhasha Diagnostic

| Model | Compressed / Disk Size | Original Overall (`25,520`) | Original Rom+En (`12,997`) | Cleaned Bhasha Rom+En (`12,974`) | Native Bhasha (`12,523`) | Native IndicCorp OOD (`8,797`*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lipi Next v2.0.0** | **9.55 MiB** (`10.01 MB`) | **97.68%** | **96.11%** | **96.29%** (`93.77%` F1) | **99.31%** | 94.68% (*98.58% excl. `gom.txt`) |
| **Lipi v1.0.0** | **5.91 MiB** (`6.20 MB`) | 97.16% | 95.51% | 95.68% (`92.76%` F1) | 98.87% | **96.49%** |
| fastText Baseline | 287.09 MiB | — | 91.24% | 91.40% (`85.91%` F1) | — | — |
| IndicLID-FTR / FTN | 269.35 / 248.48 MiB | — | 70.44% | 70.56% (`60.96%` F1) | 98.41% | 94.43% |
| GlotLID v4 small | 33.71 MiB | — | 73.33% | 73.46% (`65.20%` F1) | 92.12% | — |

*\*Note on IndicCorpV2 OOD (`8,797`): As audited in `docs/datasets.md`, `IndicCorpV2` `gom.txt` (`kok`) has ~80% Marathi contamination; Lipi Next identifies 323/400 of those rows as Marathi (`mr`), whereas non-Konkani accuracy across the remaining 21 languages (`n=8,397`) is **98.58%** (`Core-12: 99.82%`).*

---

### 2. Strict Zero-Exposure External OOD Benchmark (`0%` in Training)

Evaluated across **9 external unseen Romanized + English datasets** (`n = 3,981`: `bn`, `en`, `hi`, `kok`, `mr`, `ne`, `ta`, `te`, `ur`) and **2 external Native OOD corpora** (`n = 1,700`: `konkani-bench` MIT + `Maithili_Sentiment_8K` Apache-2.0):

| Model | Size (MiB) | Strict OOD Rom+En Acc | Strict OOD Macro-F1 | Strict OOD Indic-Only (`3,531`) | Strict OOD Native (`1,700`) | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lipi Next v2.0.0** | **9.55 MiB** | **89.43%** | **89.19%** | **88.19%** | **99.94%** | `2.59 ms` |
| Lipi v1.0.0 | 5.91 MiB | 73.05% | 72.53% | 69.78% | 99.76% | `1.64 ms` |
| fastText Baseline | 287.09 MiB | 62.30% | 56.50% | 58.11% | — | `0.10 ms` |
| IndicLID-FTR / FTN | 269.35 / 248.48 MiB | 53.96% | 57.94% | 50.16% | 99.88% | `0.05 ms` |
| GlotLID v4 small | 33.71 MiB | 29.92% | 28.16% | 21.24% | 84.71% | `0.07 ms` |

---

### 3. Dedicated Short Conversational Messages (`<= 4` words, `n = 1,952` Rom+En)

| Model | Short Rom+En Acc | Selective Acc (`!is_uncertain`) | Abstention Rate | ECE |
| :--- | :---: | :---: | :---: | :---: |
| **Lipi Next v2.0.0** | **77.36%** | **85.13%** | `13.88%` | `0.0327` |
| Lipi v1.0.0 | 72.18% | 81.47% | `18.44%` | `0.0343` |
| fastText Baseline | 63.12% | — | — | — |
| GlotLID v4 small | 42.21% | — | — | — |
| IndicLID-FTR | 39.91% | — | — | — |

*(Across all 21 languages including native scripts `n = 2,786`, Lipi Next achieves **82.92%** accuracy and **89.17%** selective accuracy.)*

---

### 4. Code-Mixed Sentence & Word-Level Span Benchmark

#### Sentence-Level (`test_codemix.jsonl`, unseen Dakshina `n = 723` across `bn, hi, kn, mr, ta, te`)

| Model | Accuracy | Macro-F1 |
| :--- | :---: | :---: |
| **Lipi Next v2.0.0** | **95.44%** | **96.87%** |
| fastText Baseline (`287.09 MiB`) | 81.60% | — |
| Lipi v1.0.0 (`5.91 MiB`) | 76.90% | 85.17% |
| AI4Bharat IndicLID-FTR (`269.35 MiB`) | 55.05% | — |
| GlotLID v4 small (`33.71 MiB`) | 30.01% | — |

#### Word / Span-Level (`cm_span_test.jsonl`, unseen `CodeMixBench` `n = 1,022` tweets, `11,790` gold tokens)

| Span System | Token Accuracy | Span Precision (Macro) | Span Recall (Macro) | Span F1 (Macro) | English F1 | Indic F1 | Code-Mix Tweet F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lipi Next Contextual Span Tagger** | **96.61%** | **96.62%** | **96.39%** | **96.50%** | **95.90%** | **97.11%** | **93.22%** |
| Lipi v1.0.0 Heuristic Set | 68.16% | 81.89% | 61.83% | 58.47% | 38.40% | 78.53% | 43.96% |

---

## Weak-Language & Difficult Pair Progress (`v1.0.0` → `Lipi Next v2.0.0`)

- **Romanized Konkani (`kok`):** `63.87%` → **`84.35%` F1** (**+20.48 pp**); Native Konkani: `88.42%` → **`98.83%` F1**; Strict OOD Goan Konkani: **`87.37%` F1**.
- **Romanized Maithili (`mai`):** `50.88%` → **`70.89%` F1** (**+20.01 pp**); Native Maithili OOD: **`99.9%+`**.
- **Romanized Marathi (`mr`):** `92.08%` → **`95.01%` F1** (**+2.94 pp**); Native Marathi: `95.15%` → **`98.29%` F1**.
- **Ambiguous Pairs (Clean Bhasha Rom+En):** `hi_vs_ur` `95.02%` (`96.28%` F1), `hi_vs_mr` `95.22%` (`97.20%` F1), `mr_vs_kok` `93.77%` (`93.87%` F1), `pa_vs_sd` `95.55%` (`97.27%` F1), `bn_vs_as` `97.73%` (`97.65%` F1), `ta_vs_ml` `97.10%` (`98.11%` F1).

![Lipi v1.0.0 vs Lipi Next Benchmark Comparison](../benchmarks/comparisons/v1_vs_next_comparison.png)
![Strict Zero-Exposure External OOD Comparison](../benchmarks/comparisons/accuracy_vs_size.png)
