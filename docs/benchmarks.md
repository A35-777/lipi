# Lipi Benchmark Methodology & Results

All benchmarks below were evaluated on strictly held-out, deduplicated test splits (`data/processed/test.jsonl`, `data/processed/test_ood_native.jsonl`, and `data/processed/test_codemix.jsonl`) using identical input strings across every model.

## Reproducibility

To reproduce all Lipi metrics, per-language CSVs, confusion matrices, and latency measurements in one command:

```bash
python scripts/reproduce_benchmark.py
```

To also reproduce the external fastText / IndicLID / GlotLID baseline measurements (requires `fasttext` in Python 3.12):

```bash
python training/eval_competitors.py
python scripts/reproduce_benchmark.py
```

Generated artifacts:
- [results.json](file:///D:/lipi/benchmarks/results.json)
- [per_language.csv](file:///D:/lipi/benchmarks/per_language.csv)
- [confusion_matrix.json](file:///D:/lipi/benchmarks/confusion_matrix.json)
- [latency.json](file:///D:/lipi/benchmarks/latency.json)

## Competitor Comparison (Identical Test Sets)

*Note: All numbers below are independently measured on the same test splits (`n = 12,997` Romanized+English, `n = 8,295` Bhasha Romanized, `n = 3,204` Web/Conversational Romanized OOD, `n = 12,523` Native Bhasha, `n = 8,797` IndicCorpV2 OOD Native, `n = 723` Unseen Dakshina Code-Mixed). Hardware: AMD PRO A12-9800B R7 (4 logical cores, 8 GB RAM, CPU-only).*

| Model | Size (MB) | Romanized + En (All 21) | Core-12 Rom + En | Bhasha Rom | Web/Conv Rom OOD | Native (Bhasha) | Native OOD (IndicCorp) | Code-Mix (Dakshina) | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lipi v1.0.0** | **5.91 (gz)** | **95.51%** | **95.82%** | **94.73%** | **95.63%** | **98.87%** | **96.49%** | 76.90% | 1.82–2.13 ms |
| fastText Baseline (ours, 21-class) | 287.09 | 91.24% | 91.35% | 88.99% | — | — | — | **81.60%** | 0.15 ms |
| AI4Bharat IndicLID-FTR (Romanized) | 269.35 | 70.44% | 69.07% | 70.44% | 59.15% | — | — | 55.05% | 0.07 ms |
| AI4Bharat IndicLID-FTN (Native) | 248.48 | — | — | — | — | 98.41% | 94.43% | — | 0.07 ms |
| GlotLID v4 small (`.ftz`) | 33.71 | 73.33% | 75.93% | — | — | 92.12% | — | 30.01% | 0.11–0.13 ms |

## Short Messages, Long Messages & Difficult Pairs

| Evaluation Slice | Count | Lipi Accuracy | Lipi Macro-F1 |
| :--- | :---: | :---: | :---: |
| Overall Test (`Native + Romanized + En`) | 25,520 | **97.16%** | **96.77%** |
| Short Messages (<= 5 words, Romanized+En) | 1,745 | **82.81%** | — |
| Long Messages (>= 12 words, Romanized+En) | 7,141 | **98.04%** | — |
| English (`IndicCorpV2`) | 1,498 | **99.53%** | **99.77%** |
| Hindi vs. Urdu (`hi_vs_ur`, Romanized) | 2,428 | **94.48%** | **96.01%** |
| Hindi vs. Marathi (`hi_vs_mr`, Romanized) | 2,198 | **93.27%** | **95.67%** |
| Punjabi vs. Sindhi (`pa_vs_sd`, Romanized) | 1,595 | **95.80%** | **97.46%** |
| Bengali vs. Assamese (`bn_vs_as`, Romanized) | 1,235 | **96.84%** | **97.60%** |
| Tamil vs. Malayalam (`ta_vs_ml`, Romanized) | 1,929 | **96.84%** | **98.13%** |

## Latency & Memory Footprint (`benchmarks/latency.json`)

- **Compressed bundle (`lipi-v1.bin.gz`):** `5.909 MB` (`8.28 MB` raw binary)
- **Model load time:** `154.44 ms`
- **Process RSS delta:** `30.35 MB`
- **Single-sentence CPU latency:** `2.13 ms` average (`2.17 ms` P50, `2.98 ms` P95)
- **Batch throughput (256 docs):** `525.84 ms` (`486.8 docs/sec`)
