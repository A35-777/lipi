# Lipi Next (`v2.0.0`)

**Understand Every Way India Writes.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/release-v2.0.0-indigo.svg)](https://github.com/A35-777/lipi/releases/tag/v2.0.0)
[![PyPI](https://img.shields.io/badge/PyPI-lipi--lid%20v2.0.0-3775A9.svg)](https://pypi.org/project/lipi-lid/)
[![npm](https://img.shields.io/badge/npm-lipi--lid%20v2.0.0-CB3837.svg)](https://www.npmjs.com/package/lipi-lid)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-A35--777%2FLipi__AI-FFD21E.svg)](https://huggingface.co/A35-777/Lipi_AI)
[![Website](https://img.shields.io/badge/Live%20Demo-lipi--7h0.pages.dev-0f766e.svg)](https://lipi-7h0.pages.dev/)

**Lipi** is a tiny, privacy-first, CPU-only language identification and word-span code-mixing model built specifically for India's real-world multilingual writing — Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu, Romi Konkani, Maithili, native Indic scripts, and English.

> **Important:** Lipi is a specialized **language identification and code-mixing span classification model** (`9.55 MiB` / `10.01 MB` compressed, `14.05 MiB` / `14.73 MB` raw binary), **not** an LLM. It runs 100% offline in Python (`NumPy` only) and JavaScript/TypeScript (zero dependencies in Browser & Node.js) with ~`2.77 ms` average CPU latency.

---

## Live Playground & Links

- **Live Browser Demo (runs 100% client-side):** https://lipi-7h0.pages.dev/
- **GitHub Repository (`v2.0.0` Release):** https://github.com/A35-777/lipi/releases/tag/v2.0.0
- **PyPI (`lipi-lid==2.0.0`):** https://pypi.org/project/lipi-lid/
- **npm (`lipi-lid@2.0.0`):** https://www.npmjs.com/package/lipi-lid
- **Hugging Face Model (`A35-777/Lipi_AI`):** https://huggingface.co/A35-777/Lipi_AI
- **Model Weights & Model Card:** [model/next/model_card.md](model/next/model_card.md) (legacy `v1.0.0` archived under [model/v1.0.0/](model/v1.0.0/))
- **Benchmarks & Comparisons:** [docs/benchmarks.md](docs/benchmarks.md) · [benchmarks/next/](benchmarks/next/) · [benchmarks/comparisons/](benchmarks/comparisons/)
- **Architecture & Datasets:** [docs/architecture.md](docs/architecture.md) · [docs/datasets.md](docs/datasets.md)
- **Migration Guide (`v1.0.0` -> `v2.0.0`):** [docs/migration.md](docs/migration.md)

---

## Why Lipi Next (`v2.0.0`)

Most global LID tools (`fastText`, `GlotLID`) collapse when Indian languages are typed in Latin letters (`Hinglish`, `Tanglish`, `Banglish`) or switch mid-sentence between English and Indic words (`"yaar that meeting was so boring"`).

Lipi Next upgrades `v1.0.0` across four real-world failure modes:
1. **Strict Zero-Exposure External OOD (`+16.38 pp`):** Lifts accuracy across 9 completely unseen Romanized & English OOD corpora (`n = 3,981`) from **`73.05%` -> `89.43%`** (`+35.47 pp` over `IndicLID-FTR` and `+59.51 pp` over `GlotLID-v4-small`).
2. **Code-Mixed Sentences & Word Spans (`+18.53 pp` sentence / `+38.04 pp` span F1):** Adds a `111.5 KiB` contextual word/span tagger powering `detect_detailed()` / `detectDetailed()` (`96.50%` Macro Span-F1 on `CodeMixBench`), while raising unseen Dakshina code-mixed sentence accuracy from **`76.90%` -> `95.44%`**.
3. **Konkani (`kok`) & Maithili (`mai`) Data Repairs (`+20.5 pp` / `+20.0 pp`):** Identified and removed upstream Marathi contamination (`19.3%` Marathi markers) in `IndicCorpV2` `gom.txt` and pure-English misannotations (`24.9%`) in `Bhasha-Abhijnaanam` Maithili, replacing them with clean MIT/Apache-2.0 datasets.
4. **Dual-Bag Word + Boundary Subword MLP & 262k Wide Linear:** Decouples whole-word/bigram lexical identity from boundary character `2..5`-grams, raising Cleaned Bhasha Romanized + English accuracy to **`96.29%`** and Native script accuracy to **`99.31%`**.

---

## Measured Benchmarks (Lipi v1.0.0 vs. Lipi Next v2.0.0 vs. Baselines)

Measured honestly on CPU (`AMD PRO A12-9800B R7`, 4 cores, 8 GB RAM). Full tables and reproduction scripts are in [docs/benchmarks.md](docs/benchmarks.md) and [`scripts/reproduce_benchmark_next.py`](scripts/reproduce_benchmark_next.py).

### 1. Lipi v1.0.0 vs. Lipi Next v2.0.0

| Benchmark Suite | Samples | Lipi v1.0.0 (`5.91 MiB`) | **Lipi Next v2.0.0 (`9.55 MiB`)** | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Strict Zero-Exposure External OOD** (9 unseen datasets) | 3,981 | 73.05% | **89.43%** | **+16.38 pp** |
| **Code-Mixed Sentences** (Unseen Dakshina) | 723 | 76.90% | **95.44%** | **+18.53 pp** |
| **Code-Mixed Word/Span Macro-F1** (`CodeMixBench`) | 11,790 toks | 58.47% | **96.50%** | **+38.04 pp** |
| **Dedicated Short Messages (`<= 4` words, Rom+En)** | 1,952 | 72.18% | **77.36%** (`85.13%` selective) | **+5.18 pp** |
| **Romanized Konkani (`kok`) F1** | — | 63.87% | **84.35%** | **+20.48 pp** |
| **Romanized Maithili (`mai`) F1** | — | 50.88% | **70.89%** | **+20.01 pp** |
| **Cleaned Bhasha Romanized + En** | 12,974 | 95.68% | **96.29%** | **+0.61 pp** |
| **Original Overall Test** (`test.jsonl`) | 25,520 | 97.16% | **97.68%** | **+0.52 pp** |
| **Native Scripts** (`Bhasha Test`) | 12,523 | 98.87% | **99.31%** | **+0.44 pp** |
| **Native Strict OOD** (`kok` + `mai`) | 1,700 | 99.76% | **99.94%** | **+0.18 pp** |
| **Avg CPU Inference Latency** | 1,000 | 2.13 ms | **2.77 ms** (`396.7 docs/s`) | +0.64 ms |

### 2. Strict OOD & Code-Mix Competitor Comparison

| Model | Compressed Size | Strict OOD Rom+En (n=3,981) | Short Rom+En <=4w (n=1,952) | Dakshina Code-Mix (n=723) | Native Bhasha (n=12,523) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Lipi Next (v2.0.0)** | **9.55 MiB** (`10.01 MB`) | **89.43%** | **77.36%** | **95.44%** | **99.31%** |
| Lipi v1.0.0 | 5.91 MiB (`6.20 MB`) | 73.05% | 72.18% | 76.90% | 98.87% |
| Custom fastText Baseline | 287.09 MB | 62.30% | 63.12% | 81.60% | 98.60% |
| `IndicLID-FTR` / `FTN` | 269.35 MB / 292.18 MB | 53.96% | 39.91% | 55.05% | 96.46% |
| `GlotLID-v4-small` | 33.71 MB | 29.92% | 42.21% | 30.01% | 97.64% |

---

## Quick Start

### Python SDK (`lipi-lid`)

```bash
pip install lipi-lid
```

```python
from lipi import Lipi

detector = Lipi.load()

# Standard sentence prediction (backward-compatible with v1.0.0)
res = detector.detect("kal school mein bahut maza aaya")
print(res.language, res.writing_style, res.confidence)
# -> hi Romanized 0.996

# Detailed code-mixing & word-span prediction (new in v2.0.0)
cm = detector.detect_detailed("yaar that meeting was so boring")
print(cm.language, cm.code_mixed, cm.languages_detected)
# -> hi True ['hi', 'en']
print([(s.text, s.language) for s in cm.segments])
# -> [('yaar', 'hi'), ('that meeting was so boring', 'en')]
```

### JavaScript / TypeScript SDK (`lipi-lid`)

```bash
npm install lipi-lid
```

```ts
import { Lipi } from "lipi-lid";

const detector = await Lipi.load(); // Browser: Lipi.load({ modelPath: "/weights/lipi-next-v2.bin.gz" })

const res = detector.detect("naan school ku poren");
console.log(res.language, res.writingStyle, res.confidence);
// -> "ta" "Romanized" 0.980

const cm = detector.detectDetailed("yaar that meeting was so boring");
console.log(cm.codeMixed, cm.languagesDetected, cm.segments.map((s) => [s.text, s.language]));
// -> true ["hi", "en"] [["yaar", "hi"], ["that meeting was so boring", "en"]]
```

---

## Supported Languages (22 Scheduled Indian Languages + English)

| Group | Languages & ISO 639 Codes |
| :--- | :--- |
| **Romanized + Native Scripts (20 Indic + En)** | Hindi (`hi`), Tamil (`ta`), Bengali (`bn`), Telugu (`te`), Marathi (`mr`), Gujarati (`gu`), Kannada (`kn`), Malayalam (`ml`), Punjabi (`pa`), Urdu (`ur`), Sindhi (`sd`), Assamese (`as`), Nepali (`ne`), Odia (`or`), Sanskrit (`sa`), Maithili (`mai`), Konkani (`kok`), Kashmiri (`ks`), Bodo (`brx`), Manipuri (`mni`), English (`en`) |
| **Native-Primary Scripts (`doi`, `sat`)** | Dogri (`doi`, Devanagari), Santali (`sat`, Ol Chiki) |

---

## Honest Limitations

- **Short Messages (`<= 4` words):** `77.36%` accuracy on unconstrained 1–4 word Romanized snippets (`85.13%` selective accuracy when `!uncertain`). Short ambiguous tokens like `"na"`, `"seri"`, or `"in"` legitimately overlap across multiple languages.
- **Romanized Maithili (`mai`) & Nepali (`ne`) OOD:** Improved sharply in `v2.0.0` (`mai` Bhasha F1 `50.88%` -> `70.89%`; `ne` Strict OOD F1 `78.30%`), though overlapping Devanagari vocabulary written in informal Latin remains challenging.
- **Native IndicCorpV2 Konkani (`gom.txt`) Audit:** When evaluated against unfiltered `IndicCorpV2/gom.txt`, accuracy is `18.50%` because `323 / 400` rows in that upstream corpus are actually Marathi (`19.3%` Marathi markers vs `2.6%` Konkani). On verified clean Konkani (`Bhasha Test` + `konkani-bench`), Lipi Next achieves `98.83%` F1 and `100.0%` respectively.
- **Span Attribute Granularity:** The contextual word-span tagger classifies tokens as Indic vs. English and attributes Indic runs to the dominant matrix Indic language; simultaneous two-Indic-language mixing within pure Latin script is not split word-by-word across Indic pairs.

## Repository Structure

```
lipi/
├── model/
│   ├── next/          # Lipi Next v2.0.0 weights (lipi-next-v2.bin.gz), config, metadata, model card
│   └── v1.0.0/        # Immutable archived Lipi v1.0.0 weights, config, model card
├── benchmarks/
│   ├── next/          # Unmodified Next benchmark reports (JSON + CSV)
│   ├── comparisons/   # v1 vs Next + external baseline comparisons & PNG charts
│   └── v1.0.0/        # Immutable archived v1.0.0 benchmark reports
├── packages/
│   ├── python/        # lipi-lid v2.0.0 Python package (NumPy-only, tests, pyproject.toml)
│   └── javascript/    # lipi-lid v2.0.0 JS/TS package (ESM + CJS + d.ts, zero deps)
├── training/          # Audits, dataset acquisition, zero-leakage splits, experiments, training & eval
├── demo/              # CLI demo & Gradio Hugging Face Space app
├── website/           # Cloudflare Pages live browser inference site (https://lipi-7h0.pages.dev)
└── docs/              # Architecture, datasets, benchmarks, migration guide & launch assets
```

## License

MIT — [LICENSE](LICENSE)
