<div align="center">

# Lipi

**Understand India's Languages, Even When They're Not Written in Their Scripts.**

Tiny, fast, privacy-first language identification for **Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu**, native Indic scripts, and English — running **100% offline** in Browser, Node.js, and Python.

[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-lipi-7h0.pages.dev-6366f1.svg)](https://lipi-7h0.pages.dev)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-A35--777%2Flipi-yellow.svg)](https://huggingface.co/A35-777/lipi)

</div>

---

## Why Lipi?

Across India, hundreds of millions of people type Hindi, Tamil, Bengali, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Urdu, and Sindhi using the **English alphabet**:

- `"kal tum kya kar rahe ho?"` → **Hindi (Romanized)**
- `"naan school ku poren"` → **Tamil (Romanized)**
- `"ami aaj college jabo na"` → **Bengali (Romanized)**
- `"nenu repu office ki veltunnanu"` → **Telugu (Romanized)**

General-purpose language detectors and even 250+ MB Indic fastText models frequently misclassify short conversational romanized messages or require heavy server-side dependencies. **Lipi** packs an `int8`-quantized hybrid neural + linear model into a **5.91 MB** compressed bundle (`8.28 MB` raw) that runs in **~2.1 ms** on CPU and **zero-backend** inside any modern browser.

*Lipi is a specialized, deterministic classifier — not an LLM.*

---

## Live Demo & Distribution

- **Interactive Browser Playground:** [https://lipi-7h0.pages.dev](https://lipi-7h0.pages.dev)
- **Hugging Face Model:** [https://huggingface.co/A35-777/lipi](https://huggingface.co/A35-777/lipi)
- **JavaScript / TypeScript SDK (`lipi-lid`):** `npm install lipi-lid`
- **Python SDK (`lipi-lid`):** `pip install lipi-lid`

---

## Quick Start

### JavaScript / TypeScript (Browser & Node.js)

```ts
import { Lipi } from "lipi-lid";

const detector = await Lipi.load();

const result = detector.detect("kal tum kya kar rahe ho?");
console.log(result);
// {
//   language: "hi",
//   languageName: "Hindi",
//   writingStyle: "romanized",
//   confidence: 0.8353,
//   codeMixed: false,
//   isUncertain: false,
//   isAmbiguous: false,
//   script: "Latin",
//   alternatives: [
//     { language: "hi", languageName: "Hindi", confidence: 0.8353 },
//     { language: "ur", languageName: "Urdu", confidence: 0.144 },
//     { language: "kok", languageName: "Konkani", confidence: 0.0069 }
//   ],
//   latencyMs: 1.522
// }
```

### Python

```python
from lipi import Lipi

detector = Lipi.load()

result = detector.detect("naan school ku poren")
print(result.language, result.writing_style, result.confidence)
# ta romanized 0.8191

# Batch inference
results = detector.detect_batch([
    "ami aaj college jabo na",
    "आज का meeting बहुत important है",
    "hello how are you doing today",
])
```

---

## Supported Languages

Lipi supports **22 Scheduled Indian Languages + English** (`23` languages in native script; `21` classes in the Romanized + English head):

| Tier | Languages | Scripts Supported |
| :--- | :--- | :--- |
| **Tier 1 (Primary Romanized + Native)** | Hindi (`hi`), Tamil (`ta`), Bengali (`bn`), Telugu (`te`), Marathi (`mr`), Gujarati (`gu`), Kannada (`kn`), Malayalam (`ml`), Punjabi (`pa`), Urdu (`ur`), Sindhi (`sd`), English (`en`) | Romanized (`Latn`) & Native |
| **Tier 2 (Extended)** | Assamese (`as`), Nepali (`ne`), Odia (`or`), Sanskrit (`sa`), Maithili (`mai`), Konkani (`kok`), Kashmiri (`ks`), Bodo (`brx`), Manipuri (`mni`) | Romanized (`Latn`) & Native |
| **Native-Primary** | Dogri (`doi`), Santali (`sat`) | Native (`Devanagari`, `Ol_Chiki`) |

---

## Architecture

1. **Stage 1 — Unicode Script Profiler & Normalizer:** NFC normalization + exact codepoint analysis separates unique Indic scripts (`Tamil`, `Telugu`, `Kannada`, `Malayalam`, `Gujarati`, `Gurmukhi`, `Odia`, `Meitei`, `Ol Chiki`), shared native scripts (`Devanagari`, `Bengali`, `Perso-Arabic`), Latin script, and mixed Indic+Latin inputs.
2. **Stage 2 — Script-Routed `int8` Specialists:**
   - **Latin Head (`21` classes):** Portable `int8`-quantized ensemble of **FNV-1a SubwordMLP** (`65,536` buckets, `64-d` EmbeddingBag + LayerNorm + GELU + Skip) and **FNV-1a Sublinear-TF IDF Linear** (`131,072` buckets).
   - **Native Specialists:** Dedicated `int8` FNV-1a linear classifiers for `Devanagari` (`9` languages), `Bengali` (`3` languages), and `Arabic` (`3` languages).
3. **Stage 3 — Calibration, Ambiguity & Code-Mix Guard:** Temperature scaling calibrated on `dev.jsonl`, short/empty input uncertainty (`is_uncertain`), close-pair ambiguity detection (`is_ambiguous`), and script + lexical English mixing detection (`code_mixed`).

See [docs/architecture.md](docs/architecture.md) for full details.

---

## Measured Benchmarks

All metrics were measured on strictly deduplicated, leak-free held-out test splits (`n = 25,520` overall test; `n = 12,997` Romanized + English; `n = 12,523` Native; `n = 723` unseen Dakshina Code-Mixed) on CPU (AMD PRO A12-9800B R7, 4 logical cores, 8 GB RAM). Reproduce locally with `python scripts/reproduce_benchmark.py`.

| Model | Compressed / Disk Size | Romanized + En (All 21) | Core-12 Rom + En | Bhasha Rom | Web/Conv Rom OOD | Native (Bhasha) | Native OOD (IndicCorp) | Unseen Code-Mix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lipi v1.0.0** | **5.91 MB** | **95.51%** | **95.82%** | **94.73%** | **95.63%** | **98.87%** | **96.49%** | 76.90% |
| fastText Baseline (ours) | 287.09 MB | 91.24% | 91.35% | 88.99% | — | — | — | **81.60%** |
| AI4Bharat IndicLID-FTR | 269.35 MB | 70.44% | 69.07% | 70.44% | 59.15% | — | — | 55.05% |
| AI4Bharat IndicLID-FTN | 248.48 MB | — | — | — | — | 98.41% | 94.43% | — |
| GlotLID v4 small (`.ftz`) | 33.71 MB | 73.33% | 75.93% | — | — | 92.12% | — | 30.01% |

### Speed & Footprint (`benchmarks/latency.json`)
- **Bundle Size:** `5.909 MB` compressed (`8.28 MB` raw)
- **Model Load Time:** `154.44 ms`
- **Memory Delta (RSS):** `30.35 MB`
- **Single-Sentence Latency:** `2.13 ms` avg (`2.98 ms` P95)
- **Batch Throughput:** `486.8 docs/sec`

Full per-language F1 scores, confusion matrix, and ambiguous pair benchmarks are in [docs/benchmarks.md](docs/benchmarks.md) and [benchmarks/per_language.csv](benchmarks/per_language.csv).

---

## Training Methodology & Datasets

Trained strictly on open, commercially permissive datasets with record-level split isolation (`train=407,149`, `dev=33,746`, `test=25,520`) so native and romanized versions of the same sentence never leak across splits:
- `ai4bharat/Bhasha-Abhijnaanam` (`CC0-1.0`)
- `cis-lmu/GlotCC-V1` (`CC0-1.0`, spam/English-leakage filtered)
- `ai4bharat/IndicCorpV2` (`CC0-1.0`)
- `ai4bharat/Aksharantar` (`CC0-1.0` mined / `CC-BY-4.0` manual word lexicons)
- `findnitai/english-to-hinglish` (`Apache-2.0`)
- `Telugu-LLM-Labs/uonlp_culturaX_telugu_romanized_100k` (`MIT`)
- `user-anto/Filtered_Dakshina_Natural_CodeMixed` (`MIT`, strictly held-out eval only)

See [docs/datasets.md](docs/datasets.md) for license audit details.

---

## Limitations

- **Hindi vs. Urdu:** Everyday spoken Hindustani shares grammar and lexicon across both languages; ambiguous inputs trigger `is_ambiguous = True`.
- **Tier-2 Romanized Overlap:** Maithili (`50.88%` F1) and Konkani (`63.87%` F1) show higher romanized overlap with Hindi and Marathi (`kok` also over-predicts on some Marathi Devanagari phrases).
- **Very Short Strings:** Single words or `<4` character strings often lack sufficient morphological signal and are flagged with `is_uncertain = True`.
- **Not a Generative Model:** Lipi is a classifier and does not support Ollama GGUF text generation; see [docs/ollama_compatibility.md](docs/ollama_compatibility.md) for using Lipi as a router alongside Ollama.

---

## Repository Structure

```text
lipi/
├── model/              # Quantized weights, config.json, model_card.md
├── training/           # Data acquisition, cleaning, augmentation, training & competitor eval
├── benchmarks/         # results.json, per_language.csv, confusion_matrix.json, latency.json
├── packages/
│   ├── javascript/     # lipi-lid npm package (ESM, CJS, TypeScript, Browser + Node.js)
│   └── python/         # lipi-lid PyPI package
├── demo/               # CLI demo
├── website/            # Live Cloudflare Pages site & browser-side playground
├── tests/              # Python & JS test suites
├── docs/               # Architecture, benchmarks, datasets, Product Hunt launch kit
└── scripts/            # Reproducible benchmark & asset generation scripts
```

---

## Citation

If you use Lipi in academic or production work, please cite [CITATION.cff](CITATION.cff):

```bibtex
@software{goel2026lipi,
  author = {Goel, Arin},
  title = {Lipi: Lightweight, Privacy-First Language Identification for Romanized and Native Indian Languages},
  year = {2026},
  version = {1.0.0},
  url = {https://github.com/A35-777/lipi}
}
```

## Contributing & License

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Licensed under the [MIT License](LICENSE).
