# Lipi Next (`v2.0.0`)

**Understand Every Way India Writes — offline, in milliseconds.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/release-v2.0.1-indigo.svg)](https://github.com/A35-777/lipi/releases/tag/v2.0.1)
[![PyPI](https://img.shields.io/badge/PyPI-lipi--lid%20v2.0.1-3775A9.svg)](https://pypi.org/project/lipi-lid/)
[![npm](https://img.shields.io/badge/npm-lipi--lid%20v2.0.1-CB3837.svg)](https://www.npmjs.com/package/lipi-lid)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-A35--777%2FLipi__AI-FFD21E.svg)](https://huggingface.co/A35-777/Lipi_AI)
[![Website](https://img.shields.io/badge/Live%20Demo-lipi--7h0.pages.dev-0f766e.svg)](https://lipi-7h0.pages.dev/)

**Lipi** is a `9.55 MiB` (`10.01 MB`) offline **language identification and word-span code-mixing library** for **22 Scheduled Indian Languages + English**. It detects native Indic scripts, informal Romanized text (Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu, Romi Konkani, Maithili), and English/Indic code-switched sentences in ~`2.77 ms` on CPU—with **NumPy-only Python** and **zero-dependency Browser/Node.js TypeScript** SDKs.

> **Scope Note:** Lipi is a specialized **non-generative classifier** (not an LLM). Use it to route multilingual chat/LLM prompts, tag code-mixed spans, or filter datasets locally without cloud APIs or heavy transformer runtimes.

---

## Try It in 10 Seconds

- **Live Browser Playground (runs 100% locally in your browser):** https://lipi-7h0.pages.dev/
- **Python (`pip install lipi-lid`):**
  ```python
  from lipi import Lipi

  detector = Lipi.load()  # Loads bundled 9.55 MiB Lipi Next v2.0.0 weights
  res = detector.detect("kal school mein bahut maza aaya")
  print(res.language, res.writing_style, res.confidence)
  # -> hi romanized 0.9999

  cm = detector.detect_detailed("yaar that meeting was so boring")
  print(cm.language, cm.is_code_mixed, cm.languages_detected)
  # -> hi True ['hi', 'en']
  print([(s.text, s.language) for s in cm.segments])
  # -> [('yaar', 'hi'), ('that meeting was so boring', 'en')]
  ```
- **CLI (`pip install lipi-lid` or from source `python -m lipi`):**
  ```bash
  lipi "naan school ku poren"
  lipi --detailed "yaar that meeting was so boring"
  ```
- **JavaScript / TypeScript (`npm install lipi-lid`):**
  ```ts
  import { Lipi } from "lipi-lid";

  const detector = await Lipi.load(); // Browser: Lipi.load({ modelPath: "/weights/lipi-next-v2.bin.gz" })
  const res = detector.detect("naan school ku poren");
  console.log(res.language, res.writingStyle, res.confidence);
  // -> "ta" "romanized" 0.980

  const cm = detector.detectDetailed("yaar that meeting was so boring");
  console.log(cm.isCodeMixed, cm.languagesDetected, cm.segments.map((s) => [s.text, s.language]));
  // -> true ["hi", "en"] [["yaar", "hi"], ["that meeting was so boring", "en"]]
  ```

---

## When to Use Lipi (and When Not To)

| Use Lipi when you need... | Consider another tool if you need... |
| :--- | :--- |
| Fast offline classification of Romanized Indian text (`Hinglish`, `Tanglish`, `Banglish`, etc.) & native Indic scripts | Global 200+ non-Indian language coverage (`GlotLID` / `fastText lid.176`) |
| Word-level Indic vs. English span segmentation (`detect_detailed()` / `detectDetailed()`) | Simultaneous word-by-word split between two Romanized Indic languages in one sentence |
| Client-side browser inference or lightweight CPU pre-routing before calling an LLM (see [Ollama guide](docs/ollama_compatibility.md)) | Generative translation, transliteration, or open-ended QA |
| Calibrated uncertainty (`is_uncertain`) & close-pair ambiguity flags (`is_ambiguous`) | Zero-context disambiguation of single 1–3 letter ambiguous words (e.g. `"na"`, `"seri"`, `"in"`) |

---

## Runnable Examples & API Overview

Runnable scripts are in [`examples/`](examples/):

- [`examples/python_codemix_spans.py`](examples/python_codemix_spans.py) — Sentence & word-span segmentation (`detect_detailed()`) across Romanized and mixed-script inputs.
- [`examples/python_routing_and_batch.py`](examples/python_routing_and_batch.py) — Chatbot/LLM router handling `is_uncertain`, `is_ambiguous`, `alternatives`, and `detect_batch()`.
- [`examples/node_esm_and_batch.mjs`](examples/node_esm_and_batch.mjs) — Node.js ESM single, detailed, and batch detection.
- [`examples/browser_minimal.html`](examples/browser_minimal.html) — Minimal client-side browser page loading `lipi-next-v2.bin.gz`.
- [`demo/cli_demo.py`](demo/cli_demo.py) & [`demo/hf_space/app.py`](demo/hf_space/app.py) — Quick CLI smoke script and Gradio app.

### Return Schema Summary

- **`detect(text, top_k=3)`** returns `DetectionResult` with `language` (`"hi"`, `"en"`, `"unknown"`, ...), `language_name`, `writing_style` (`"romanized"`, `"native"`, `"mixed"`, `"english"`, `"unknown"`), `confidence`, `code_mixed` (`codeMixed` in JS), `is_uncertain` (`isUncertain`), `is_ambiguous` (`isAmbiguous`), `script`, `alternatives`, and `latency_ms` (`latencyMs`).
- **`detect_detailed(text, top_k=3)` / `detectDetailed(text, topK=3)`** adds `primary_language` (`primaryLanguage`), `is_code_mixed` (`isCodeMixed`), `languages_detected` (`languagesDetected`), and `segments` (`LanguageSegment[]` with `.text`, `.language`, `.writing_style`/`.writingStyle`, `.confidence`, `.is_uncertain`/`.isUncertain`).
- See [packages/python/README.md](packages/python/README.md) and [packages/javascript/README.md](packages/javascript/README.md) for CommonJS, Browser, and error-handling details.

---

## Why Lipi Next (`v2.0.0`)

Most global LID tools (`fastText`, `GlotLID`) struggle when Indian languages are written in Latin letters (`Hinglish`, `Tanglish`, `Banglish`) or switch mid-sentence between English and Indic words (`"yaar that meeting was so boring"`).

Lipi Next upgrades `v1.0.0` across four real-world failure modes:
1. **Strict Zero-Exposure External OOD (`+16.38 pp`):** Lifts accuracy across 9 unseen Romanized & English OOD corpora (`n = 3,981`) from **`73.05%` -> `89.43%`** (`+35.47 pp` over `IndicLID-FTR` and `+59.51 pp` over `GlotLID-v4-small`).
2. **Code-Mixed Sentences & Word Spans (`+18.53 pp` sentence / `+38.04 pp` span F1):** Adds a contextual word/span tagger powering `detect_detailed()` / `detectDetailed()` (`96.50%` Macro Span-F1 on held-out `CodeMixBench`), while raising unseen Dakshina code-mixed sentence accuracy from **`76.90%` -> `95.44%`**.
3. **Konkani (`kok`) & Maithili (`mai`) Data Repairs (`+20.5 pp` / `+20.0 pp`):** Identified and removed upstream Marathi contamination (`19.3%` Marathi markers) in `IndicCorpV2` `gom.txt` and pure-English misannotations (`24.9%`) in `Bhasha-Abhijnaanam` Maithili, replacing them with clean MIT/Apache-2.0 datasets.
4. **Dual-Bag Word + Boundary Subword MLP & 262k Wide Linear:** Decouples whole-word/bigram lexical identity from boundary character `2..5`-grams, raising Cleaned Bhasha Romanized + English accuracy to **`96.29%`** and Native script accuracy to **`99.31%`**.

---

## Author-Reported Benchmarks (Lipi v1.0.0 vs. Lipi Next v2.0.0 vs. Baselines)

> **Methodology & Verification Note:** All numbers below are **author-reported** evaluations run on CPU (`AMD PRO A12-9800B R7`, 4 cores, 8 GB RAM) with strict train/test isolation (`leak_report == 0`). They have not yet undergone independent third-party evaluation. Full methodology, dataset prerequisites, and raw JSON/CSV artifacts are in [docs/benchmarks.md](docs/benchmarks.md), [docs/datasets.md](docs/datasets.md), and [`scripts/reproduce_benchmark_next.py`](scripts/reproduce_benchmark_next.py).

### 1. Lipi v1.0.0 vs. Lipi Next v2.0.0

| Benchmark Suite | Samples | Lipi v1.0.0 (`5.91 MiB`) | **Lipi Next v2.0.0 (`9.55 MiB`)** | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Strict Zero-Exposure External OOD** (9 unseen datasets) | 3,981 | 73.05% | **89.43%** | **+16.38 pp** |
| **Code-Mixed Sentences** (Unseen Dakshina) | 723 | 76.90% | **95.44%** | **+18.53 pp** |
| **Code-Mixed Word/Span Macro-F1** (`CodeMixBench`) | 11,790 toks | 58.47% | **96.50%** | **+38.04 pp** |
| **Dedicated Short Messages (`<= 4` words, Rom+En)** | 1,952 | 72.18% | **77.36%** (`85.13%` selective) | **+5.18 pp** |
| **Romanized Konkani (`kok`) F1** | 67 | 63.87% | **84.35%** | **+20.48 pp** |
| **Romanized Maithili (`mai`) F1** | 43 | 50.88% | **70.89%** | **+20.01 pp** |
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
| Custom fastText Baseline | 287.09 MiB | 62.30% | 63.12% | 81.60% | — |
| `IndicLID-FTR` / `FTN` | 269.35 / 248.48 MiB | 53.96% | 39.91% | 55.05% | 98.41% |
| `GlotLID-v4-small` | 33.71 MiB | 29.92% | 42.21% | 30.01% | 92.12% |

---

## Supported Languages (22 Scheduled Indian Languages + English)

| Group | Languages & ISO 639 Codes |
| :--- | :--- |
| **Romanized + Native Scripts (20 Indic + En)** | Hindi (`hi`), Tamil (`ta`), Bengali (`bn`), Telugu (`te`), Marathi (`mr`), Gujarati (`gu`), Kannada (`kn`), Malayalam (`ml`), Punjabi (`pa`), Urdu (`ur`), Sindhi (`sd`), Assamese (`as`), Nepali (`ne`), Odia (`or`), Sanskrit (`sa`), Maithili (`mai`), Konkani (`kok`), Kashmiri (`ks`), Bodo (`brx`), Manipuri (`mni`), English (`en`) |
| **Native-Primary Scripts (`doi`, `sat`)** | Dogri (`doi`, Devanagari), Santali (`sat`, Ol Chiki) |

---

## Honest Limitations

- **Short Messages (`<= 4` words):** `77.36%` accuracy on unconstrained 1–4 word Romanized snippets (`85.13%` selective accuracy when `!is_uncertain`). Short ambiguous tokens like `"na"`, `"seri"`, or `"in"` legitimately overlap across multiple languages.
- **Romanized Maithili (`mai`) & Nepali (`ne`) OOD:** Improved sharply in `v2.0.0` (`mai` Bhasha F1 `50.88%` -> `70.89%`; `ne` Strict OOD F1 `78.30%`), though overlapping Devanagari vocabulary written in informal Latin remains challenging.
- **Native IndicCorpV2 Konkani (`gom.txt`) Audit:** When evaluated against unfiltered `IndicCorpV2/gom.txt`, accuracy is `18.50%` because `323 / 400` rows in that upstream corpus are actually Marathi (`19.3%` Marathi markers vs `2.6%` Konkani). On verified clean Konkani (`Bhasha Test` + `konkani-bench`), Lipi Next achieves `98.83%` F1 and `100.0%` respectively.
- **Span Attribution Granularity:** The contextual word-span tagger classifies Latin tokens as Indic vs. English and attributes Indic runs to the dominant matrix Indic language; simultaneous two-Indic-language mixing within pure Latin script is not split word-by-word across Indic pairs.

## Documentation & Links

- **Live Browser Demo:** https://lipi-7h0.pages.dev/
- **GitHub Releases (`v2.0.1`):** https://github.com/A35-777/lipi/releases/tag/v2.0.1
- **PyPI (`lipi-lid`):** https://pypi.org/project/lipi-lid/
- **npm (`lipi-lid`):** https://www.npmjs.com/package/lipi-lid
- **Hugging Face (`A35-777/Lipi_AI`):** https://huggingface.co/A35-777/Lipi_AI
- **Docs:** [Benchmarks](docs/benchmarks.md) · [Architecture](docs/architecture.md) · [Datasets & Licenses](docs/datasets.md) · [v1 -> v2 Migration](docs/migration.md) · [Ollama Router Guide](docs/ollama_compatibility.md) · [Contributing](CONTRIBUTING.md)

## Repository Structure

```text
lipi/
├── model/             # Lipi Next v2.0.0 weights, config, metadata, model card (+ archived v1.0.0/)
├── benchmarks/        # Benchmark reports (JSON/CSV) & v1 vs Next comparisons
├── packages/
│   ├── python/        # lipi-lid Python package (NumPy-only + CLI)
│   └── javascript/    # lipi-lid JS/TS package (ESM + CJS + d.ts, zero deps)
├── examples/          # Runnable Python, Node.js, and minimal Browser examples
├── tests/             # Python SDK test suite
├── training/          # Audits, dataset acquisition, zero-leakage splits, training & eval
├── demo/              # CLI smoke demo & Gradio Hugging Face Space app
├── website/           # Cloudflare Pages live browser inference site (https://lipi-7h0.pages.dev)
└── docs/              # Architecture, datasets, benchmarks, migration & Ollama guides
```

## License

MIT — [LICENSE](LICENSE)
