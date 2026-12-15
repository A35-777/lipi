# Lipi (`lipi-lid` v2.0.2 · Lipi Next v2.0.0 Model)

**Understand Every Way India Writes — 100% offline, in milliseconds.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Release](https://img.shields.io/badge/release-v2.0.2-indigo.svg)](https://github.com/A35-777/lipi/releases/tag/v2.0.2)
[![PyPI](https://img.shields.io/badge/PyPI-lipi--lid%20v2.0.2-3775A9.svg)](https://pypi.org/project/lipi-lid/)
[![npm](https://img.shields.io/badge/npm-lipi--lid%20v2.0.2-CB3837.svg)](https://www.npmjs.com/package/lipi-lid)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-A35--777%2FLipi__AI-FFD21E.svg)](https://huggingface.co/A35-777/Lipi_AI)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-lipi--7h0.pages.dev-0f766e.svg)](https://lipi-7h0.pages.dev/)
[![llms.txt](https://img.shields.io/badge/AI%20Docs-llms.txt-4f46e5.svg)](llms.txt)

**Lipi** is an open-source (MIT), `9.55 MiB` (`10.01 MB`) offline **language identification and word-span code-mixing library** for **22 Scheduled Indian Languages + English**. It detects native Indic Unicode scripts, informal Romanized Indian writing (Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu, Romi Konkani, Maithili), and English-Indic code-mixed text in a few milliseconds on CPU — with **NumPy-only Python** and **zero-dependency Browser/Node.js JavaScript/TypeScript** SDKs.

> **100% Local / Offline Inference:** Lipi bundles `int8`-quantized weights (`lipi-next-v2.bin.gz`) directly inside both packages. There are **no cloud API calls, no API keys, no GPU requirements, and no PyTorch/ONNX runtime overhead**. Lipi is a specialized non-generative classifier (not an LLM).

---

## Install in 5 Seconds

```bash
# Python (>= 3.9, NumPy-only + `lipi` CLI)
pip install lipi-lid

# JavaScript / TypeScript (Node.js >= 18 ESM/CJS & Browser, 0 dependencies)
npm install lipi-lid
```

Or try it directly in your browser with zero install: **https://lipi-7h0.pages.dev/**

---

## 30-Second Quick Start

### Python

```python
from lipi import Lipi

detector = Lipi.load()  # Loads bundled 9.55 MiB Lipi Next v2.0.0 weights offline

# 1. Sentence detection
res = detector.detect("kal school mein bahut maza aaya")
print(res.language, res.language_name, res.writing_style, round(res.confidence, 4))
# -> hi Hindi romanized 0.9999

# 2. Code-mixed word/span segmentation
cm = detector.detect_detailed("आज का meeting बहुत important है")
print(cm.primary_language, cm.writing_style, cm.is_code_mixed, cm.languages_detected)
# -> hi mixed True ['hi', 'en']
print([(s.text, s.language, s.writing_style) for s in cm.segments])
# -> [('आज का', 'hi', 'native'), ('meeting', 'en', 'english'), ('बहुत', 'hi', 'native'), ('important', 'en', 'english'), ('है', 'hi', 'native')]
```

### Python CLI

```bash
lipi "naan school ku poren"
# -> ta (Tamil) | style=romanized | conf=98.05% | 2.15 ms

lipi --detailed --json "yaar that meeting was so boring"
```

### JavaScript / TypeScript (Node.js & Browser)

```ts
import { Lipi } from "lipi-lid";

// Node.js (ESM or CommonJS `require("lipi-lid")`) auto-loads bundled weights:
const detector = await Lipi.load();

// Browser: copy weights/lipi-next-v2.bin.gz to your static public folder and pass its URL:
// const detector = await Lipi.load({ modelPath: "/weights/lipi-next-v2.bin.gz" });

const res = detector.detect("naan school ku poren");
console.log(res.language, res.writingStyle, res.confidence);
// -> "ta" "romanized" 0.9805

const cm = detector.detectDetailed("yaar that meeting was so boring");
console.log(cm.primaryLanguage, cm.isCodeMixed, cm.segments.map((s) => [s.text, s.language]));
// -> "hi" true [["yaar", "hi"], ["that meeting was so boring", "en"]]
```

---

## Real Output Format Examples

**`detect("kal tum kya kar rahe ho?")`** (`DetectionResult`):
```json
{
  "language": "hi",
  "language_name": "Hindi",
  "writing_style": "romanized",
  "confidence": 0.9981,
  "code_mixed": false,
  "is_uncertain": false,
  "is_ambiguous": false,
  "script": "Latin",
  "alternatives": [
    {"language": "hi", "language_name": "Hindi", "confidence": 0.9981},
    {"language": "ks", "language_name": "Kashmiri", "confidence": 0.0008},
    {"language": "sa", "language_name": "Sanskrit", "confidence": 0.0005}
  ],
  "latency_ms": 2.41
}
```

**`detect_detailed("yaar that meeting was so boring")`** (`DetailedDetectionResult` / `detectDetailed` in JS uses `camelCase`):
```json
{
  "primary_language": "hi",
  "language": "hi",
  "language_name": "Hindi",
  "writing_style": "romanized",
  "confidence": 0.4846,
  "is_code_mixed": true,
  "code_mixed": true,
  "is_uncertain": false,
  "is_ambiguous": false,
  "script": "Latin",
  "languages_detected": ["hi", "en"],
  "segments": [
    {"text": "yaar", "language": "hi", "language_name": "Hindi", "writing_style": "romanized", "confidence": 0.9791, "is_uncertain": false},
    {"text": "that meeting was so boring", "language": "en", "language_name": "English", "writing_style": "english", "confidence": 0.921, "is_uncertain": false}
  ]
}
```

---

## Input Varieties Handled

| Input Type | Example | Lipi Behavior (`writing_style` / `writingStyle`) |
| :--- | :--- | :--- |
| **Native Indic Scripts** | `"தமிழ் ஒரு செம்மொழி ஆகும்"`, `"मैं आज स्कूल जा रहा हूँ"` | `"native"` — deterministic Unicode script routing + quantized native disambiguator for shared scripts (`Devanagari`, `Bengali`, `Arabic`) |
| **Romanized Indian Languages** | `"kal tum kya kar rahe ho?"`, `"ami aaj college jabo na"` | `"romanized"` — Dual-Bag Word+Boundary SubwordMLP + 262k Wide-Linear classifier |
| **Code-Mixed (All-Latin)** | `"yaar that meeting was so boring"` | `code_mixed: true` — contextual span tagger separates Indic (`hi`) and English (`en`) runs |
| **Mixed-Script (Indic + English)** | `"आज का meeting बहुत important है"` | `"mixed"`, `code_mixed: true` — native script tokens tagged `hi` (`"native"`), Latin English tokens tagged `en` (`"english"`) |
| **Plain English** | `"Please send the quarterly report before 5 PM."` | `"english"` — high-precision English calibration |

---

## Python vs. JavaScript Options

| Dimension | Python (`lipi-lid`) | JavaScript / TypeScript (`lipi-lid`) |
| :--- | :--- | :--- |
| **Install** | `pip install lipi-lid` | `npm install lipi-lid` |
| **Runtime Dependencies** | `numpy>=1.23.0` only | `0` runtime dependencies |
| **Package Size** | `~10.0 MB` wheel (`9.55 MiB` weights included) | `~10.0 MB` npm package (`9.55 MiB` weights included) |
| **Environments** | Python `>= 3.9` (Linux, macOS, Windows CPU) | Node.js `>= 18.0.0` (ESM + CJS) & Modern Browsers |
| **CLI Included** | Yes (`lipi` and `python -m lipi`) | Programmatic SDK (use Python CLI or Node scripts) |
| **Loading Pattern** | `Lipi.load()` (sync, optional `str \| Path`) | `await Lipi.load()` (Node) / `await Lipi.load({ modelPath })` (Browser) |
| **Best For** | FastAPI, Flask, Django, data pipelines, CLI tools, LLM routing | Express.js, Node backends, client-side web apps, Chrome extensions |

---

## API Reference Summary

- **`Lipi.load(...)`** — Load bundled `Lipi Next v2.0.0` weights (or legacy `lipi-v1.bin.gz`).
- **`detect(text, top_k=3)`** — Returns `DetectionResult` (`language`, `language_name`, `writing_style`, `confidence`, `code_mixed`, `is_uncertain`, `is_ambiguous`, `script`, `alternatives`, `latency_ms`).
- **`detect_detailed(text, top_k=3)` / `detectDetailed(text, topK=3)`** — Adds `primary_language`/`primaryLanguage`, `is_code_mixed`/`isCodeMixed`, `languages_detected`/`languagesDetected`, and `segments`.
- **`detect_batch(texts, top_k=3)` / `detectBatch(texts, topK=3)`** — Batch detection over a sequence/array of strings.
- **`detect_detailed_batch(texts, top_k=3)` / `detectDetailedBatch(texts, topK=3)`** — Batch detailed code-mix detection.

Full method signatures, return types, CLI flags, and exceptions: **[docs/api_reference.md](docs/api_reference.md)**.

---

## Framework Integrations & Runnable Examples

Tested, zero-bloat integration examples live in [`examples/`](examples/):

- **Python Web Frameworks & Pipelines:**
  - [FastAPI Service](examples/python_fastapi_app.py) (`POST /detect` & `POST /detect/batch`)
  - [Flask App](examples/python_flask_app.py) (`POST /detect` & `/health`)
  - [Django View](examples/python_django_view.py) (standalone minimal settings + `JsonResponse`)
  - [Batch Text Processing](examples/python_batch_processing.py) (throughput + validation)
  - [Multilingual Content Routing](examples/python_content_routing.py) (`is_uncertain` / `is_ambiguous` / LLM queue routing)
  - [Code-Mix Spans](examples/python_codemix_spans.py) & [Routing + Batch](examples/python_routing_and_batch.py)
- **JavaScript / TypeScript & Browser:**
  - [Node.js Quickstart](examples/node_quickstart.mjs) & [Node.js ESM + Batch](examples/node_esm_and_batch.mjs)
  - [Express.js API](examples/node_express_app.mjs) (`POST /api/detect` & `POST /api/detect-batch`)
  - [Batch Processing (Node)](examples/node_batch_processing.mjs)
  - [Language-Aware App Routing (Node)](examples/node_language_routing.mjs)
  - [Minimal Browser HTML](examples/browser_minimal.html) & [Interactive Browser Integration HTML](examples/browser_integration.html)
- **LLM Routing & Gradio:** [`docs/ollama_compatibility.md`](docs/ollama_compatibility.md) · [`demo/cli_demo.py`](demo/cli_demo.py) · [`demo/hf_space/app.py`](demo/hf_space/app.py)

---

## Troubleshooting

- **Browser throws an error when calling `Lipi.load()` with no arguments:** Browsers cannot read `node_modules/` directly. Copy `node_modules/lipi-lid/weights/lipi-next-v2.bin.gz` to your static folder and call `await Lipi.load({ modelPath: "/weights/lipi-next-v2.bin.gz" })` (or `{ modelBytes }`).
- **Custom path ignored in JavaScript (`Lipi.load("./lipi-v1.bin.gz")`):** Always pass an options object in JavaScript: `await Lipi.load({ modelPath: "./lipi-v1.bin.gz" })`.
- **`TypeError` in `detect_batch` / `detectBatch`:** Pass a list/array (`["text"]`), not a bare string `"text"`.
- **`Invalid Lipi model bundle: missing 'LIPI' header`:** Check that your browser URL returns HTTP `200` binary `.bin.gz` bytes rather than an HTML `404` fallback page.
- **Unexpected prediction on 1–2 word snippets (`"ok"`, `"hi"`, `"na"`):** Always inspect `is_uncertain` (`res.is_uncertain`) and `is_ambiguous` (`res.is_ambiguous` -> check `alternatives`) before hard-routing short text.

---

## AI Discoverability & Assistant Guides

- **Machine-Readable LLM Docs:** [`llms.txt`](llms.txt) · [`llms-full.txt`](llms-full.txt) (also hosted at `https://lipi-7h0.pages.dev/llms.txt` and `https://lipi-7h0.pages.dev/llms-full.txt`)
- **AI & Integration Documentation:**
  - [AI Integration Guide](docs/ai_integration_guide.md)
  - [Using LIPI with AI Coding Assistants](docs/using_lipi_with_ai_coding_assistants.md)
  - [Python Integration Guide](docs/python_integration.md) · [JavaScript Integration Guide](docs/javascript_integration.md)
  - [Use-Case Reference & Limitations](docs/use_cases.md) · [API Reference](docs/api_reference.md)

---

## Supported Languages (22 Scheduled Indian Languages + English)

| Group | Languages & ISO 639 Codes |
| :--- | :--- |
| **Romanized + Native Scripts (20 Indic + En)** | Hindi (`hi`), Tamil (`ta`), Bengali (`bn`), Telugu (`te`), Marathi (`mr`), Gujarati (`gu`), Kannada (`kn`), Malayalam (`ml`), Punjabi (`pa`), Urdu (`ur`), Sindhi (`sd`), Assamese (`as`), Nepali (`ne`), Odia (`or`), Sanskrit (`sa`), Maithili (`mai`), Konkani (`kok`), Kashmiri (`ks`), Bodo (`brx`), Manipuri (`mni`), English (`en`) |
| **Native-Primary Scripts (`doi`, `sat`)** | Dogri (`doi`, Devanagari), Santali (`sat`, Ol Chiki) |

---

## Author-Reported Benchmarks (`Lipi Next v2.0.0` vs `v1.0.0` & Baselines)

> **Methodology & Verification Note:** All numbers below are **author-reported** evaluations run on CPU (`AMD PRO A12-9800B R7`, 4 cores, 8 GB RAM) with strict train/test isolation (`leak_report == 0`). They have not yet undergone independent third-party evaluation. Full methodology, dataset prerequisites (`data/`), and raw JSON/CSV artifacts are in [docs/benchmarks.md](docs/benchmarks.md), [docs/datasets.md](docs/datasets.md), and [`scripts/reproduce_benchmark_next.py`](scripts/reproduce_benchmark_next.py).

| Benchmark Suite | Samples | Lipi v1.0.0 (`5.91 MiB`) | **Lipi Next v2.0.0 (`9.55 MiB`)** | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Strict Zero-Exposure External OOD** (9 unseen datasets) | 3,981 | 73.05% | **89.43%** | **+16.38 pp** |
| **Code-Mixed Sentences** (Unseen Dakshina) | 723 | 76.90% | **95.44%** | **+18.53 pp** |
| **Code-Mixed Word/Span Macro-F1** (`CodeMixBench`) | 11,790 toks | 58.47% | **96.50%** | **+38.04 pp** |
| **Dedicated Short Messages (`<= 4` words, Rom+En)** | 1,952 | 72.18% | **77.36%** (`85.13%` selective) | **+5.18 pp** |
| **Romanized Konkani (`kok`) F1** | 67 | 63.87% | **84.35%** | **+20.48 pp** |
| **Romanized Maithili (`mai`) F1** | 43 | 50.88% | **70.89%** | **+20.01 pp** |
| **Cleaned Bhasha Romanized + En** | 12,974 | 95.68% | **96.29%** | **+0.61 pp** |
| **Native Scripts** (`Bhasha Test`) | 12,523 | 98.87% | **99.31%** | **+0.44 pp** |
| **Avg CPU Inference Latency** | 1,000 | 2.13 ms | **2.77 ms** (`396.7 docs/s`) | +0.64 ms |

---

## Links & Repository Structure

- **PyPI (`lipi-lid` v2.0.2):** https://pypi.org/project/lipi-lid/
- **npm (`lipi-lid` v2.0.2):** https://www.npmjs.com/package/lipi-lid
- **Live Playground:** https://lipi-7h0.pages.dev/
- **Hugging Face Model (`A35-777/Lipi_AI`):** https://huggingface.co/A35-777/Lipi_AI
- **Changelog:** [CHANGELOG.md](CHANGELOG.md) · **Architecture:** [docs/architecture.md](docs/architecture.md) · **Migration (v1 -> v2):** [docs/migration.md](docs/migration.md) · **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md)

```text
lipi/
├── llms.txt & llms-full.txt  # AI-friendly documentation manifests (also served at web root)
├── packages/
│   ├── python/               # lipi-lid Python SDK (NumPy-only) + `lipi` CLI
│   └── javascript/           # lipi-lid TypeScript/JS SDK (ESM + CJS + Browser, 0 deps)
├── examples/                 # FastAPI, Flask, Django, Express, Node, Browser, Batch & Routing
├── docs/                     # API ref, Python/JS guides, AI assistant prompts & benchmarks
├── model/                    # Lipi Next v2.0.0 weights, config, metadata (+ archived v1.0.0/)
├── benchmarks/               # Author-reported JSON/CSV evaluation suites & comparison charts
├── tests/                    # Python SDK & CLI tests (JS tests in packages/javascript/tests/)
└── website/                  # Cloudflare Pages playground (https://lipi-7h0.pages.dev)
```

## License

MIT — [LICENSE](LICENSE)
