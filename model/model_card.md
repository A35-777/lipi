---
language:
- hi
- ta
- bn
- te
- mr
- gu
- kn
- ml
- pa
- ur
- sd
- en
- as
- ne
- or
- sa
- mai
- kok
- ks
- brx
- mni
- doi
- sat
license: mit
library_name: lipi-lid
tags:
- language-identification
- romanized-indian-languages
- hinglish
- tanglish
- banglish
- indic-nlp
- code-mixing
- span-classification
- text-classification
metrics:
- accuracy
- f1
---

# Lipi Next (v2.0.0) — Model Card

**Tagline:** Understand Every Way India Writes.

> **Important:** Lipi Next (`v2.0.0`) is a lightweight, non-generative **language identification and code-mixing span classification model** (`9.55 MiB` / `10.01 MB` compressed, `14.05 MiB` / `14.73 MB` raw binary), **not** an LLM. It runs 100% offline on CPU and inside modern browsers. The immutable `v1.0.0` release weights and model card remain archived under [model/v1.0.0/](v1.0.0/).

## What's New in Lipi Next (`v2.0.0`) vs `v1.0.0`

1. **Dual-Bag SubwordMLP + 262k Wide-Linear + Cleaned Dual Native Specialists:** Separates whole-word/bigram hashing (`49,152` buckets) from boundary character `2..5`-grams (`65,536` buckets), paired with a `262,144`-bucket linear classifier (`int8` quantized).
2. **Contextual Word/Span Code-Mixing Tagger (`65,536` buckets, `+-1` context):** Enables `detect_detailed()` / `detectDetailed()` returning `languages_detected` and contiguous word-level language segments (`96.50%` Macro Span-F1 on `CodeMixBench`) while boosting unseen Dakshina Code-Mixed sentence accuracy from **`76.90%` -> `95.44%`** (+18.53 pp).
3. **Upstream Dataset Repairs:**
   - Removed Marathi contamination (~19.3% Marathi marker rate) discovered in `IndicCorpV2` `gom.txt` (`kok`) and replaced with MIT-licensed Devanagari Konkani books + `Bhasha` Konkani — lifting Romanized Konkani F1 from **`63.87%` -> `84.35%`** (+20.5 pp) and Native Konkani F1 from **`88.42%` -> `98.83%`**.
   - Cleaned pure-English misannotations (~24.9%) discovered in `Bhasha-Abhijnaanam` Maithili (`mai`) and enriched Maithili with `MIT` & `Apache-2.0` Maithili corpora — lifting Romanized Maithili F1 from **`50.88%` -> `70.89%`** (+20.0 pp).
4. **Strict Zero-Exposure External OOD Generalization:** Lifts unseen external Romanized + English OOD accuracy across 9 languages (`n = 3,981`) from **`73.05%` -> `89.43%`** (+16.38 pp), vs `53.96%` for `IndicLID-FTR` and `29.92%` for `GlotLID-v4-small`.

## Model Summary & Parameter Counts

- **Developed by:** Arin Goel (`A35-777`)
- **Total Trainable Parameters:** `13,430,879` (packed in `int8` + `float16` scales; verified against `model/next/metadata/metadata.json` and bundle tensor headers)
  - Latin DualBagSubwordMLP: `6,582,330`
  - Latin Wide-Linear (`262,144 x 21`): `5,505,045`
  - Contextual Word-Span Tagger (`65,536 x 1`): `65,537`
  - Native Dual Specialists (Devanagari `131k x 9`, Bengali `16k x 3`, Arabic `16k x 3`): `1,277,967`
- **Compressed Size (`lipi-next-v2.bin.gz`):** `9.55 MiB` (`10.01 MB`, `10,008,720` bytes)
- **Raw Uncompressed Bundle:** `14.05 MiB` (`14.73 MB`, `14,733,156` bytes)
- **Languages Supported:** 22 Scheduled Indian Languages + English (`23` native scripts; `21` Romanized + English classes)
- **License:** MIT

## Measured Benchmark Summary (Author-Reported, CPU: AMD PRO A12-9800B R7, 4 cores, 8 GB RAM)

| Evaluation Split | Count | Lipi v1.0.0 | **Lipi Next v2.0.0** |
| :--- | :---: | :---: | :---: |
| Original Overall Test (`test.jsonl`) | 25,520 | 97.16% | **97.68%** |
| Original Romanized + En | 12,997 | 95.51% | **96.11%** |
| Cleaned Bhasha Rom + En (`mai` bug removed) | 12,974 | 95.68% | **96.29%** |
| Strict Zero-Exposure OOD (9 unseen datasets) | 3,981 | 73.05% | **89.43%** |
| Dedicated Short Messages (`<= 4` words, Rom+En) | 1,952 | 72.18% | **77.36%** |
| Code-Mixed Sentences (Unseen Dakshina) | 723 | 76.90% | **95.44%** |
| Code-Mixed Token/Span Macro-F1 (`CodeMixBench`) | 11,790 toks | 58.47% | **96.50%** |
| Native Scripts (`Bhasha Test`) | 12,523 | 98.87% | **99.31%** |
| Native Strict OOD (`kok` + `mai`) | 1,700 | 99.76% | **99.94%** |
| Single-Sentence CPU Latency | 1,000 | 2.13 ms | **2.77 ms** |

## Limitations & Biases

- **Short Conversational Snippets (`<= 4` words):** Although improved by `+5.18 pp` (`72.18%` -> `77.36%`), very short ambiguous words like `"seri"`, `"na"`, or `"in"` still carry genuine cross-language ambiguity without context (`85.13%` selective accuracy when `!uncertain`).
- **Romanized Maithili (`mai`) & Nepali (`ne`) OOD:** Romanized `mai` improved from `50.88%` to `70.89%` F1, and OOD Nepali `ne` sits at `78.30%` F1 on noisy social tweets; both retain lexical overlap with Hindi in unconstrained romanization.
- **Per-Word Span Language Attribution:** For pure Latin sentences mixing two Indic languages simultaneously (e.g. Hindi + Tamil in one Latin sentence), the span tagger separates Indic vs. English tokens and attributes Indic spans to the dominant Indic matrix language rather than running 21-way word-by-word disambiguation on single words.
- **Dogri (`doi`) & Santali (`sat`):** Supported in native scripts (`Devanagari` and `Ol Chiki`); excluded from the Romanized head due to lack of sufficient human-romanized evaluation benchmarks.

## Links
- **GitHub:** https://github.com/A35-777/lipi
- **Hugging Face:** https://huggingface.co/A35-777/Lipi_AI
- **PyPI (`lipi-lid`):** https://pypi.org/project/lipi-lid/
- **npm (`lipi-lid`):** https://www.npmjs.com/package/lipi-lid
- **Live Playground:** https://lipi-7h0.pages.dev/
