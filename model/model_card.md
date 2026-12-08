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
- text-classification
metrics:
- accuracy
- f1
---

# Lipi v1.0.0 — Model Card

**Tagline:** Understand India's Languages, Even When They're Not Written in Their Scripts.

> **Important:** Lipi is a lightweight, non-generative **language identification classifier** (~5.91 MB compressed), **not** an LLM. It is designed for ultra-fast, offline, privacy-first language and script detection on CPU and in the browser.

## Model Summary

- **Developed by:** Arin Goel (`A35-777`)
- **Model Type:** Three-stage script-routed classifier combining deterministic Unicode script profiling, `int8`-quantized FNV-1a SubwordMLP (`EmbeddingBag + LayerNorm + GELU + Skip`), FNV-1a TF-IDF Linear classifiers, and temperature-scaled calibration.
- **Languages Supported:** 22 Scheduled Indian Languages + English (`23` total in native script; `21` languages in Romanized + English).
- **Compressed Size:** `5.91 MB` (`lipi-v1.bin.gz`, `8.28 MB` uncompressed binary).
- **License:** MIT

## Intended Use & Out-of-Scope Use

- **Intended Use:** Routing multilingual user messages, tagging Hinglish/Tanglish/Banglish/Tenglish/Roman Urdu social & chat inputs, pre-filtering corpora, client-side privacy-preserving language detection.
- **Out-of-Scope:** Text generation, translation, sentiment analysis, or languages outside India's 22 scheduled languages + English.

## Evaluation Summary (Held-Out Test Splits)

- **Overall Test (`n = 25,520`, 23 languages):** `97.16%` Accuracy, `96.77%` Macro-F1
- **Romanized + English (`n = 12,997`, 21 classes):** `95.51%` Accuracy, `92.11%` Macro-F1 (**`95.82%` Core-12 Accuracy**, **`96.26%` Core-12 Macro-F1**)
- **Native Script (`n = 12,523` Bhasha Test):** `98.87%` Accuracy, `98.53%` Macro-F1
- **Native Script OOD (`n = 8,797` IndicCorpV2):** `96.49%` Accuracy, `96.53%` Macro-F1
- **Unseen Natural Code-Mixed (`n = 723` Filtered Dakshina):** `76.90%` Accuracy, `85.17%` Macro-F1

## Training Data & Licenses

Trained strictly on open, commercially compatible datasets with record-level split isolation:
- `ai4bharat/Bhasha-Abhijnaanam` (CC0-1.0)
- `cis-lmu/GlotCC-V1` (CC0-1.0, filtered)
- `ai4bharat/IndicCorpV2` (CC0-1.0)
- `ai4bharat/Aksharantar` (CC0-1.0 mined / CC-BY-4.0 manual, used as transliteration lexicon)
- `findnitai/english-to-hinglish` (Apache-2.0)
- `Telugu-LLM-Labs/uonlp_culturaX_telugu_romanized_100k` (MIT)

## Limitations & Biases

- **Hindustani (`hi` / `ur`):** Everyday spoken Hindi and Urdu share substantial grammar and vocabulary in Roman script; short sentences using Perso-Arabic-origin words (e.g., *"maza"*) may lean toward Urdu or Hindi depending on context.
- **Tier-2 Romanized Overlap:** Maithili (`mai`, `50.88%` F1) and Konkani (`kok`, `63.87%` F1) have higher romanized confusion with Hindi and Marathi respectively.
- **Dogri (`doi`) & Santali (`sat`):** Supported in native scripts (Devanagari and Ol Chiki); excluded from the Romanized head due to lack of sufficient human-romanized evaluation data.
- **Short Inputs:** Inputs under 4 alphabetic characters or with low margin trigger `is_uncertain` / `is_ambiguous`.

## Links

- **GitHub:** https://github.com/A35-777/lipi
- **Live Playground:** https://lipi-7h0.pages.dev
