# Changelog

All notable changes to **Lipi** are documented in this file.

## [2.0.2] - 2026-12-14
### Added
- **SDK Metadata & Loader Ergonomics (Python & JS/TS):** Added `Lipi.supported_languages()` (Python) and `Lipi.supportedLanguages()` (JS/TS) returning the 23 supported language codes cleanly, exported `LANGUAGE_NAMES` in Python `lipi.__all__`, added bare string `modelPath` support to JS `Lipi.load(options | string)` plus `top_k` / `topK` type validation and gzip error wrapping in `gunzipBytes`.
- **Language-Aware Backend Pipeline Example & AI Reference Docs:** Added [examples/python_backend_pipeline.py](examples/python_backend_pipeline.py) and [docs/ai_integration.md](docs/ai_integration.md), and expanded cross-implementation Python/JS parity tests covering 299 diverse samples with zero observed output mismatches.

### Improved
- **Inference Latency & Memory Footprint (Model Weights Byte-Identical):**
  - Kept Python linear/native `int8` coefficient storage compact with contiguous transposes and zero-copy buffer release in `Lipi.__init__`, reducing process RSS delta by ~71% (`53.92 -> 15.71 MiB`), retained load allocations by ~71% (`53.13 -> 15.41 MiB` traced), single-sentence latency by ~40% (`3.50 -> 2.11 ms`), and `detect_detailed` latency by ~54% (`9.56 -> 4.40 ms`).
  - Added fast ASCII FNV-1a hashing and native `node:zlib` decompression preference in Node.js, reducing JS model load time (`639.65 -> 255.10 ms`, -60%), single-sentence latency (`2.55 -> 1.23 ms`, -52%), `detectDetailed` latency (`3.89 -> 1.52 ms`, -61%), and raising batch throughput from `567.2` to `1,052.8 docs/s` (+86%).

### Fixed
- **Unicode Punctuation, Indic Digits & Invisible Characters:** Excluded script-block digits/punctuation (such as `।` Danda, `॥` Double Danda, Devanagari/Bengali/Tamil digits `१२३४५`) from script profiling so native punctuation no longer flips short strings or causes false code-mix triggers, added Ol Chiki/Vedic/Arabic extended coverage, and added NFC + fullwidth ASCII folding + directional mark (`U+200E`/`U+200F`/`U+2060`) stripping identically in Python and JS.
- **URL, `@mention`, and Bare Email Filtering:** Non-linguistic tokens (`https://...`, `@user`, emails) are stripped before classification and tagged as `"other"` in segments rather than biasing predictions toward English or noise classes.
- **Mixed-Script & Segment Confidence Parity:** Lowered mixed-script Indic detection threshold (`>= 2` Indic chars with `>= 15%` share), guarded 1–2 char Latin tokens in mixed-script inputs (`"hi தமிழ்"`), cached dominant matrix Indic predictions during `detect_detailed`, and fixed merged-segment confidence averaging in both Python and JS.
- **Model Integrity Preserved:** Underlying **Lipi Next v2.0.0** weights (`lipi-next-v2.bin.gz`: `10,008,720` bytes, `13,430,879` parameters) and `lipi-v1.bin.gz` (`6,196,226` bytes) remain unmodified and byte-for-byte identical.

## [2.0.1] - 2026-12-13
### Added
- **Zero-Dependency Python CLI (`lipi` / `python -m lipi`):** Added [cli.py](packages/python/src/lipi/cli.py), [__main__.py](packages/python/src/lipi/__main__.py), and the `[project.scripts]` console entry point supporting `--detailed`, `--json`, `--top-k`, `--weights`, `--version`, and `stdin` streaming.
- **Runnable Integration Examples & Templates:** Added practical examples under `examples/` ([python_codemix_spans.py](examples/python_codemix_spans.py), [python_routing_and_batch.py](examples/python_routing_and_batch.py), [node_esm_and_batch.mjs](examples/node_esm_and_batch.mjs), [browser_minimal.html](examples/browser_minimal.html)) plus [feature_request.md](.github/ISSUE_TEMPLATE/feature_request.md) and [config.yml](.github/ISSUE_TEMPLATE/config.yml).

### Fixed
- **Mixed-Script Native Token Tagging (Python & JS/TS):** Fixed `_build_segments` and `buildSegments` so non-Latin script tokens are preserved instead of labeled `"other"`, and native tokens matching the sentence's Indic script family inherit `primary_language` when supported rather than misfiring on single-word scoring in Latin-heavy mixed-script inputs.
- **Bundle & Batch Validation:** Added `LIPI` header/JSON/gzip/directory validation on Python and JS bundle loads and explicit `Array.isArray` type checks in `detectBatch` / `detectDetailedBatch`.
- **Documentation, Parameter Count & Playground Fixes:** Corrected model card parameter counts (`13,430,879` total; `1,277,967` native specialists), fixed broken `docs/benchmarks.md` image links and `lipi-next` branch references, added author-reported benchmark attributions and `data/` reproduction prerequisites, and fixed literal backticks, `.meta-foot` spacing, mobile sub-navigation, hero `<pre>` wrapping, and preset active-state clearing in `website/`.

## [2.0.0] - 2026-12-08 (Lipi Next)
### Added
- **Lipi Next Model (`lipi-next-v2.bin.gz`, Format `LIPI` v2):** Upgraded Dual-Bag SubwordMLP (`49,152` word/bigram buckets + `65,536` boundary char-ngram buckets, `H=192`) + `262,144`-bucket Wide-Linear classifier + cleaned Dual Native Specialists + Contextual Word/Span Code-Mixing Tagger (`65,536` buckets, `int8` quantized). Footprint: `9.55 MiB` (`10.01 MB`) compressed, `14.05 MiB` (`14.73 MB`) raw (`13,430,879` total trainable parameters).
- **`detect_detailed()` (Python) & `detectDetailed()` (JS/TS):** Word/span-level code-mixing analysis returning `languages_detected` / `languagesDetected` and contiguous `segments` (`[["yaar", "hi"], ["that meeting was so boring", "en"]]`), achieving `96.50%` Macro Span-F1 (`96.61%` token accuracy) on held-out `CodeMixBench`.
- **Strict Zero-Exposure External OOD & Short-Message Benchmarks:** Added unseen evaluation benchmarks across 9 external Romanized/English sources (`3,981` samples -> `89.43%` vs `73.05%` in v1.0.0) and dedicated short messages `<= 4` words (`1,952` Rom+En samples -> `77.36%` vs `72.18%` in v1.0.0, `85.13%` selective accuracy).
- **`prepublishOnly` & Packaging Safety:** Enforced dual ESM/CJS/TypeScript + bundled weight tests before npm publish, fixed ESM `import.meta.url` resolution precedence, and archived `v1.0.0` immutably under `model/v1.0.0/` and `benchmarks/v1.0.0/`.

### Fixed
- **Konkani (`kok`) & Maithili (`mai`) Data Corruption:** Removed Marathi-contaminated `IndicCorpV2` `gom.txt` from training (`19.3%` Marathi markers) and cleaned `Bhasha-Abhijnaanam` Maithili English misannotations (`24.9%`), lifting Romanized `kok` F1 (`63.87%` -> `84.35%`) and `mai` F1 (`50.88%` -> `70.89%`).
- **Dakshina Code-Mixed Regression:** Eliminated English sentence bias on code-mixed sentences, lifting Dakshina code-mix accuracy from `76.90%` -> `95.44%` (+18.53 pp).
- **Binary (`MiB`) vs. Decimal (`MB`) Unit Consistency:** Standardized size reporting across docs, SDK READMEs, and model cards.

## [1.0.0] - 2026-12-07
### Added
- **Lipi v1.0.0 Model:** Script-routed, quantized two-stage language identification model supporting 22 Indian languages + English in both Romanized and native scripts (`5.91 MiB` / `6.20 MB` compressed).
- **Calibrated Confidence & Ambiguity Detection:** Temperature-scaled probabilities, uncertainty flagging for short/non-linguistic inputs, and honest ambiguity reporting on closely related language pairs (`hi`/`ur`, `bn`/`as`, `ta`/`ml`, `hi`/`mr`, `pa`/`sd`).
- **Code-Mixing Detection:** Hybrid script-mixing and lexical token ratio estimation.
- **JavaScript/TypeScript SDK (`lipi-lid`):** Zero-dependency ESM/CJS + TypeScript package for Browser and Node.js.
- **Python SDK (`lipi-lid`):** Fast CPU inference with NumPy, batch support, and zero heavy ML framework requirements.
- **Reproducible Benchmarks:** Full evaluation suite comparing Lipi against `IndicLID-FTN`, `IndicLID-FTR`, `GlotLID-v4-small`, and a custom `fastText` baseline.
- **Web Playground:** Interactive browser-only inference demo deployed on Cloudflare Pages (`https://lipi-7h0.pages.dev`).
