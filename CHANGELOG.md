# Changelog

All notable changes to **Lipi** are documented in this file.

## [1.0.0] - 2026-12-07
### Added
- **Lipi v1.0.0 Model:** Script-routed, quantized two-stage language identification model supporting 22 Indian languages + English in both Romanized and native scripts.
- **Calibrated Confidence & Ambiguity Detection:** Temperature-scaled probabilities, uncertainty flagging for short/non-linguistic inputs, and honest ambiguity reporting on closely related language pairs (`hi`/`ur`, `bn`/`as`, `ta`/`ml`, `hi`/`mr`, `pa`/`sd`).
- **Code-Mixing Detection:** Hybrid script-mixing and lexical token ratio estimation.
- **JavaScript/TypeScript SDK (`lipi-lid`):** Zero-dependency ESM/CJS + TypeScript package for Browser and Node.js.
- **Python SDK (`lipi-lid`):** Fast CPU inference with NumPy, batch support, and zero heavy ML framework requirements.
- **Reproducible Benchmarks:** Full evaluation suite comparing Lipi against `IndicLID-FTN`, `IndicLID-FTR`, `GlotLID-v4-small`, and a custom `fastText` baseline.
- **Web Playground:** Interactive browser-only inference demo deployed on Cloudflare Pages (`https://lipi-7h0.pages.dev`).
