# Lipi — Product Hunt Launch Kit

> **Status:** Unsubmitted Draft Prepared (ready for maker review before selecting a launch date or submitting publicly).

---

## Core Listing Metadata

- **Product Name:** `Lipi` (4 chars; limit: 40)
- **Website / Launch URL:** `https://lipi-7h0.pages.dev`
- **Source Code / Repository:** `https://github.com/A35-777/lipi`
- **Tagline (56 / 60 chars):**
  `Offline language ID for Hinglish, Tanglish & 22+ scripts`
- **Pricing:** Free & Open Source (`MIT`)
- **Product State:** Default (Live)
- **Open Source:** `true`
- **Solo Maker:** `true`
- **Topics:** `Developer Tools`, `Open Source`, `Artificial Intelligence`
- **Categories:** `LLM Developer Tools`, `Predictive AI`

---

## Short Description (424 / 500 chars)

> Lipi is a 5.9 MB open-source, MIT-licensed language identification model built for romanized Indian languages (Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu & 15+ more), native Indic scripts, and English. It runs 100% offline in browsers (~5 ms) and CPU Python/Node.js apps (2.1 ms avg, 486 docs/sec) with calibrated confidence and zero LLM overhead — scoring 95.5% on Romanized+English vs 70.4% for IndicLID-FTR.

---

## Detailed Description

**Understand India's languages — even when they're not written in their scripts.**

Hundreds of millions of people type Hindi, Tamil, Bengali, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi, and Urdu using the Latin alphabet (*"kal tum kya kar rahe ho?"*, *"naan school ku poren"*). Off-the-shelf language detectors either label all Latin text as English/Indonesian or bundle 250+ MB models that struggle on real-world romanized chat.

**Lipi** solves this in **5.9 MB** (`lipi-v1.bin.gz`, int8 quantized) with zero runtime dependencies:

- **High Romanized Accuracy:** `95.51%` accuracy across 21 Romanized + English classes (`96.26%` Macro-F1 across 12 major Indian languages + English), outperforming `IndicLID-FTR` (`70.44%`, 269 MB), `GlotLID-v4-small` (`73.33%`, 33.7 MB), and a custom 287 MB `fastText` baseline (`91.24%`).
- **Native Indic Scripts + English:** `98.87%` on Bhasha-Abhijnaanam native scripts and `99.53%` on English.
- **Tiny & Offline Everywhere:** Runs locally in browsers (`https://lipi-7h0.pages.dev`), Node.js (`lipi-lid` on npm), and Python (`lipi-lid` on PyPI) at `2.13 ms` average CPU latency (`486.8 docs/sec`).
- **Developer-Friendly Structured Output:** Returns calibrated confidence, script metadata (`romanized`, `native`, `mixed`), uncertainty/ambiguity handling for close pairs (Hindi vs. Urdu, Hindi vs. Marathi), code-mix detection, and ranked top-k predictions.
- **Commercially Permissive End-to-End:** Trained exclusively on `CC0-1.0`, `MIT`, and `Apache-2.0` datasets (`Bhasha-Abhijnaanam`, `GlotCC-V1`, `IndicCorpV2`, `Aksharantar`, `english-to-hinglish`, `Dakshina`) with strict group-level train/dev/test deduplication and zero leakage.

---

## Maker's First Comment

Hey Product Hunt! I'm Arin, and I built **Lipi** to solve a surprisingly painful NLP problem: figuring out which Indian language someone is typing when they write in English letters.

Standard detectors see `"naan school ku poren"` or `"kal tum kya kar rahe ho?"` and either guess English, misclassify Tamil as Malayalam (`IndicLID-FTR` scores 70.4% overall on our 21-class Romanized+English benchmark), or require heavy neural models you can't ship inside a browser tab or edge worker.

**How Lipi works under the hood:**
- **Two-stage script routing:** A compact `int8`-quantized hybrid ensemble (`SubwordMLP` + balanced multi-scale `FNV-1a` linear head) handles Latin/romanized text, while dedicated native specialists disambiguate Devanagari, Bengali-Assamese, and Perso-Arabic scripts.
- **No external runtime:** Pure TypeScript/JavaScript (Browser + Node.js) and pure NumPy Python SDKs decompress the single `5.91 MB` weight bundle once in ~154 ms and infer in **2.1 ms** on CPU.
- **Honest benchmarks & limitations:** Every evaluation script and result is open in `benchmarks/results.json`. We explicitly document where short text is ambiguous (such as Hindustani Hindi/Urdu overlap or lower-resource Romanized Maithili/Konkani).

Try it live — 100% client-side with zero network calls after model load — at `https://lipi-7h0.pages.dev`, or check out the code & reproducible benchmarks on GitHub (`A35-777/lipi`). Would love your feedback and test sentences!

---

## Visual Assets (`docs/launch_assets/`)

| Slot | File | Recommended Caption |
| --- | --- | --- |
| Thumbnail (240x240) | `docs/launch_assets/thumbnail_240x240.png` | Lipi monogram mark (`लिपि` / Lipi) |
| Gallery 1 | `docs/launch_assets/gallery_1_hero.png` | Lipi interactive offline playground detecting Hinglish, Tanglish & mixed scripts |
| Gallery 2 | `docs/launch_assets/gallery_2_benchmarks.png` | Fair benchmark comparison: 95.5% Romanized+En accuracy in 5.9 MB vs IndicLID, GlotLID & fastText |
| Gallery 3 | `docs/launch_assets/gallery_3_sdks.png` | Zero-dependency JavaScript/TypeScript & Python SDKs (`lipi-lid`) |
| Gallery 4 | `docs/launch_assets/gallery_4_architecture.png` | Two-stage script-routed int8 architecture (~2.1 ms CPU latency) |

---

## 45-Second Demo Video / GIF Script

1. **0:00–0:08 (Problem):** Show standard text inputs like `"kal tum kya kar rahe ho?"` and `"naan school ku poren"` with "Written in Latin script — which of 20+ Indian languages is this?".
2. **0:08–0:20 (Live Offline Browser Demo):** Open `https://lipi-7h0.pages.dev`, show `Model loaded locally · 100% offline`, click **Hinglish** (`Hindi 83.5%, romanized`), **Tanglish** (`Tamil 81.9%, romanized`), and **Mixed Script** (`Hindi 62.0%, mixed, code-mixed: true`) updating instantaneously in <6 ms.
3. **0:20–0:32 (Benchmarks & Size):** Scroll to the Benchmark table comparing Lipi (`5.9 MB`, `95.5%` Rom+En) against `IndicLID-FTR` (`269.4 MB`, `70.4%`) and `GlotLID-v4-small` (`33.7 MB`, `73.3%`).
4. **0:32–0:45 (Developer Integration):** Show 4 lines of `lipi-lid` in JS & Python (`await Lipi.load()` -> `detector.detect(...)`) and end card with `https://lipi-7h0.pages.dev` and `github.com/A35-777/lipi`.

---

## Key Differentiators & Technical Highlights

1. **45x smaller than IndicLID-FTR** (`5.91 MB` compressed vs `269.35 MB`) while achieving **+25.1 pp higher accuracy** on Romanized + English text (`95.51%` vs `70.44%`).
2. **Runs in the browser without WebGPU or WASM runtimes** — pure TypedArray math over gzipped `int8` weights (`154 ms` Python cold load, `~218 ms` browser load).
3. **Balanced multi-scale FNV-1a tokenization** preserves whole-word cues alongside 2–5 char subwords so long sentences don't drown out short function-word signals like Tamil `"naan ... ku"` or Hindi `"kya rahe ho"`.
4. **Transparent uncertainty & code-mix reporting** — distinguishes `romanized`, `native`, `mixed`, and `uncertain` instead of forcing overconfident guesses.

---

## Launch Announcement Post (Social / Community)

> Just open-sourced **Lipi** (`MIT`): a **5.9 MB** offline language ID model built specifically for romanized Indian languages — Hinglish, Tanglish, Banglish, Roman Urdu & 18+ others — plus native scripts and English.
>
> - **95.5%** accuracy on Romanized+English (vs **70.4%** IndicLID-FTR at 269 MB)
> - **2.1 ms** average CPU inference (zero-dep Browser/Node JS & Python SDKs)
> - **100% offline** live playground: https://lipi-7h0.pages.dev
> - Code & reproducible benchmarks: https://github.com/A35-777/lipi
