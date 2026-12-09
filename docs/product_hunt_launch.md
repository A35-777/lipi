# Lipi Next (v2.0.0) — Product Hunt & Community Launch Kit

> **Status:** Prepared for Maker Review (**DO NOT** submit or post publicly without explicit maker approval).  
> Existing Product Hunt launch `1350019` (`https://www.producthunt.com/posts/lipi-2/edit`) is currently `scheduled` for `2026-12-09`; staging gallery assets and preparing Next edits for maker confirmation.

---

## 1. Product Hunt Listing Metadata (`v2.0.0`)

- **Product Name:** `Lipi` (`Lipi Next v2.0.0`)
- **Launch / Demo URL:** `https://lipi-7h0.pages.dev/`
- **GitHub Repository:** `https://github.com/A35-777/lipi`
- **Hugging Face Model:** `https://huggingface.co/A35-777/Lipi_AI`
- **PyPI Package:** `https://pypi.org/project/lipi-lid/`
- **npm Package:** `https://www.npmjs.com/package/lipi-lid`
- **Tagline (54 / 60 chars):**
  `9.5 MiB offline language & code-mix ID for Indian text`
- **Pricing:** Free & Open Source (`MIT`)
- **Open Source:** `true` · **Solo Maker:** `true`
- **Topics:** `Developer Tools`, `Open Source`, `Artificial Intelligence`, `GitHub`
- **Categories:** `Predictive AI`, `LLM Developer Tools`

### Short Description (439 / 500 chars)

> Lipi Next (v2.0.0) is a 9.55 MiB (10.01 MB) MIT-licensed offline language identification & word-span code-mixing model for 22 Indian languages + English (Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu, Romi Konkani, Maithili & native scripts). It achieves 89.43% Strict External OOD (+16.38 pp over v1.0.0), 95.44% unseen Dakshina Code-Mix accuracy, and 96.50% CodeMixBench Span-F1 in 2.77 ms on CPU with zero dependencies.

### Maker's First Comment (`commentBody`)

<p>Hey Product Hunt! I'm Arin, and today I'm sharing <strong>Lipi Next (v2.0.0)</strong> — a major accuracy and code-mixing upgrade to our tiny, privacy-first language detector built for India's real-world multilingual writing.</p>
<p><strong>What changed in v2.0.0 (and what we fixed after auditing upstream datasets):</strong></p>
<ul>
<li><strong>Strict External OOD (+16.38 pp):</strong> Built a true Zero-Exposure External OOD benchmark across 9 unseen datasets (3,981 samples). Lipi Next jumps from <strong>73.05% → 89.43%</strong> (vs. 53.96% for IndicLID-FTR and 29.92% for GlotLID-v4-small).</li>
<li><strong>Word-Span Code-Mixing Detection (<code>detectDetailed</code>):</strong> Added a 111.5 KiB contextual word/span tagger returning <code>languagesDetected</code> and word-level segments (e.g. <code>"yaar that meeting was so boring"</code> → <code>["yaar": hi, "that meeting was so boring": en]</code>), achieving <strong>96.50% Macro Span-F1</strong> on CodeMixBench and jumping unseen Dakshina Code-Mix sentence accuracy from <strong>76.90% → 95.44%</strong>.</li>
<li><strong>Upstream Dataset Audits &amp; Repairs:</strong> Discovered 19.3% Marathi markers inside IndicCorpV2 Konkani (<code>gom.txt</code>) and ~24.9% pure-English misannotations in Bhasha-Abhijnaanam Maithili — lifting Romanized Konkani F1 (<strong>63.87% → 84.35%</strong>) and Maithili F1 (<strong>50.88% → 70.89%</strong>).</li>
<li><strong>Dual-Bag SubwordMLP + 262k Wide-Linear:</strong> Decouples whole-word/bigram lexical cues from boundary subwords in <strong>9.55 MiB</strong> compressed (<strong>2.77 ms</strong> avg CPU latency, zero external runtime deps in Python or Browser/Node JS).</li>
</ul>
<p>Try Lipi Next side-by-side against v1.0.0 — 100% locally in your browser tab — at <a href="https://lipi-7h0.pages.dev/" target="_blank" rel="nofollow noopener noreferrer">https://lipi-7h0.pages.dev/</a> or inspect the architecture, corpus audit notes, and reproducible benchmarks on <a href="https://github.com/A35-777/lipi" target="_blank" rel="nofollow noopener noreferrer">GitHub</a>.</p>

---

## 2. Visual Assets (`docs/launch_assets/`)

| Slot | File | Recommended Caption |
| :--- | :--- | :--- |
| Thumbnail (`240x240`) | `docs/launch_assets/thumbnail_240x240.png` | Lipi monogram mark (`लिपि` / Lipi) |
| Gallery 1 | `docs/launch_assets/gallery_1_hero_next.png` | Lipi Next (v2.0.0): Understand Every Way India Writes — 9.55 MiB offline & word-span code-mix ID |
| Gallery 2 | `docs/launch_assets/gallery_2_benchmarks_next.png` | Lipi Next vs v1.0.0 vs IndicLID, GlotLID & fastText on Strict External OOD, Short Messages & Dakshina Code-Mix |
| Gallery 3 | `docs/launch_assets/gallery_3_sdks_next.png` | Zero-dependency Python & JS/TS SDKs (`lipi-lid` v2.0.0) with `detect_detailed()` word spans |
| Gallery 4 | `docs/launch_assets/gallery_4_architecture_next.png` | Dual-Bag SubwordMLP + 262k Wide-Linear + 111.5 KiB Contextual Span Tagger (`2.77 ms` CPU) |

---

## 3. 45-Second Demo Video / GIF Script (`v2.0.0`)

1. **0:00–0:08 (Problem):** Show `"yaar that meeting was so boring"` and `"naan school ku poren"`. Most detectors either guess English or struggle on unseen Romanized + code-mixed text.
2. **0:08–0:20 (Live Browser Code-Mix + v1 Comparison):** Open `https://lipi-7h0.pages.dev/`. Show default `"yaar that meeting was so boring"` rendering **Hindi (`hi`)**, `Code-Mixed`, `Detected: hi + en`, and colored word-span chips (`yaar [hi]`, `that meeting was so boring [en]`). Toggle **Compare v1 vs Next** on `"Hanv dispott'to batmi-potr vachunk khub passand kortam"` (`Romi Konkani`: v2.0.0 `94.9%` vs v1.0.0 `50.7%`).
3. **0:20–0:32 (Strict OOD & Code-Mix Benchmarks):** Scroll to the **v1 vs Next** and **Competitor** tables: **89.43%** Strict External OOD (+16.38 pp over v1, vs **53.96%** IndicLID-FTR, **29.92%** GlotLID-v4-small) and **95.44%** unseen Dakshina Code-Mix (**96.50%** Span-F1).
4. **0:32–0:45 (Developer Integration):** Switch between Python (`detector.detect_detailed(...)`) and Browser JS snippets (`9.55 MiB`, MIT) and finish on `https://lipi-7h0.pages.dev/` and `github.com/A35-777/lipi`.

---

## 4. Community Launch Drafts (For Review — DO NOT Auto-Post)

### A. Show HN

**Title:**
`Show HN: Lipi Next (v2.0.0) – 9.55 MiB offline language & code-mix span ID for Indic text`

**Body:**
Hi HN,

I open-sourced **Lipi Next (v2.0.0)** (MIT), a `9.55 MiB` (`10.01 MB`) CPU/browser language identification and word-span code-mixing model for 22 Indian languages + English written in Latin script (`Hinglish`, `Tanglish`, `Banglish`, `Roman Urdu`, `Romi Konkani`, `Maithili`), native Indic scripts, and mixed chat.

Live browser playground (runs 100% client-side, includes a `v1.0.0` vs `v2.0.0` live comparator): https://lipi-7h0.pages.dev/  
Repo, audits & benchmarks: https://github.com/A35-777/lipi

Why build another LID model? General models (`fastText`, `GlotLID`) and even 270 MB Indic models collapse on real-world romanized chat, unseen domains, and code-mixing (`"yaar that meeting was so boring"`). While building `v2.0.0`, I also discovered two major upstream dataset bugs worth sharing:
- `IndicCorpV2` Konkani (`gom.txt`) contained `19.3%` Marathi marker rows (`323 / 400` in our sampled OOD split), explaining why `v1.0.0` confused Marathi and Konkani. Replacing it with clean MIT Konkani books lifted Romanized Konkani F1 from `63.87%` to `84.35%` and Native Bhasha F1 to `98.83%`.
- `Bhasha-Abhijnaanam` Maithili (`mai`) contained `24.9%` (`109 / 438`) pure-English strings inside its romanized column; cleaning those lifted `mai` F1 from `50.88%` to `70.89%`.

Architecture highlights (zero external runtime deps in JS/TS, NumPy-only in Python):
1. Unicode NFC + script router (`Devanagari 131k×9`, `Bengali 16k×3`, `Arabic 16k×3` `int8` dual specialists).
2. Latin Dual-Bag `SubwordMLP` (`49,152` word/bigram buckets + `65,536` boundary `2..5`-gram buckets) + `262,144`-bucket Wide-Linear model with length-adaptive blending (`2.77 ms` avg CPU latency, `ECE = 0.0063`).
3. A `111.5 KiB` contextual word/span tagger (`detect_detailed()` / `detectDetailed()`) separating Indic vs. English spans (`96.50%` Macro Span-F1 on `CodeMixBench`) and lifting unseen Dakshina code-mixed sentence accuracy from `76.90%` -> `95.44%`.

On our Strict Zero-Exposure External OOD suite (9 completely unseen corpora, `n = 3,981`), Lipi Next scores `89.43%` vs `73.05%` (`v1.0.0`), `62.30%` (custom 287 MiB fastText baseline), `53.96%` (`IndicLID-FTR`), and `29.92%` (`GlotLID-v4-small`). On 1–4 word snippets it improves to `77.36%` (`85.13%` selective accuracy when `!is_uncertain`) — short single-word ambiguities (`"seri"`, `"na"`) are still an open challenge and documented honestly in the benchmarks.

Would love feedback on edge-case sentences, browser latency on your device, or tricky code-mix inputs!

---

### B. `r/developersIndia`

**Title:**
`Built Lipi Next (v2.0.0): a 9.55 MiB offline & browser model for Hinglish, Tanglish, Banglish & code-mixed text (MIT)`

**Body:**
Hey folks — sharing **Lipi Next (v2.0.0)**, an open-source (`MIT`), zero-dependency language detector built specifically for how people in India actually type across chat, support tickets, and voice transcripts.

Try it directly in your browser (downloads the 9.55 MiB weight file locally once; zero API calls): https://lipi-7h0.pages.dev/  
GitHub & benchmarks: https://github.com/A35-777/lipi

**What it handles out of the box:**
- Romanized Indian languages (`Hinglish`, `Tanglish`, `Banglish`, `Tenglish`, `Roman Urdu`, `Romi Konkani`, `Roman Marathi`, `Roman Maithili`, etc.), 22 Scheduled native scripts, and English.
- **New `detectDetailed()` word-span detection:** Feed `"yaar that meeting was so boring"` -> returns `primary: "hi"`, `codeMixed: true`, `languagesDetected: ["hi", "en"]`, and `segments: [["yaar", "hi"], ["that meeting was so boring", "en"]]` (`96.50%` Span-F1 on CodeMixBench).
- **Fixes real-world generalization:** Across 9 unseen external OOD datasets (`n = 3,981`), accuracy went from `73.05%` (`v1.0.0`) -> **`89.43%`** (`v2.0.0`), beating 270+ MB models (`IndicLID-FTR` at `53.96%`) while staying under `10 MB` and ~`2.77 ms` CPU latency.
- **No GPU / no PyTorch in runtime:** `pip install lipi-lid` (NumPy only) and `npm install lipi-lid` (zero dependencies, Browser ESM + Node CJS/ESM + `.d.ts`). *(Publishing updated `v2.0.0` packages alongside the release.)*

Happy to hear test cases where it gets confused — especially short 1–3 word chats or regional slang!

---

### C. `r/LanguageTechnology`

**Title:**
`Lipi Next (v2.0.0): Dual-Bag FNV-1a + Contextual Span Tagging in 9.55 MiB for Romanized & Code-Mixed Indic LID (plus IndicCorpV2/Bhasha corpus audit findings)`

**Body:**
We just released **Lipi Next (v2.0.0)** (`MIT`), a lightweight `int8`-quantized language identification and word-span code-mixing model (`9.55 MiB` compressed, `17.84M` total params) supporting 22 Scheduled Indian languages + English across native scripts and Romanized orthographies.

**Key architectural & data findings:**
1. **Upstream Benchmark & Corpus Contamination Audits:**
   - Auditing `IndicCorpV2` Konkani (`gom.txt`) revealed ~`19.3%` Marathi function-word markers (`323 / 400` in our sampled native OOD split predicted Marathi instead of Konkani). Replacing `gom.txt` with clean MIT Devanagari Konkani literature lifted Romanized `kok` F1 from `63.87%` -> `84.35%` and Native Bhasha `kok` F1 to `98.83%`.
   - Auditing `Bhasha-Abhijnaanam` Maithili (`mai`) uncovered `109 / 438` (`24.9%`) pure-English sentences stored as Maithili romanizations; removing misannotations and adding clean Maithili corpora raised `mai` F1 from `50.88%` -> `70.89%`.
2. **Dual-Bag SubwordMLP + 262k Wide Linear:** Separating whole-word/bigram hashing (`49,152 × 48`) from boundary character `2..5`-grams (`65,536 × 64`) with length-adaptive ensembling prevents long words from drowning out short closed-class Romanized cues (`naan ... ku`, `kya rahe ho`), pushing **Strict Zero-Exposure External OOD** accuracy across 9 unseen datasets (`n = 3,981`) from `73.05%` (`v1.0.0`) -> **`89.43%`** (`v2.0.0`), vs. `62.30%` custom fastText (`287 MiB`), `53.96%` `IndicLID-FTR` (`269 MiB`), and `29.92%` `GlotLID-v4-small` (`33.7 MiB`).
3. **Contextual Word-Span Tagger (`111.5 KiB` `int8`):** Token + `±1` context FNV-1a features trained on CodeMixBench + Dakshina achieve **`96.50%` Macro Span-F1** (`11,790` tokens) and eliminate English dominance on code-mixed sentences (**`76.90%` -> `95.44%`** on unseen Dakshina CodeMix).

- Interactive demo & v1-vs-Next comparator: https://lipi-7h0.pages.dev/
- Reproducible eval suite & dataset audit notes: https://github.com/A35-777/lipi

---

### D. `dev.to` Article Draft

**Title:** `How We Lifted Romanized Indic OOD Accuracy by +16.4% and Added Word-Span Code-Mix Detection in 9.55 MiB (Lipi Next v2.0.0)`  
**Tags:** `nlp`, `opensource`, `machinelearning`, `javascript`

**Article Outline & Draft:**
1. **The Problem with "Latin Script = English":** Why global LID systems break on Hinglish, Tanglish, Banglish, and mixed sentences like `"yaar that meeting was so boring"`.
2. **Finding Hidden Upstream Data Bugs (Konkani & Maithili):** Concrete audit metrics from `IndicCorpV2` `gom.txt` (`19.3%` Marathi markers) and `Bhasha-Abhijnaanam` `mai` (`24.9%` English strings), and why blindly training on huge scraped corpora hurts low-resource classes.
3. **Architecture of Lipi Next (`v2.0.0`):** Script router + Dual-Bag SubwordMLP + 262k Wide Linear + `111.5 KiB` contextual token span tagger (`int8` quantized inside `lipi-next-v2.bin.gz`).
4. **Honest Benchmark Results Across 4 Suites:** Full tables comparing `Lipi Next v2.0.0` (`9.55 MiB`), `Lipi v1.0.0` (`5.91 MiB`), `IndicLID`, `GlotLID-v4-small`, and `fastText` across Strict Zero-Exposure OOD (`89.43%`), Short `<=4w` (`77.36%` / `85.13%` selective), Dakshina Code-Mix (`95.44%`), and CodeMixBench Span-F1 (`96.50%`), plus candid limitations on `<=4` word ambiguity and two-Indic-language Latin switching.
5. **Running Offline in Browser, Node.js & Python (`lipi-lid` v2.0.0):** Minimal snippets for `detect()` and `detectDetailed()` plus link to `https://lipi-7h0.pages.dev/` and `https://github.com/A35-777/lipi`.
