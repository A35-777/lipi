# Lipi AI Integration Guide

Structured reference for AI assistants, automated coding agents, and application engineers integrating **Lipi** (`lipi-lid`).

---

## 1. What Lipi Is

**Lipi** is an MIT-licensed, `9.55 MiB` (`10.01 MB`) offline **language identification (LID) and word-span code-mixing library** for **22 Scheduled Indian Languages + English**.
- **Model release:** **Lipi Next v2.0.0** (`lipi-next-v2.bin.gz`, `int8`-quantized binary format `LIPI`).
- **SDK release:** **`lipi-lid` v2.0.2** on PyPI (Python, `numpy`-only) and npm (TypeScript/JavaScript ESM/CJS/Browser, zero external runtime dependencies).
- **Non-generative classifier:** Lipi identifies languages and code-mixed word spans on CPU in a few milliseconds; it does **not** translate, transliterate, or generate text.

---

## 2. What Problems It Solves

General-purpose LID models (`fastText lid.176`, `GlotLID`) and native-script-only detectors often fail when Indian users write:
1. **Informal Romanized Indic text** (`"kal school mein bahut maza aaya"`, `"naan school ku poren"`, `"ami aaj college jabo na"`), frequently misclassifying Latin characters as English or Indonesian/Malay.
2. **Intra-sentence Indic + English code-mixing** (`"yaar that meeting was so boring"`, `"आज का meeting बहुत important है"`), where downstream pipelines need both sentence-level routing and span-level tags (`"yaar"` -> `hi`, `"that meeting was so boring"` -> `en`).
3. **Edge, privacy-sensitive, or offline inference**, where sending user messages to remote LLM/cloud APIs adds unacceptable latency, cost, or privacy risk.

---

## 3. Supported Language Varieties & Input Types

- **20 Indian languages in both Native Indic scripts AND informal Romanized Latin text + English:**
  `hi` (Hindi), `ta` (Tamil), `bn` (Bengali), `te` (Telugu), `mr` (Marathi), `gu` (Gujarati), `kn` (Kannada), `ml` (Malayalam), `pa` (Punjabi), `ur` (Urdu), `sd` (Sindhi), `as` (Assamese), `ne` (Nepali), `or` (Odia), `sa` (Sanskrit), `mai` (Maithili), `kok` (Konkani), `ks` (Kashmiri), `brx` (Bodo), `mni` (Manipuri), `en` (English).
- **2 native-script-only languages:** `doi` (Dogri, Devanagari) and `sat` (Santali, Ol Chiki).
- **Supported input forms:** single sentences, multi-sentence text, short conversational messages (with `is_uncertain` / `isUncertain` calibrated abstention), native Indic Unicode scripts, Latin-transliterated text, and Devanagari/Indic + English mixed-script strings.

---

## 4. How to Install Lipi

**Python (`>= 3.9`, runtime dep: `numpy>=1.23.0`):**
```bash
pip install lipi-lid
```

**JavaScript / TypeScript (Node.js `>= 18.0.0` or Browser, `0` runtime deps):**
```bash
npm install lipi-lid
```

---

## 5. Loading and Running the Model (Single & Batch)

Load `Lipi` **once** at startup and reuse the instance across requests (~`1–5 ms` per call in Python/Node.js).

### Python
```python
from lipi import Lipi

detector = Lipi.load()  # Reads bundled lipi-next-v2.bin.gz

# Single sentence
res = detector.detect("kal tum kya kar rahe ho?")
# DetectionResult(language='hi', writing_style='romanized', confidence=..., code_mixed=False, ...)

# Code-mixed spans
cm = detector.detect_detailed("yaar that meeting was so boring")
# cm.primary_language -> 'hi', cm.languages_detected -> ['hi', 'en']
# [(s.text, s.language) for s in cm.segments] -> [('yaar', 'hi'), ('that meeting was so boring', 'en')]

# Batch
batch_res = detector.detect_batch(["naan school ku poren", "ami aaj college jabo na"])
```

### JavaScript / TypeScript (Node.js & Browser)
```ts
import { Lipi } from "lipi-lid";

// Node.js auto-resolves bundled weights:
const detector = await Lipi.load();

// Browser requires static asset URL or preloaded bytes:
// const detector = await Lipi.load({ modelPath: "/weights/lipi-next-v2.bin.gz" });

const res = detector.detect("naan school ku poren");
const cm = detector.detectDetailed("yaar that meeting was so boring");
const batch = detector.detectBatch(["kal school mein bahut maza aaya", "Please send the report"]);
```

---

## 6. Handling Mixed-Script & Code-Mixed Text

Use `detect_detailed()` (Python) or `detectDetailed()` (JS) when inputs mix English and Indic words (either all-Latin or native-script + Latin):
- **Mixed-script example (`"आज का meeting बहुत important है"`):**
  - `writing_style` / `writingStyle` is `"mixed"`, `is_code_mixed` / `isCodeMixed` is `true`, `languages_detected` / `languagesDetected` is `["hi", "en"]`.
  - `segments` separates Devanagari tokens (`"आज का"`, `"बहुत"`, `"है"` tagged `"hi"`, `"native"`) from English tokens (`"meeting"`, `"important"` tagged `"en"`, `"english"`).
- **Romanized code-mix (`"yaar that meeting was so boring"`):**
  - `segments` splits `"yaar"` (`"hi"`, `"romanized"`) and `"that meeting was so boring"` (`"en"`, `"english"`).
- **Guard rails:** Check `is_uncertain` (`isUncertain`) before hard-routing 1–3 character inputs, and inspect `is_ambiguous` (`isAmbiguous`) + `alternatives` when close pairs overlap (`hi`/`ur`, `hi`/`mr`, `mr`/`kok`, `bn`/`as`, `ta`/`ml`, `pa`/`sd`).

---

## 7. Application Integration & Error Handling

- **Pre-load singleton:** Initialize `Lipi.load()` at application/worker startup (FastAPI lifespan, Flask module init, Django `AppConfig` / module init, Express startup, Browser worker init), not inside request loops.
- **Expected errors to catch:**
  - Python: `TypeError` for non-string `detect(...)` inputs or non-sequence `detect_batch(...)` inputs; `FileNotFoundError` for missing custom weight paths; `ValueError` for directories or corrupted `.bin.gz` / `LIPI` headers.
  - JavaScript: `TypeError` for non-string `detect(...)` or non-array `detectBatch(...)`; `Error` for failed `fetch()` HTTP responses in browser, missing `modelPath` weights, or corrupted bundles.
- See dedicated references and runnable scripts:
  - [API Reference](api_reference.md)
  - [Python Integration Guide](python_integration.md)
  - [JavaScript Integration Guide](javascript_integration.md)
  - [Use-Case Reference](use_cases.md)
  - [Using LIPI with AI Coding Assistants](using_lipi_with_ai_coding_assistants.md)

---

## 8. When LIPI Is (and Isn't) Appropriate

**Good fit:**
- Routing Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu, Romi Konkani, Maithili, native Indic scripts, and English inputs to language-specific prompts, ASR/TTS voices, translators, or support queues.
- Word-span English vs. Indic segmentation in chatbots, social feeds, and analytics pipelines.
- Privacy-critical or client-side browser classification with small bundle budgets (`9.55 MiB`).

**Not appropriate:**
- Global 100+ non-Indian languages (use `GlotLID` or `fastText lid.176`).
- Generative translation, transliteration into native scripts, or sentiment/intent classification (use an LLM/NLP task model after routing with Lipi).
- Word-by-word disambiguation between **two Romanized Indic languages simultaneously** in one Latin sentence (the span tagger distinguishes Indic vs. English tokens and maps Indic spans to the dominant Indic language).
- Context-free single-word ambiguity resolution on 1–3 character tokens like `"hi"`, `"na"`, or `"in"` (Lipi marks these `is_uncertain` when confidence margin is low).
