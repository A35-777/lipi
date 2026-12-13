# Lipi Use-Case Reference, Capabilities & Limitations

Practical guide to where **Lipi** (`lipi-lid` v2.0.1 / Lipi Next v2.0.0) fits cleanly in production architectures, and where you should combine or replace it with other tools.

---

## Recommended Production Use Cases

### 1. Multilingual LLM & Chatbot Pre-Routing
Before sending messages to an expensive or specialized model (e.g., an Indic-tuned local model via Ollama or a cloud API), run `detector.detect(user_text)` (~2–3 ms CPU) to attach:
- Language + writing style hints (`language: "hi"`, `writing_style: "romanized"`, `code_mixed: true`)
- Uncertainty abstention (`if res.is_uncertain: ask user or keep previous session locale`)
- Top-2 close-pair candidates (`if res.is_ambiguous: res.alternatives`)

See [Ollama Compatibility Guide](ollama_compatibility.md) and [`examples/python_content_routing.py`](../examples/python_content_routing.py).

### 2. Customer Support & Ticket Triage
Classify Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu, native Indic scripts, and English support tickets offline without sending PII to external cloud classification APIs. Route confident Indic tickets to regional support queues and hold `is_uncertain` tickets for general triage.

### 3. Code-Mixed Word/Span Analysis (`detect_detailed` / `detectDetailed`)
For NLP pipelines that normalize, mask, or selectively translate code-mixed text (`"yaar that meeting was so boring"` or `"आज का meeting बहुत important है"`), use `detect_detailed()` to obtain contiguous word/span boundaries distinguishing English runs from Indic runs.

### 4. Client-Side Privacy-First Browser Filtering
Load `lipi-next-v2.bin.gz` (`9.55 MiB`) directly inside browser tabs or Web Workers so user drafts, form feedback, or chat inputs are classified 100% locally with zero server round-trips.

### 5. Offline Dataset Curation & Pre-Filtering
Filter large scraped text collections with `detect_batch()` on CPU to flag language tags, mixed-script rows, or cross-language contamination (as demonstrated in Lipi's own [upstream dataset audits](datasets.md)).

---

## Capabilities Summary

- **22 Scheduled Indian Languages + English** (`23` native Indic/Latin classes; `21` Romanized + English classes).
- **Author-Reported Accuracy Highlights (`v2.0.0` weights):**
  - `89.43%` across 9 unseen external Romanized + English OOD datasets (`n = 3,981`).
  - `95.44%` unseen Dakshina code-mixed sentence accuracy (`n = 723`).
  - `96.50%` Macro Span-F1 on unseen `CodeMixBench` (`11,790` tokens).
  - `99.31%` on native Indic scripts (`Bhasha Test`, `n = 12,523`).
  - See [Benchmarks & Methodology](benchmarks.md) for full tables and reproduction scripts.

---

## Documented Limitations (Do Not Overpromise)

1. **Not a global 200+ language detector:** Non-Indian European, East Asian, or African languages written in Latin script are forced into the 21 Romanized+English classes unless extended externally. Use `GlotLID` or `fastText lid.176` for global LID.
2. **Short messages (`<= 4` words):** Unconstrained 1–4 word Romanized tokens (`"ok"`, `"hi"`, `"na"`, `"seri"`, `"in"`) carry genuine cross-language ambiguity (`77.36%` overall, `85.13%` selective accuracy when `!is_uncertain`). Always honor `is_uncertain`.
3. **Close Indic pairs & Romanized low-resource overlap:** Hindi/Urdu, Hindi/Marathi, Marathi/Konkani, Punjabi/Sindhi, Bengali/Assamese, and Tamil/Malayalam share extensive vocabulary; inspect `is_ambiguous` + `alternatives` when precision matters. Romanized `mai` (`70.89%` F1) and OOD `ne` (`78.30%` F1) remain harder than high-resource languages.
4. **Two-Indic-language Latin code-mixing:** In pure Latin script, `detect_detailed()` separates Indic tokens vs. English tokens and maps Indic spans to the dominant Indic matrix language rather than running 21-way word-level Indic disambiguation on every word.
5. **Native-primary languages (`doi`, `sat`):** Dogri (`Devanagari`) and Santali (`Ol Chiki`) are supported in native scripts; they are excluded from the Romanized classifier due to insufficient human-romanized evaluation data.
6. **Non-generative classifier:** Lipi cannot translate, transliterate scripts, or extract entities/sentiment.
