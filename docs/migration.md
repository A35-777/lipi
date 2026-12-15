# Migrating from Lipi `v1.0.0` to Lipi Next (`v2.0.0`)

`lipi-lid` `2.0.2` (using `Lipi Next v2.0.0` weights, `9.55 MiB` compressed) is **backward-compatible** with existing `detect()` / `detect_batch()` calls while adding a Python CLI, `Lipi.supported_languages()` / `Lipi.supportedLanguages()`, stricter bundle/Unicode/URL validation, and structured span-level code-mixing via `detect_detailed()` (Python) and `detectDetailed()` (JavaScript/TypeScript).

## 1. Existing `detect()` Calls Continue Working Unchanged

Both Python and JavaScript retain the exact `detect()` return fields (`language`, `language_name`/`languageName`, `writing_style`/`writingStyle`, `confidence`, `code_mixed`/`codeMixed`, `is_uncertain`/`isUncertain`, `is_ambiguous`/`isAmbiguous`, `script`, `alternatives`, `latency_ms`/`latencyMs`).

Under the hood, `detect()` now runs the `v2.0.0` Dual-Bag + 262k Linear ensemble and applies Span-Guided Matrix Filtering when English and Indic words mix, improving Dakshina Code-Mixed accuracy from `76.90%` to `95.44%`.

## 2. New Span-Level Code-Mixing API

### Python
```python
from lipi import Lipi

detector = Lipi.load()
res = detector.detect_detailed("yaar that meeting was so boring")

print(res.primary_language)      # "en" or "hi" depending on matrix share
print(res.is_code_mixed)         # True
print(res.languages_detected)    # ["hi", "en"] (or ["en", "hi"])
for seg in res.segments:
    print(seg.text, "->", seg.language, seg.confidence)
```

### JavaScript / TypeScript
```ts
import { Lipi } from "lipi-lid";

const detector = await Lipi.load();
const res = detector.detectDetailed("yaar that meeting was so boring");

console.log(res.primaryLanguage, res.isCodeMixed, res.languagesDetected);
console.log(res.segments);
```

## 3. Loading Legacy `v1.0.0` Weights (If Needed)

The `v2.0.0` runtime natively reads both `"lipi-next-v2"` and `"lipi-v1"` bundle headers:

```python
detector_v1 = Lipi.load("path/to/lipi-v1.bin.gz")
```

```ts
const detectorV1 = await Lipi.load({ modelPath: "./lipi-v1.bin.gz" });
```
