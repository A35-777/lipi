# Lipi API Reference (`lipi-lid` v2.0.2)

Complete reference for the **Python (`lipi`)** and **JavaScript / TypeScript (`lipi-lid`)** SDKs and the **`lipi` CLI**, backed by the **Lipi Next v2.0.0** offline weights (`lipi-next-v2.bin.gz`, `9.55 MiB` compressed) and backward-compatible with legacy `lipi-v1.bin.gz` weights.

---

## 1. Python SDK (`lipi-lid` >= 2.0.2)

Requires Python `>= 3.9` and `numpy>=1.23.0`.

### Exports (`lipi.__all__`)
- `Lipi`
- `DetectionResult`
- `DetailedDetectionResult`
- `LanguageSegment`
- `PredictionAlternative`
- `LANGUAGE_NAMES` (`Dict[str, str]`)
- `__version__` (`"2.0.2"`)

### Loading the Detector
```python
from lipi import Lipi

# Load bundled Lipi Next v2.0.0 weights (recommended)
detector = Lipi.load()

# Or load a custom / legacy bundle explicitly
detector = Lipi.load("path/to/lipi-v1.bin.gz")
```

- `Lipi.supported_languages() -> Dict[str, str]` — returns a dictionary mapping the 23 supported language codes (`"hi"`..`"sat"`) to English names without requiring weights to be loaded first.
- `Lipi.load(model_path: Optional[Union[str, Path]] = None) -> Lipi`
  - **Raises `FileNotFoundError`** if an explicit `model_path` does not exist.
  - **Raises `ValueError`** if `model_path` is a directory, gzip decompression fails, or the `LIPI` binary header/metadata JSON is invalid or corrupted.

### Inference Methods
- `detector.detect(text: str, top_k: int = 3) -> DetectionResult`
  - Fast sentence-level detection. Runs the Dual-Bag SubwordMLP + 262k Wide-Linear + Span-Guided Matrix Filter (for Latin/mixed text) or script routing + native specialist (for Indic scripts).
  - **Raises `TypeError`** if `text` is not a `str`.
- `detector.detect_detailed(text: str, top_k: int = 3) -> DetailedDetectionResult`
  - Runs `detect()` plus contiguous word/span segmentation (`segments` and `languages_detected`).
  - **Raises `TypeError`** if `text` is not a `str`.
- `detector.detect_batch(texts: Sequence[str], top_k: int = 3) -> List[DetectionResult]`
  - Classifies a list/tuple/sequence of strings sequentially without re-loading weights.
  - **Raises `TypeError`** if `texts` is a raw `str`/`bytes` or not a sequence, or if any item is not a `str`.
- `detector.detect_detailed_batch(texts: Sequence[str], top_k: int = 3) -> List[DetailedDetectionResult]`
  - Batch variant of `detect_detailed()`. Same `TypeError` guards as `detect_batch()`.

### Python Return Objects
All dataclasses are immutable (`frozen=True`). `DetectionResult` and `DetailedDetectionResult` provide `.to_dict() -> dict` for JSON serialization.

| Class | Field | Type | Notes |
| :--- | :--- | :--- | :--- |
| `PredictionAlternative` | `language` | `str` | ISO 639 code (e.g. `"hi"`, `"ta"`, `"kok"`, `"en"`) |
| | `language_name` | `str` | Human-readable English name (e.g. `"Hindi"`) |
| | `confidence` | `float` | Calibrated probability `[0.0, 1.0]` |
| `LanguageSegment` | `text` | `str` | Contiguous token span from the input string |
| | `language` | `str` | ISO 639 code, `"uncertain"`, or `"other"` |
| | `language_name` | `str` | Display label |
| | `writing_style` | `str` | `"romanized"`, `"native"`, `"english"`, `"uncertain"`, or `"other"` |
| | `confidence` | `float` | Span confidence `[0.0, 1.0]` |
| | `is_uncertain` | `bool` | `True` for single-char or low-margin Latin tokens |
| `DetectionResult` | `language` | `str` | Predicted primary language or `"unknown"` |
| | `language_name` | `str` | Display name (e.g. `"Hindi"`, `"Unknown"`) |
| | `writing_style` | `str` | `"romanized"`, `"native"`, `"mixed"`, `"english"`, or `"unknown"` |
| | `confidence` | `float` | Primary calibrated confidence `[0.0, 1.0]` |
| | `code_mixed` | `bool` | `True` when input mixes Indic + English or multiple scripts |
| | `is_uncertain` | `bool` | `True` on empty, punctuation-only, or low-confidence short inputs |
| | `is_ambiguous` | `bool` | `True` when top-2 classes form a close pair (e.g. `hi`/`ur`, `bn`/`as`) with a narrow margin |
| | `script` | `str` | Dominant script (`"Latin"`, `"Devanagari"`, `"Tamil"`, `"Unknown"`, etc.) |
| | `alternatives` | `List[PredictionAlternative]` | Top-`k` ranked candidate predictions |
| | `latency_ms` | `float` | Per-call CPU inference time in milliseconds |
| `DetailedDetectionResult` | *(all `DetectionResult` fields)* | — | Plus aliases and span fields below |
| | `primary_language` | `str` | Alias of `language` |
| | `is_code_mixed` | `bool` | Alias of `code_mixed` |
| | `languages_detected` | `List[str]` | Ordered unique languages present in `segments` (excluding `"other"`/`"uncertain"`) |
| | `segments` | `List[LanguageSegment]` | Merged contiguous word/span tags |

---

## 2. Python CLI (`lipi` / `python -m lipi`)

```bash
lipi "kal tum kya kar rahe ho?"
lipi --detailed "yaar that meeting was so boring"
lipi --detailed --json --top-k 5 "आज का meeting बहुत important है"
echo "naan school ku poren" | python -m lipi --detailed
lipi --weights path/to/lipi-v1.bin.gz "naan school ku poren"
lipi --version
```

| Flag | Default | Behavior |
| :--- | :--- | :--- |
| `text` (positional, optional) | reads `stdin` if omitted | Text to classify |
| `-d`, `--detailed` | `False` | Calls `detect_detailed()` and shows segments / detailed fields |
| `-j`, `--json` | `False` | Emits JSON instead of human-readable text |
| `-k`, `--top-k` | `3` | Maximum ranked alternatives |
| `--weights` | bundled v2 | Optional `.bin.gz` weights path (exits with code `2` on invalid file) |
| `-V`, `--version` | — | Prints `lipi-lid 2.0.2` |

---

## 3. JavaScript / TypeScript SDK (`lipi-lid` >= 2.0.2)

Supports Node.js `>= 18.0.0` (both ESM `import` and CommonJS `require`) and modern browsers with zero runtime dependencies.

### Exports
- Class: `Lipi`
- Constant: `LANGUAGE_NAMES` (`Record<string, string>`)
- Types: `WritingStyle`, `PredictionAlternative`, `LanguageSegment`, `DetectionResult`, `DetailedDetectionResult`, `LoadOptions`

### Loading the Detector
```ts
import { Lipi } from "lipi-lid";

// Node.js (auto-discovers bundled weights/lipi-next-v2.bin.gz via ESM or CJS)
const detector = await Lipi.load();

// Node.js custom path (options object or string path)
const legacy = await Lipi.load({ modelPath: "./lipi-v1.bin.gz" });
const legacyFromStr = await Lipi.load("./lipi-v1.bin.gz");

// Browser (serve weights/lipi-next-v2.bin.gz as a static asset)
const browserDetector = await Lipi.load({ modelPath: "/weights/lipi-next-v2.bin.gz" });

// Any environment with preloaded bytes
const fromBytes = await Lipi.load({ modelBytes: uint8ArrayOrArrayBuffer });

// Inspect all 23 supported languages
const langs = Lipi.supportedLanguages();
```

> **Note:** As of `2.0.2`, `Lipi.load()` accepts either a `LoadOptions` object (`{ modelPath?, modelBytes? }`) or a `string` path/URL (`<= 2.0.1` required `{ modelPath }`). Passing a browser path requires serving the `.bin.gz` asset over HTTP/HTTPS.

### Inference Methods
- `detector.detect(text: string, topK = 3): DetectionResult` — throws `TypeError` if `typeof text !== "string"`.
- `detector.detectDetailed(text: string, topK = 3): DetailedDetectionResult` — throws `TypeError` if `typeof text !== "string"`.
- `detector.detectBatch(texts: string[], topK = 3): DetectionResult[]` — throws `TypeError` if `!Array.isArray(texts)`.
- `detector.detectDetailedBatch(texts: string[], topK = 3): DetailedDetectionResult[]` — throws `TypeError` if `!Array.isArray(texts)`.

### JavaScript Return Field Mapping (`camelCase`)
| Python (`snake_case`) | JavaScript / TypeScript (`camelCase`) |
| :--- | :--- |
| `language_name` | `languageName` |
| `writing_style` | `writingStyle` |
| `code_mixed` | `codeMixed` |
| `is_uncertain` | `isUncertain` |
| `is_ambiguous` | `isAmbiguous` |
| `latency_ms` | `latencyMs` |
| `primary_language` | `primaryLanguage` |
| `is_code_mixed` | `isCodeMixed` |
| `languages_detected` | `languagesDetected` |

---

## 4. Writing Styles & Special Labels
- `writing_style` / `writingStyle` values on `DetectionResult`: `"romanized"`, `"native"`, `"mixed"`, `"english"`, or `"unknown"`.
- Segment-level `writing_style` / `writingStyle` can also be `"uncertain"` (short/ambiguous Latin token) or `"other"` (punctuation, numbers, URLs, `@mentions`).
- `bundle_format` / `bundleFormat`: `"lipi-next-v2"` for Lipi Next weights or `"lipi-v1"` for archived v1.0.0 weights.
