# lipi-lid (Python SDK)

Tiny, offline, privacy-first language identification and code-mixing span detection for Romanized Indian languages (Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu, Romi Konkani, Maithili), native Indic scripts (22 Scheduled Indian languages), and English.

Runs **100% offline** on CPU using **NumPy only** (`9.55 MiB` / `10.01 MB` `int8`-quantized bundle).

## Installation

```bash
pip install lipi-lid
```

Requires Python `>= 3.9` and `numpy>=1.23.0` (`lipi-lid` `2.0.1`, bundled with `Lipi Next v2.0.0` weights).

## Quick Start

```python
from lipi import Lipi

detector = Lipi.load()  # Loads bundled Lipi Next v2.0.0 (lipi-next-v2.bin.gz)

res = detector.detect("kal tum kya kar rahe ho?")
print(res.language, res.writing_style, res.confidence)
# -> hi romanized 0.9999
print(res.to_dict())
```

### Detailed Code-Mixing & Word-Span Detection (`v2.0.0`)

```python
detailed = detector.detect_detailed("yaar that meeting was so boring")
print(detailed.language, detailed.is_code_mixed, detailed.languages_detected)
# -> hi True ['hi', 'en']
print([(seg.text, seg.language) for seg in detailed.segments])
# -> [('yaar', 'hi'), ('that meeting was so boring', 'en')]
```

### Batch Prediction & Custom Weights

```python
results = detector.detect_batch([
    "kal school mein bahut maza aaya",
    "naan school ku poren",
    "ami aaj college jabo na",
])

# Also supports detect_detailed_batch(...) and loading legacy v1 weights:
# detector_v1 = Lipi.load("path/to/lipi-v1.bin.gz")
```

### Command-Line Interface (`lipi` / `python -m lipi`)

```bash
lipi "kal tum kya kar rahe ho?"
lipi --detailed "yaar that meeting was so boring"
echo "naan school ku poren" | python -m lipi --json
```

## Return Fields & Uncertainty Guards

- `DetectionResult`: `language` (`str`), `language_name` (`str`), `writing_style` (`"romanized" | "native" | "mixed" | "english" | "unknown"`), `confidence` (`float`), `code_mixed` (`bool`), `is_uncertain` (`bool`), `is_ambiguous` (`bool`), `script` (`str`), `alternatives` (`List[PredictionAlternative]`), `latency_ms` (`float`), `.to_dict()`.
- `DetailedDetectionResult`: includes all `DetectionResult` fields plus `primary_language` (alias of `language`), `is_code_mixed` (alias of `code_mixed`), `languages_detected` (`List[str]`), and `segments` (`List[LanguageSegment]`).
- Use `res.is_uncertain` to abstain on very short/non-linguistic strings (`""`, `"123"`, `"hi"`), and `res.is_ambiguous` to inspect `res.alternatives` on close Indic pairs (`hi`/`ur`, `hi`/`mr`, `bn`/`as`, `ta`/`ml`, `mr`/`kok`, `pa`/`sd`).
- Invalid `model_path` or malformed `.bin.gz` files raise `FileNotFoundError` or `ValueError`; non-string inputs raise `TypeError`.

## Documentation & Links

- PyPI Package: https://pypi.org/project/lipi-lid/
- API Reference: https://github.com/A35-777/lipi/blob/main/docs/api_reference.md
- Python Integration Guide (FastAPI, Flask, Django): https://github.com/A35-777/lipi/blob/main/docs/python_integration.md
- Runnable Examples: https://github.com/A35-777/lipi/tree/main/examples
- AI Assistant & `llms.txt` Docs: https://lipi-7h0.pages.dev/llms.txt
- Hugging Face Model (`A35-777/Lipi_AI`): https://huggingface.co/A35-777/Lipi_AI
- Live Browser Playground: https://lipi-7h0.pages.dev/
- Benchmarks & Methodology (Author-Reported): https://github.com/A35-777/lipi/blob/main/docs/benchmarks.md
- Migration from `v1.0.0`: https://github.com/A35-777/lipi/blob/main/docs/migration.md

## License

MIT
