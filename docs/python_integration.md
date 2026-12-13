# Lipi Python Integration Guide (`lipi-lid`)

Complete integration patterns for Python applications (`>= 3.9`, `numpy>=1.23.0` runtime dependency only).

---

## Installation & Verification

```bash
pip install lipi-lid
lipi --version
lipi --detailed "yaar that meeting was so boring"
```

---

## Singleton Loading & Core Patterns

```python
from lipi import Lipi

# Load once at module/application startup (~9.55 MiB weights from package data)
detector = Lipi.load()

res = detector.detect("kal tum kya kar rahe ho?")
print(res.language, res.writing_style, res.confidence, res.is_uncertain, res.is_ambiguous)

detailed = detector.detect_detailed("आज का meeting बहुत important है")
print(detailed.languages_detected)
print([(seg.text, seg.language, seg.writing_style) for seg in detailed.segments])
```

### Batch Processing

```python
texts = [
    "bhai aaj office nahi jaunga",
    "naan school ku poren",
    "தமிழ் ஒரு செம்மொழி ஆகும்",
    "Please send the invoice before 5 PM.",
]
results = detector.detect_batch(texts, top_k=3)
detailed_results = detector.detect_detailed_batch(texts, top_k=3)
```

---

## Web Frameworks & Production Services

Complete, tested examples live in [`examples/`](../examples/):

| Integration | File | Notes |
| :--- | :--- | :--- |
| FastAPI | [`examples/python_fastapi_app.py`](../examples/python_fastapi_app.py) | Startup singleton, `POST /detect` & `POST /detect/batch`, `HTTPException` validation |
| Flask | [`examples/python_flask_app.py`](../examples/python_flask_app.py) | Blueprint/route pattern, `400` JSON validation |
| Django | [`examples/python_django_view.py`](../examples/python_django_view.py) | Standalone Django view + JSON parsing + CSRF/method guard |
| Batch Processing | [`examples/python_batch_processing.py`](../examples/python_batch_processing.py) | Safe mixed-list validation, throughput stats, JSONL-ready helper |
| Content Routing | [`examples/python_content_routing.py`](../examples/python_content_routing.py) | Abstention on `is_uncertain`, ambiguity review via `alternatives`, queue assignment |
| Code-Mix Spans | [`examples/python_codemix_spans.py`](../examples/python_codemix_spans.py) | Romanized & mixed-script word-span segmentation |

---

## Error Handling & Troubleshooting

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `TypeError: detect() expects a str input` | Passed `None`, `int`, or `bytes` | Coerce/validate inputs with `isinstance(text, str)` before calling `detect()` |
| `TypeError: detect_batch() expects a sequence of strings` | Passed a raw `str` instead of `["..."]` | Wrap single items in a list (`detect_batch([text])` or call `detect(text)`) |
| `FileNotFoundError` on `Lipi.load(path)` | Custom `.bin.gz` path does not exist | Omit `model_path` to load bundled weights (`Lipi.load()`), or fix path |
| `ValueError` on `Lipi.load(path)` | Directory passed, truncated `.bin.gz`, or non-`LIPI` bytes | Verify SHA-256 of weights file and pass a valid `.bin.gz` or `.bin` bundle |
| Unexpected language on `"ok"` / `"hi"` / `"123"` | Short or non-alphabetic input has insufficient context | Check `if res.is_uncertain: ...` and fall back to conversation history or default locale |
| Wrong ambiguity winner (`hi` vs `ur`, `mr` vs `kok`) | Lexical overlap in short Latin inputs | Inspect `if res.is_ambiguous: res.alternatives` to allow top-2 routing or user preference |

See [API Reference](api_reference.md) for all dataclass schemas and [CLI options](api_reference.md#2-python-cli-lipi--python--m-lipi).
