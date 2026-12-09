# lipi-lid (Python SDK)

Tiny, ultra-fast, privacy-first language identification and code-mixing span detection for romanized Indian languages (Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu, Romi Konkani, Maithili, and 22 Scheduled Indian languages + English).

Runs **100% offline** on CPU using only NumPy (`9.55 MiB` / `10.01 MB` `int8`-quantized FNV-1a models).

## Installation

```bash
pip install lipi-lid
```

## Quick Start

```python
from lipi import Lipi

detector = Lipi.load()  # Loads bundled Lipi Next v2.0.0 (lipi-next-v2.bin.gz)

result = detector.detect("kal tum kya kar rahe ho?")
print(result.language, result.writing_style, result.confidence)
print(result.to_dict())
```

### Detailed Code-Mixing & Word-Span Detection (`v2.0.0`)

```python
detailed = detector.detect_detailed("yaar that meeting was so boring")
print(detailed.language, detailed.code_mixed, detailed.languages_detected)
# -> hi True ['hi', 'en']
print([(seg.text, seg.language) for seg in detailed.segments])
# -> [('yaar', 'hi'), ('that meeting was so boring', 'en')]
```

### Batch Prediction

```python
results = detector.detect_batch([
    "kal school mein bahut maza aaya",
    "naan school ku poren",
    "ami aaj college jabo na",
])
```

## Documentation & Benchmarks

- PyPI Package: https://pypi.org/project/lipi-lid/
- Hugging Face Model (`A35-777/Lipi_AI`): https://huggingface.co/A35-777/Lipi_AI
- Repository & Model Card: https://github.com/A35-777/lipi
- Live Browser Playground: https://lipi-7h0.pages.dev/
- Migration from `v1.0.0`: https://github.com/A35-777/lipi/blob/lipi-next/docs/migration.md

## License

MIT
