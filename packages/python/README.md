# lipi-lid (Python SDK)

Tiny, ultra-fast, privacy-first language identification for romanized Indian languages (Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu, and 22+ Indian languages) plus native scripts and English.

Runs **100% offline** on CPU using only NumPy (`int8`-quantized FNV-1a models).

## Installation

```bash
pip install lipi-lid
```

## Quick Start

```python
from lipi import Lipi

detector = Lipi.load()

result = detector.detect("kal tum kya kar rahe ho?")
print(result.language, result.writing_style, result.confidence)
print(result.to_dict())
```

### Batch Prediction

```python
results = detector.detect_batch([
    "kal school mein bahut maza aaya",
    "naan school ku poren",
    "ami aaj college jabo na",
])
```

## License

MIT
