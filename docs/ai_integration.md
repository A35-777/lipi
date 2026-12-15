# Lipi AI Integration Reference (`lipi-lid` v2.0.2)

Machine- and human-readable integration guide for coding assistants, agent pipelines, and backend/frontend engineers embedding **Lipi** (`lipi-lid`).

> For the extended guide with detailed framework notes, see also [ai_integration_guide.md](ai_integration_guide.md) and [`../llms-full.txt`](../llms-full.txt).

---

## 1. Verified Identity & Capabilities
- **Packages:** `lipi-lid` on [PyPI](https://pypi.org/project/lipi-lid/) (`>=3.9`, `numpy>=1.23.0` only + `lipi` CLI) and [npm](https://www.npmjs.com/package/lipi-lid) (Node `>=18` ESM/CJS & Browser, `0` runtime deps).
- **Model Bundle:** `Lipi Next v2.0.0` (`lipi-next-v2.bin.gz`, `9.55 MiB` / `10.01 MB` compressed, `13,430,879` packed `int8` parameters).
- **Scope:** 22 Scheduled Indian Languages + English across native Indic scripts, informal Romanized writing (Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu, Romi Konkani, Maithili), and Intra-Sentence Indic + English code-mixing. Not a global 200+ language detector or generative translator/transliterator.

---

## 2. Exact Public API Recipes

### Python
```python
from lipi import Lipi

languages = Lipi.supported_languages()  # 23 ISO codes -> names (no weight load needed)
detector = Lipi.load()                  # Load bundled Lipi Next v2.0.0 once at startup

res = detector.detect("kal tum kya kar rahe ho?")
detailed = detector.detect_detailed("आज का meeting बहुत important है")
batch = detector.detect_batch(["naan school ku poren", "ami aaj college jabo na"])
```

### JavaScript / TypeScript
```ts
import { Lipi, LANGUAGE_NAMES } from "lipi-lid";

const languages = Lipi.supportedLanguages();
const detector = await Lipi.load(); // In browser: await Lipi.load("/weights/lipi-next-v2.bin.gz") or { modelPath }

const res = detector.detect("naan school ku poren");
const detailed = detector.detectDetailed("yaar that meeting was so boring");
const batch = detector.detectBatch(["kal tum kya kar rahe ho?", "Please send the report"]);
```

---

## 3. Input Edge Cases & Guardrails
- **Non-linguistic inputs:** URLs (`https://...`), `@mentions`, bare emails, punctuation, and pure Indic/Latin numerals (`१२३४५`, `2026!!!`) are filtered from classification and produce `language="unknown"`, `is_uncertain=True` (with `"other"` segments in detailed mode).
- **Mixed scripts:** Native Indic + Latin inputs (`"आज का meeting बहुत important है"`, `"hi தமிழ்"`) return `writing_style="mixed"`, `code_mixed=True`, and separated native/English segments.
- **Ambiguity & short tokens:** Inspect `is_uncertain` / `isUncertain` for 1–3 char tokens and `is_ambiguous` / `isAmbiguous` + `alternatives` when close Indic pairs overlap (`hi`/`ur`, `hi`/`mr`, `mr`/`kok`, `bn`/`as`, `ta`/`ml`, `pa`/`sd`).

---

## 4. Related Docs & Runnable Examples
- [API Reference](api_reference.md)
- [Python Integration Guide](python_integration.md) · [`../examples/python_fastapi_app.py`](../examples/python_fastapi_app.py) · [`../examples/python_flask_app.py`](../examples/python_flask_app.py) · [`../examples/python_django_view.py`](../examples/python_django_view.py) · [`../examples/python_backend_pipeline.py`](../examples/python_backend_pipeline.py)
- [JavaScript Integration Guide](javascript_integration.md) · [`../examples/node_express_app.mjs`](../examples/node_express_app.mjs) · [`../examples/browser_integration.html`](../examples/browser_integration.html)
- [Use-Case Reference & Limitations](use_cases.md)
- [Using LIPI with AI Coding Assistants](using_lipi_with_ai_coding_assistants.md)
