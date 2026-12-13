# lipi-lid (JavaScript / TypeScript SDK)

Tiny, offline, privacy-first language identification and code-mixing span detection for Romanized Indian languages (Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu, Romi Konkani, Maithili), native Indic scripts (22 Scheduled Indian languages), and English.

Runs **100% offline** in both **Browser** and **Node.js** (`>= 18.0.0`) with **zero external runtime dependencies** (`lipi-lid` `2.0.1`, bundled `Lipi Next v2.0.0` weights: `9.55 MiB` / `10.01 MB` compressed).

## Installation

```bash
npm install lipi-lid
```

## Quick Start (ESM & TypeScript)

```ts
import { Lipi } from "lipi-lid";

const detector = await Lipi.load(); // In Node.js, loads bundled Lipi Next v2.0.0

const result = detector.detect("kal tum kya kar rahe ho?");
console.log(result.language, result.writingStyle, result.confidence);
// -> "hi", "romanized", 0.9999
```

### CommonJS (Node.js `require`)

```js
const { Lipi } = require("lipi-lid");

async function main() {
  const detector = await Lipi.load();
  console.log(detector.detect("naan school ku poren"));
}
main();
```

### Detailed Code-Mixing & Word-Span Detection (`v2.0.0`)

```ts
const detailed = detector.detectDetailed("yaar that meeting was so boring");
console.log(detailed.language, detailed.isCodeMixed, detailed.languagesDetected);
// -> "hi", true, ["hi", "en"]
console.log(detailed.segments.map((seg) => [seg.text, seg.language]));
// -> [["yaar", "hi"], ["that meeting was so boring", "en"]]
```

### Browser Usage

Serve `node_modules/lipi-lid/weights/lipi-next-v2.bin.gz` as a static asset and pass its URL (or preloaded `Uint8Array`/`ArrayBuffer` via `{ modelBytes }`):

```ts
import { Lipi } from "lipi-lid";

const detector = await Lipi.load({ modelPath: "/weights/lipi-next-v2.bin.gz" });
const result = detector.detectDetailed("ami aaj college jabo na");
```

### Batch Prediction

```ts
const results = detector.detectBatch([
  "kal school mein bahut maza aaya",
  "ami aaj college jabo na",
  "मैं आज स्कूल जा रहा हूँ",
]);

const detailedBatch = detector.detectDetailedBatch([
  "yaar that meeting was so boring",
  "आज का meeting बहुत important है",
]);
```

## Return Fields & Error Handling

- `DetectionResult`: `language`, `languageName`, `writingStyle`, `confidence`, `codeMixed`, `isUncertain`, `isAmbiguous`, `script`, `alternatives`, `latencyMs`.
- `DetailedDetectionResult`: extends `DetectionResult` with `primaryLanguage` (alias of `language`), `isCodeMixed` (alias of `codeMixed`), `languagesDetected`, and `segments` (`LanguageSegment[]`).
- Use `isUncertain` to abstain on very short/non-linguistic strings (`""`, `"123"`) and `isAmbiguous` to inspect `alternatives` on close pairs (`hi`/`ur`, `hi`/`mr`, `bn`/`as`, `ta`/`ml`).
- Non-string inputs to `detect()` / `detectDetailed()` or non-array inputs to `detectBatch()` / `detectDetailedBatch()` throw `TypeError`; missing or malformed weight bundles throw `Error`.

## Links

- npm Package: https://www.npmjs.com/package/lipi-lid
- API Reference: https://github.com/A35-777/lipi/blob/main/docs/api_reference.md
- JavaScript / Express / Browser Guide: https://github.com/A35-777/lipi/blob/main/docs/javascript_integration.md
- Runnable Examples: https://github.com/A35-777/lipi/tree/main/examples
- AI Assistant & `llms.txt` Docs: https://lipi-7h0.pages.dev/llms.txt
- Hugging Face Model (`A35-777/Lipi_AI`): https://huggingface.co/A35-777/Lipi_AI
- Live Playground: https://lipi-7h0.pages.dev/
- Benchmarks & Methodology (Author-Reported): https://github.com/A35-777/lipi/blob/main/docs/benchmarks.md
- Migration from `v1.0.0`: https://github.com/A35-777/lipi/blob/main/docs/migration.md

## License

MIT
