# lipi-lid (JavaScript / TypeScript SDK)

Tiny, ultra-fast, privacy-first language identification and code-mixing span detection for romanized Indian languages (Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu, Romi Konkani, Maithili, and 22 Scheduled Indian languages + English).

Runs **100% offline** in both **Browser** and **Node.js** with zero external runtime dependencies (`9.55 MiB` / `10.01 MB` compressed).

## Installation

```bash
npm install lipi-lid
```

## Quick Start

```ts
import { Lipi } from "lipi-lid";

const detector = await Lipi.load(); // Loads bundled Lipi Next v2.0.0

const result = detector.detect("kal tum kya kar rahe ho?");
console.log(result);
```

### Detailed Code-Mixing & Word-Span Detection (`v2.0.0`)

```ts
const detailed = detector.detectDetailed("yaar that meeting was so boring");
console.log(detailed.language, detailed.codeMixed, detailed.languagesDetected);
// -> "hi", true, ["hi", "en"]
console.log(detailed.segments.map((seg) => [seg.text, seg.language]));
// -> [["yaar", "hi"], ["that meeting was so boring", "en"]]
```

### Browser Usage

Host `lipi-next-v2.bin.gz` from `node_modules/lipi-lid/weights/lipi-next-v2.bin.gz` as a static asset and pass its URL:

```ts
import { Lipi } from "lipi-lid";

const detector = await Lipi.load({ modelPath: "/weights/lipi-next-v2.bin.gz" });
const result = detector.detectDetailed("naan school ku poren");
```

### Batch Prediction

```ts
const results = detector.detectBatch([
  "kal school mein bahut maza aaya",
  "ami aaj college jabo na",
  "मैं आज स्कूल जा रहा हूँ",
]);
```

## Links

- npm Package: https://www.npmjs.com/package/lipi-lid
- Hugging Face Model (`A35-777/Lipi_AI`): https://huggingface.co/A35-777/Lipi_AI
- GitHub: https://github.com/A35-777/lipi
- Live Playground: https://lipi-7h0.pages.dev/
- Migration from `v1.0.0`: https://github.com/A35-777/lipi/blob/lipi-next/docs/migration.md

## License

MIT
