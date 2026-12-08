# lipi-lid (JavaScript / TypeScript SDK)

Tiny, ultra-fast, privacy-first language identification for romanized Indian languages (Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu, and 22+ Indian languages) plus native scripts and English.

Runs **100% offline** in both **Browser** and **Node.js** with zero external runtime dependencies.

## Installation

```bash
npm install lipi-lid
```

## Quick Start

```ts
import { Lipi } from "lipi-lid";

const detector = await Lipi.load();

const result = detector.detect("kal tum kya kar rahe ho?");
console.log(result);
```

### Browser Usage

Host `lipi-v1.bin.gz` from `node_modules/lipi-lid/weights/lipi-v1.bin.gz` as a static asset and pass its URL:

```ts
import { Lipi } from "lipi-lid";

const detector = await Lipi.load({ modelPath: "/weights/lipi-v1.bin.gz" });
const result = detector.detect("naan school ku poren");
```

### Batch Prediction

```ts
const results = detector.detectBatch([
  "kal school mein bahut maza aaya",
  "ami aaj college jabo na",
  "मैं आज स्कूल जा रहा हूँ",
]);
```

## License

MIT
