# Lipi JavaScript / TypeScript Integration Guide (`lipi-lid`)

Complete integration patterns for Node.js (`>= 18.0.0`, ESM & CommonJS) and Browser applications with zero runtime dependencies.

---

## Installation

```bash
npm install lipi-lid
```

---

## Environment Loading Differences

| Environment | How to Load | Weights Source |
| :--- | :--- | :--- |
| **Node.js (ESM / CJS)** | `await Lipi.load()` | Automatically finds bundled `node_modules/lipi-lid/weights/lipi-next-v2.bin.gz` |
| **Node.js (Custom / v1)** | `await Lipi.load({ modelPath: "./lipi-v1.bin.gz" })` | Reads compressed or raw `.bin` / `.bin.gz` from disk |
| **Browser (Static Asset)** | `await Lipi.load({ modelPath: "/weights/lipi-next-v2.bin.gz" })` | Fetches compressed weights via `fetch()` and decompresses client-side |
| **Browser / Edge (Preloaded)** | `await Lipi.load({ modelBytes })` | Consumes preloaded `Uint8Array` or `ArrayBuffer` |

> **Common Mistake:** Calling `await Lipi.load()` with no arguments inside a Browser fails because browsers cannot read the local filesystem. Always pass `{ modelPath: "/path/to/lipi-next-v2.bin.gz" }` or `{ modelBytes }`. Also never pass a bare string (`Lipi.load("./foo.bin.gz")`); always pass an options object (`{ modelPath: "./foo.bin.gz" }`).

---

## ESM, CommonJS, and Browser Examples

### Node.js ESM
```js
import { Lipi } from "lipi-lid";

const detector = await Lipi.load();
console.log(detector.detect("kal tum kya kar rahe ho?"));
console.log(detector.detectDetailed("yaar that meeting was so boring").segments);
```

### Node.js CommonJS
```js
const { Lipi } = require("lipi-lid");

async function main() {
  const detector = await Lipi.load();
  console.log(detector.detect("naan school ku poren").language);
}
main();
```

### Runnable Repository Examples (`examples/`)

| Integration | File | Notes |
| :--- | :--- | :--- |
| Node.js Quickstart | [`examples/node_quickstart.mjs`](../examples/node_quickstart.mjs) | Single, code-mixed, native, and validation errors |
| Node.js ESM + Batch | [`examples/node_esm_and_batch.mjs`](../examples/node_esm_and_batch.mjs) | Detailed spans + batch array usage |
| Express.js API | [`examples/node_express_app.mjs`](../examples/node_express_app.mjs) | Express server with singleton detector & `400` validation |
| Batch Processing | [`examples/node_batch_processing.mjs`](../examples/node_batch_processing.mjs) | Safe batch validation, per-language summary, detailed spans |
| Language-Aware Routing | [`examples/node_language_routing.mjs`](../examples/node_language_routing.mjs) | Locale, uncertainty, ambiguity, and LLM prompt routing |
| Browser (Minimal) | [`examples/browser_minimal.html`](../examples/browser_minimal.html) | Minimal static HTML + ES module loader |
| Browser (Full UI) | [`examples/browser_integration.html`](../examples/browser_integration.html) | Client-side analyzer with preset switcher, segment viewer, error banner |

---

## Error Handling & Troubleshooting

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `TypeError: detect() expects a string` | Non-string passed to `detect()` / `detectDetailed()` | Guard with `typeof text === "string"` |
| `TypeError: detectBatch expects an array of strings` | Non-array passed to `detectBatch()` / `detectDetailedBatch()` | Pass `string[]` (e.g. `[text]`) |
| `Failed to fetch Lipi weights ... HTTP 404` | Browser `{ modelPath }` URL missing or not copied to public folder | Copy `node_modules/lipi-lid/weights/lipi-next-v2.bin.gz` to your static/public directory |
| `Invalid Lipi model bundle: missing 'LIPI' header` | Served HTML 404 fallback page or non-Lipi binary | Check network response `Content-Type` and file bytes |
| `Lipi.load("./my.bin.gz")` still loads default weights | Bare string passed instead of `{ modelPath }` | Use `Lipi.load({ modelPath: "./my.bin.gz" })` |

See [API Reference](api_reference.md) for all TypeScript types (`DetectionResult`, `DetailedDetectionResult`, `LanguageSegment`, `LoadOptions`).
