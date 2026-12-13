/**
 * Practical Node.js ESM example: language routing, uncertainty gating, and span detection.
 *
 * Run from a cloned repo:
 *   node examples/node_esm_and_batch.mjs
 * Or after `npm install lipi-lid`:
 *   replace the import below with `import { Lipi } from "lipi-lid";`
 */

import { Lipi } from "../packages/javascript/dist/index.js";

const detector = await Lipi.load();

const messages = [
  "yaar that meeting was so boring",
  "naan school ku poren",
  "Please send the quarterly report before 5 PM.",
  "आज का meeting बहुत important है",
  "hi",
];

for (const text of messages) {
  const res = detector.detectDetailed(text, 3);
  console.log({
    text,
    language: res.language,
    writingStyle: res.writingStyle,
    confidence: res.confidence,
    codeMixed: res.isCodeMixed,
    isUncertain: res.isUncertain,
    isAmbiguous: res.isAmbiguous,
    languagesDetected: res.languagesDetected,
    segments: res.segments.map((s) => [s.text, s.language]),
  });
}

const batch = detector.detectBatch([
  "kal school mein bahut maza aaya",
  "ami aaj college jabo na",
]);
console.log("Batch languages:", batch.map((r) => `${r.language} (${r.writingStyle})`));
