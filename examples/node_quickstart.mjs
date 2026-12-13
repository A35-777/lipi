/**
 * Node.js quickstart for Lipi (`lipi-lid`), including native, Romanized,
 * code-mixed, and input-validation examples.
 *
 * Installation (in your own project):
 *   npm install lipi-lid
 *   // Then replace the import fallback below with: import { Lipi } from "lipi-lid";
 *
 * Run from cloned repo:
 *   node examples/node_quickstart.mjs
 */

let Lipi;
try {
  ({ Lipi } = await import("lipi-lid"));
} catch {
  ({ Lipi } = await import("../packages/javascript/dist/index.js"));
}

async function main() {
  const detector = await Lipi.load();

  const samples = [
    "kal school mein bahut maza aaya",
    "naan school ku poren",
    "தமிழ் ஒரு செம்மொழி ஆகும்",
    "yaar that meeting was so boring",
    "आज का meeting बहुत important है",
    "Please send the quarterly report before 5 PM.",
  ];

  for (const text of samples) {
    const detailed = detector.detectDetailed(text);
    console.log({
      text,
      language: detailed.language,
      writingStyle: detailed.writingStyle,
      confidence: detailed.confidence,
      isCodeMixed: detailed.isCodeMixed,
      segments: detailed.segments.map((s) => [s.text, s.language, s.writingStyle]),
    });
  }

  try {
    detector.detect(123);
  } catch (err) {
    console.log("Expected validation error:", err.name, "-", err.message);
  }
}

main().catch((err) => {
  console.error("Failed to run Lipi Node quickstart:", err);
  process.exit(1);
});
