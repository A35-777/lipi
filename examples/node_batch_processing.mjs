/**
 * Node.js batch processing example for Lipi (`lipi-lid`).
 *
 * Useful for classifying chat archives, comments, support tickets, or datasets
 * offline without external network latency or API costs.
 *
 * Installation:
 *   npm install lipi-lid
 *
 * Run from cloned repo:
 *   node examples/node_batch_processing.mjs
 */

let Lipi;
try {
  ({ Lipi } = await import("lipi-lid"));
} catch {
  ({ Lipi } = await import("../packages/javascript/dist/index.js"));
}

async function processBatch(records) {
  const detector = await Lipi.load();
  const validTexts = [];
  let skippedInvalid = 0;

  for (const item of records) {
    if (typeof item === "string" && item.trim()) {
      validTexts.push(item);
    } else {
      skippedInvalid += 1;
    }
  }

  const t0 = performance.now();
  const batch = detector.detectBatch(validTexts, 3);
  const batchMs = Number((performance.now() - t0).toFixed(2));

  const histogram = {};
  const rows = validTexts.map((text, idx) => {
    const r = batch[idx];
    const bucket = r.isUncertain ? "uncertain" : r.language;
    histogram[bucket] = (histogram[bucket] || 0) + 1;

    const item = {
      text,
      language: r.language,
      writingStyle: r.writingStyle,
      confidence: r.confidence,
      isUncertain: r.isUncertain,
      codeMixed: r.codeMixed,
    };
    if (r.codeMixed) {
      const det = detector.detectDetailed(text);
      item.segments = det.segments.map((s) => [s.text, s.language]);
    }
    return item;
  });

  return { processed: validTexts.length, skippedInvalid, batchMs, histogram, rows };
}

const sampleRecords = [
  "kal tum kya kar rahe ho?",
  "naan school ku poren",
  "ami aaj college jabo na",
  "yaar that meeting was so boring",
  "आज का meeting बहुत important है",
  "Please send the quarterly report before 5 PM.",
  "ok",
  null,
  "",
];

const report = await processBatch(sampleRecords);
console.log("Summary:", {
  processed: report.processed,
  skippedInvalid: report.skippedInvalid,
  batchMs: report.batchMs,
  histogram: report.histogram,
});
for (const row of report.rows) {
  console.log(" ->", JSON.stringify(row));
}
