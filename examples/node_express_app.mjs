/**
 * Express.js API integration for Lipi (`lipi-lid`).
 *
 * Useful when exposing an internal Node.js language-detection & code-mix tagging
 * microservice for web apps, chat backends, or moderation workers.
 *
 * Installation:
 *   npm install lipi-lid express
 *
 * Run server:
 *   node examples/node_express_app.mjs
 */

import express from "express";

let Lipi;
try {
  ({ Lipi } = await import("lipi-lid"));
} catch {
  ({ Lipi } = await import("../packages/javascript/dist/index.js"));
}

export async function createLipiExpressApp() {
  const detector = await Lipi.load();
  const app = express();
  app.use(express.json({ limit: "256kb" }));

  app.get("/health", (_req, res) => {
    res.json({ status: "ok", bundleFormat: detector.bundleFormat });
  });

  app.post("/api/detect", (req, res) => {
    const { text, detailed = false, topK = 3 } = req.body ?? {};
    if (typeof text !== "string" || !text.trim()) {
      return res.status(400).json({ error: "Body must include a non-empty string 'text'." });
    }
    try {
      const result = detailed
        ? detector.detectDetailed(text, topK)
        : detector.detect(text, topK);
      return res.json(result);
    } catch (err) {
      return res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.post("/api/detect-batch", (req, res) => {
    const { texts, detailed = false, topK = 3 } = req.body ?? {};
    if (!Array.isArray(texts) || texts.length === 0 || !texts.every((t) => typeof t === "string")) {
      return res.status(400).json({ error: "Body must include a non-empty string[] 'texts' array." });
    }
    try {
      const results = detailed
        ? detector.detectDetailedBatch(texts, topK)
        : detector.detectBatch(texts, topK);
      return res.json({ count: results.length, results });
    } catch (err) {
      return res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  return app;
}

const isMain = import.meta.url === new URL(process.argv[1], "file:").href || process.argv[1]?.endsWith("node_express_app.mjs");
if (isMain && process.env.LIPI_EXPRESS_NO_LISTEN !== "1") {
  const port = Number(process.env.PORT || 3000);
  const app = await createLipiExpressApp();
  app.listen(port, "127.0.0.1", () => {
    console.log(`Lipi Express API listening at http://127.0.0.1:${port}`);
  });
}
