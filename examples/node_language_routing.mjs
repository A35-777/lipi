/**
 * Language-aware application routing in Node.js using Lipi (`lipi-lid`).
 *
 * Useful when routing chat prompts, localization templates, or customer messages
 * to language-specific handlers while gracefully handling short/ambiguous inputs.
 *
 * Installation:
 *   npm install lipi-lid
 *
 * Run from cloned repo:
 *   node examples/node_language_routing.mjs
 */

let Lipi;
try {
  ({ Lipi } = await import("lipi-lid"));
} catch {
  ({ Lipi } = await import("../packages/javascript/dist/index.js"));
}

const LOCALE_HANDLERS = {
  hi: "handler:indic-hindi",
  ta: "handler:indic-tamil",
  bn: "handler:indic-bengali",
  te: "handler:indic-telugu",
  mr: "handler:indic-marathi",
  en: "handler:english",
};

function routeMessage(detector, text) {
  if (typeof text !== "string" || !text.trim()) {
    return { status: "rejected", reason: "invalid_or_empty_input" };
  }

  const res = detector.detect(text, 3);
  if (res.isUncertain) {
    return {
      status: "fallback",
      handler: "handler:default-en-or-ask-user",
      reason: "short_or_low_margin_input",
      confidence: res.confidence,
    };
  }

  const decision = {
    status: "routed",
    handler: LOCALE_HANDLERS[res.language] || `handler:indic-${res.language}`,
    language: res.language,
    writingStyle: res.writingStyle,
    confidence: res.confidence,
    needsAmbiguityCheck: res.isAmbiguous,
  };

  if (res.isAmbiguous) {
    decision.candidateAlternatives = res.alternatives.slice(0, 2).map((a) => a.language);
  }
  if (res.codeMixed) {
    const detailed = detector.detectDetailed(text);
    decision.languagesDetected = detailed.languagesDetected;
    decision.segments = detailed.segments.map((s) => [s.text, s.language]);
  }
  return decision;
}

const detector = await Lipi.load();
const inputs = [
  "bhai order status kab update hoga?",
  "yaar that meeting was so boring",
  "आज का meeting बहुत important है",
  "naan school ku poren",
  "Please share the invoice PDF.",
  "hi",
  "",
];

for (const text of inputs) {
  console.log(JSON.stringify(text), "=>", JSON.stringify(routeMessage(detector, text)));
}
