import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Lipi } from "../dist/index.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const weightsPath = path.resolve(here, "../weights/lipi-v1.bin.gz");

const detector = await Lipi.load({ modelPath: weightsPath });

test("detects major romanized and native Indian languages", () => {
  const cases = [
    ["kal tum kya kar rahe ho?", "hi", "romanized"],
    ["bhai aaj office nahi jaunga", "hi", "romanized"],
    ["naan school ku poren", "ta", "romanized"],
    ["ami aaj college jabo na", "bn", "romanized"],
    ["nenu repu office ki veltunnanu", "te", "romanized"],
    ["nanu namma oorige hoguttiddene", "kn", "romanized"],
    ["njan innu office-il ninnu late aayi", "ml", "romanized"],
    ["hello how are you doing today", "en", "english"],
    ["தமிழ் ஒரு செம்மொழி ஆகும்", "ta", "native"],
    ["मैं आज स्कूल जा रहा हूँ", "hi", "native"],
    ["یہ کتاب بہت اچھی ہے", "ur", "native"],
  ];

  for (const [text, expectedLang, expectedStyle] of cases) {
    const res = detector.detect(text);
    assert.equal(res.language, expectedLang, `Expected ${expectedLang} for "${text}", got ${JSON.stringify(res)}`);
    assert.equal(res.writingStyle, expectedStyle);
    assert.ok(res.confidence > 0 && res.confidence <= 1);
    assert.ok(res.alternatives.length >= 1);
  }
});

test("handles empty, punctuation, short, and mixed inputs gracefully", () => {
  const empty = detector.detect("");
  assert.equal(empty.language, "unknown");
  assert.equal(empty.isUncertain, true);

  const sym = detector.detect("12345 !!!");
  assert.equal(sym.language, "unknown");
  assert.equal(sym.isUncertain, true);

  const mixed = detector.detect("आज का meeting बहुत important है");
  assert.equal(mixed.language, "hi");
  assert.equal(mixed.codeMixed, true);
  assert.equal(mixed.writingStyle, "mixed");

  const cleanHinglish = detector.detect("kal school mein bahut maza aaya");
  assert.equal(cleanHinglish.codeMixed, false);
});

test("supports batch detection", () => {
  const res = detector.detectBatch(["naan school ku poren", "hello how are you"]);
  assert.equal(res.length, 2);
  assert.equal(res[0].language, "ta");
  assert.equal(res[1].language, "en");
});
