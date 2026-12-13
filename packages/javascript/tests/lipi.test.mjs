import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Lipi } from "../dist/index.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const weightsPath = path.resolve(here, "../weights/lipi-next-v2.bin.gz");
const legacyWeightsPath = path.resolve(here, "../../../model/v1.0.0/weights/lipi-v1.bin.gz");

const detector = await Lipi.load({ modelPath: weightsPath });

test("detects major romanized, weak, and native Indian languages", () => {
  const cases = [
    ["kal tum kya kar rahe ho?", "hi", "romanized"],
    ["bhai aaj office nahi jaunga", "hi", "romanized"],
    ["naan school ku poren", "ta", "romanized"],
    ["ami aaj college jabo na", "bn", "romanized"],
    ["nenu repu office ki veltunnanu", "te", "romanized"],
    ["nanu namma oorige hoguttiddene", "kn", "romanized"],
    ["njan innu office-il ninnu late aayi", "ml", "romanized"],
    ["mi udya gharun kaam karnar aahe", "mr", "romanized"],
    ["Hanv dispott’to batmi-potr vachunk khub passand kortam", "kok", "romanized"],
    ["ham ja rahal chhi aa ahan katay chhi", "mai", "romanized"],
    ["Please send the quarterly report before 5 PM.", "en", "english"],
    ["தமிழ் ஒரு செம்மொழி ஆகும்", "ta", "native"],
    ["मैं आज स्कूल जा रहा हूँ", "hi", "native"],
    ["یہ کتاب بہت اچھی ہے", "ur", "native"],
    ["हम जा रहल छी आ अहाँ कतय छी", "mai", "native"],
  ];

  for (const [text, expectedLang, expectedStyle] of cases) {
    const res = detector.detect(text);
    assert.equal(res.language, expectedLang, `Expected ${expectedLang} for "${text}", got ${JSON.stringify(res)}`);
    assert.equal(res.writingStyle, expectedStyle);
    assert.ok(res.confidence > 0 && res.confidence <= 1);
    assert.ok(res.alternatives.length >= 1);
  }
});

test("detectDetailed produces accurate word-level code-mixed segments", () => {
  const d1 = detector.detectDetailed("yaar that meeting was so boring");
  assert.equal(d1.isCodeMixed, true);
  assert.ok(d1.languagesDetected.includes("hi"));
  assert.ok(d1.languagesDetected.includes("en"));
  assert.ok(d1.segments.some((s) => s.language === "hi"));
  assert.ok(d1.segments.some((s) => s.language === "en"));

  const d2 = detector.detectDetailed("Engine-ta 2 parts-e divided, depending on kothay combustion hoy.");
  assert.equal(d2.primaryLanguage, "bn");
  assert.equal(d2.isCodeMixed, true);
  assert.ok(d2.languagesDetected.includes("bn"));
  assert.ok(d2.languagesDetected.includes("en"));

  const d3 = detector.detectDetailed("आज का meeting बहुत important है");
  assert.equal(d3.primaryLanguage, "hi");
  assert.equal(d3.isCodeMixed, true);
  assert.equal(d3.writingStyle, "mixed");
  assert.ok(d3.segments.some((s) => s.language === "hi" && s.writingStyle === "native" && s.text.includes("आज")));
  assert.ok(d3.segments.some((s) => s.language === "en" && s.text === "meeting"));
  assert.ok(!d3.segments.some((s) => s.language === "other" && s.text.includes("आज")));
});

test("handles empty, punctuation, short, and legacy bundles gracefully", async () => {
  const empty = detector.detect("");
  assert.equal(empty.language, "unknown");
  assert.equal(empty.isUncertain, true);
  assert.deepEqual(detector.detectDetailed("").segments, []);

  const sym = detector.detect("12345 !!!");
  assert.equal(sym.language, "unknown");
  assert.equal(sym.isUncertain, true);

  assert.equal(detector.detect("kya?").language, "hi");

  const v1 = await Lipi.load({ modelPath: legacyWeightsPath });
  assert.equal(v1.bundleFormat, "lipi-v1");
  assert.equal(v1.detect("naan school ku poren").language, "ta");
});

test("supports batch and detailed batch detection", () => {
  const res = detector.detectBatch(["naan school ku poren", "hello how are you"]);
  assert.equal(res.length, 2);
  assert.equal(res[0].language, "ta");
  assert.equal(res[1].language, "en");

  const detBatch = detector.detectDetailedBatch(["kal tum kya kar rahe ho?", "yaar that meeting was so boring"]);
  assert.equal(detBatch.length, 2);
  assert.equal(detBatch[1].isCodeMixed, true);
});

test("loads default bundled weights and validates invalid inputs and bundles", async () => {
  const defaultDet = await Lipi.load();
  assert.equal(defaultDet.bundleFormat, "lipi-next-v2");
  assert.equal(defaultDet.detect("naan school ku poren").language, "ta");

  await assert.rejects(() => Lipi.load({ modelBytes: new Uint8Array([1, 2, 3, 4]) }), /Invalid Lipi model bundle/);
  await assert.rejects(
    () => Lipi.load({ modelBytes: new Uint8Array([76, 73, 80, 73, 10, 0, 0, 0, 123]) }),
    /Corrupted Lipi model bundle/
  );
  assert.throws(() => defaultDet.detect(123), TypeError);
  assert.throws(() => defaultDet.detectDetailed(123), TypeError);
  assert.throws(() => defaultDet.detectBatch("not-an-array"), TypeError);
  assert.throws(() => defaultDet.detectDetailedBatch("not-an-array"), TypeError);

  const mixedBatch = defaultDet.detectDetailedBatch([
    "आज का meeting बहुत important है",
    "Please send the quarterly report before 5 PM.",
  ]);
  const serialized = JSON.parse(JSON.stringify(mixedBatch[0]));
  assert.equal(serialized.primaryLanguage, "hi");
  assert.equal(serialized.writingStyle, "mixed");
  assert.ok(serialized.segments.some((s) => s.language === "hi" && s.writingStyle === "native"));
  assert.equal(mixedBatch[1].language, "en");
});
