# Using LIPI with AI Coding Assistants

Practical guide and verified prompts for using ChatGPT, Claude, Gemini, Cursor, GitHub Copilot, and terminal coding agents to add **Lipi** (`lipi-lid` v2.0.2) correctly to your applications.

---

## Grounding Rules for Prompts & Agent Context

When asking an AI assistant to write Lipi code, point it to [`llms.txt`](../llms.txt) or paste these verified constraints so it never hallucinates non-existent APIs:
- **Package name on BOTH PyPI and npm:** `lipi-lid` (Python imports `from lipi import Lipi`; JS/TS imports `import { Lipi } from "lipi-lid"`).
- **Python loading:** `detector = Lipi.load()` (sync, optional `model_path` string/Path).
- **JavaScript loading:** `const detector = await Lipi.load()` in Node.js; `await Lipi.load({ modelPath: "/weights/lipi-next-v2.bin.gz" })` (or a string URL/path in `>= 2.0.2`, or `{ modelBytes }`) in the browser. For compatibility with `<= 2.0.1`, `{ modelPath }` works everywhere.
- **Methods:** `detect`, `detect_detailed` / `detectDetailed`, `detect_batch` / `detectBatch`, `detect_detailed_batch` / `detectDetailedBatch`.
- **Naming convention:** Python returns `snake_case` (`writing_style`, `is_uncertain`, `is_ambiguous`, `languages_detected`); JS returns `camelCase` (`writingStyle`, `isUncertain`, `isAmbiguous`, `languagesDetected`).
- **Always handle:** `is_uncertain` / `isUncertain` for short/ambiguous inputs and `is_ambiguous` / `isAmbiguous` for close Indic pairs.

---

## 1. Prompt: Add LIPI to an Existing Python Project

```text
Integrate the offline language detector `lipi-lid` (v2.0.2) into my Python project.

Facts you must follow:
- Install dependency: `lipi-lid>=2.0.2` (only depends on `numpy>=1.23.0`).
- Import: `from lipi import Lipi`
- Initialize `detector = Lipi.load()` once as a startup singleton (never per-request).
- Use `detector.detect(text)` returning `.language`, `.language_name`, `.writing_style`, `.confidence`, `.code_mixed`, `.is_uncertain`, `.is_ambiguous`, `.alternatives`, `.to_dict()`.
- Use `detector.detect_detailed(text)` when word/span segments (`.segments`, `.languages_detected`) are needed.
- Add input validation (reject non-strings before or catch `TypeError`) and check `is_uncertain` before committing to a hard language route.

Inspect my existing files first, then add clean helper module + unit tests.
```

---

## 2. Prompt: Add LIPI to a Node.js / TypeScript Project

```text
Add offline Indian-language and code-mixing detection to my Node.js project using `lipi-lid` (zero runtime dependencies).

Exact API rules:
- Package name: `lipi-lid` (Node >= 18, supports both ESM `import { Lipi } from "lipi-lid"` and CJS `const { Lipi } = require("lipi-lid")`).
- Load once asynchronously at startup: `const detector = await Lipi.load();`
  (If targeting a browser, load with `{ modelPath: "/weights/lipi-next-v2.bin.gz" }` instead.)
- Inference is synchronous after load:
  - `detector.detect(text, topK)` -> `{ language, languageName, writingStyle, confidence, codeMixed, isUncertain, isAmbiguous, script, alternatives, latencyMs }`
  - `detector.detectDetailed(text, topK)` -> adds `{ primaryLanguage, isCodeMixed, languagesDetected, segments }`
  - `detector.detectBatch(texts)` / `detector.detectDetailedBatch(texts)` require `string[]`.
- Return HTTP 400 if request `text` is missing or not a string, and include an uncertainty fallback when `isUncertain === true`.

Wire this cleanly into my existing codebase and add a test using `node:test`.
```

---

## 3. Prompt: Build a Language-Aware Text-Processing Pipeline

```text
Build a batch text-processing and routing pipeline in [Python / TypeScript] using `lipi-lid`.

Requirements:
1. Load `Lipi.load()` once before iterating.
2. Process batches via `detect_batch()` / `detectBatch()` and run `detect_detailed()` / `detectDetailed()` only on rows where `code_mixed` (`codeMixed`) or mixed-script behavior requires span boundaries.
3. Classify each record into one of three buckets:
   - `"uncertain"`: when `is_uncertain` / `isUncertain` is true (e.g., empty strings, numbers, single tokens like "ok" or "hi").
   - `"ambiguous"`: when `is_ambiguous` / `isAmbiguous` is true; keep top-2 `alternatives` (e.g. `hi`/`ur`, `hi`/`mr`, `mr`/`kok`, `bn`/`as`).
   - `"confident"`: route by `language` and `writing_style` (`"romanized"`, `"native"`, `"mixed"`, `"english"`).
4. Summarize throughput and per-language counts without calling any external network APIs.
```

---

## 4. Prompt: Add Indian-Language Detection to an Existing Application

```text
My existing application handles chat / support / search inputs from users in English, native Indic scripts, Hinglish, Tanglish, Banglish, and mixed-script text (e.g. "आज का meeting बहुत important है").

Add `lipi-lid` as a lightweight local pre-filter before our downstream handler:
- Do NOT claim Lipi handles global non-Indian languages beyond English + 22 Scheduled Indian languages.
- Preserve existing API behavior for plain English inputs (`writing_style == "english"`).
- When `code_mixed` is true, extract `languages_detected` and Indic vs. English spans from `detect_detailed()` / `detectDetailed()`.
- Show exact install commands, startup caching, and graceful error handling for missing weights or invalid request types.
```

---

## 5. Prompt: Debug a LIPI Integration

```text
Help me debug a `lipi-lid` integration issue. Verify these exact checks before rewriting application logic:

1. Version & CLI check:
   - Python: run `pip show lipi-lid` and `lipi --version` (should report `2.0.2` with CLI support), and test `lipi --detailed "test sentence"`.
   - JS: check `package.json` uses `lipi-lid@^2.0.2` and Node `>= 18.0.0`.
2. Loader signature check:
   - In Python: `Lipi.load()` takes an optional string/Path (raising `FileNotFoundError` or `ValueError` on bad bundles).
   - In Browser JS: `Lipi.load({ modelPath: "/weights/lipi-next-v2.bin.gz" })` MUST resolve HTTP 200 binary gzip bytes (not an HTML 404 page). Calling `Lipi.load()` with no options only works in Node.js.
   - Note: passing a bare string path like `Lipi.load("./file.bin.gz")` requires `lipi-lid>=2.0.2`; on `2.0.1`, use `{ modelPath: "./file.bin.gz" }`.
3. Input & type guards:
   - `detect()` requires a `str` / `string`.
   - `detect_batch()` / `detectBatch()` requires a sequence/array of strings (not a bare string).
4. Prediction triage:
   - Inspect `is_uncertain`, `is_ambiguous`, `script`, and `alternatives` (`detect_detailed()` segments) on failing examples before concluding the detector misbehaved.
```
