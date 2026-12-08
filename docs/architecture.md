# Lipi Architecture (`v1.0.0` → `Lipi Next v2.0.0`)

Lipi is a purpose-built, non-generative language identification and code-mixing span classification architecture engineered for **fast, deterministic, offline CPU and browser execution**.

## Three-Stage Pipeline (`Lipi Next v2.0.0`)

```text
Input Text
   │
   ▼
[Stage 1: Unicode Normalization & Script Profiler]
   ├─ NFC normalization + zero-width/control character stripping
   ├─ Exact Unicode codepoint script distribution
   │
   ├─► Unique Script (Tamil, Telugu, Kannada, Malayalam, Gujarati, Gurmukhi, Odia, Meitei, Ol Chiki)
   │      └─► Direct script-validated prediction + optional mixed-script segment extraction
   │
   ├─► Shared Native Script (Devanagari 131k×9, Bengali 16k×3, Perso-Arabic 16k×3)
   │      └─► Script-specific int8 FNV-1a Dual (Word+Bigram + Char 2..5) Specialist
   │
   └─► Latin Script (Romanized Indic + English — 21 classes)
          ├─► Branch A: int8 Dual-Bag SubwordMLP
          │      (Word/Bigram Bag 49,152×48 + Char Bag 65,536×64 -> LayerNorm -> GELU H=192 + Skip)
          ├─► Branch B: int8 Wide-Linear TF-IDF Classifier (262,144 buckets, Word+Bigram+Char)
          ├─► Branch C: Contextual Word-Span CodeMix Tagger (65,536 buckets, word + ±1 neighbors)
          │      ├─ Triggers Span-Filtered Matrix Scoring when lowercase Indic + English mix
          │      └─ Produces contiguous word segments (`languages_detected`, `segments`)
          └─► Length-aware temperature-calibrated ensemble (`w_short=0.35`, `w_long=0.55`)
   │
   ▼
[Stage 3: Calibration, Abstention & Ambiguity Layer]
   ├─ Temperature scaling calibrated on dev_next (ECE = 0.0096 on dev, 0.0063 on overall test)
   ├─ Short/low-evidence uncertainty guard (`is_uncertain`, selective acc 98.52% overall / 85.13% short)
   └─ Close-pair & low-margin ambiguity detector (`is_ambiguous`)
```

## Size Accounting (`MiB` Binary & `MB` Decimal)

| Artifact | Compressed Size | Raw Uncompressed Size |
| :--- | :--- | :--- |
| **Lipi v1.0.0** (`lipi-v1.bin.gz`) | `5.91 MiB` (`6.20 MB`, `6,196,226` B) | `7.90 MiB` (`8.28 MB`, `8,279,080` B) |
| **Lipi Next v2.0.0** (`lipi-next-v2.bin.gz`) | `9.55 MiB` (`10.01 MB`, `10,008,720` B) | `14.05 MiB` (`14.73 MB`, `14,733,156` B) |

## Key Architectural Decisions (Recorded in `experiments/experiment_log_next.json` & `span_experiments.json`)

1. **Dual-Bag SubwordMLP (`0.9449` F1) vs ImprovedCharCNN (`0.8731` F1) vs Single-Bag `v1.0.0`:**
   Pooling whole words + word bigrams in a dedicated `49,152 × 48` EmbeddingBag prevented `400+` character n-grams from diluting short lexical signals, outperforming the 4-layer CharCNN by `+7.18 pp` Macro-F1 while remaining 6x faster to train and ~3x faster at CPU inference.
2. **Contextual Span Classifier (`96.50%` Span Macro-F1 vs `58.47%` Heuristic):**
   Replacing `v1.0.0`'s hardcoded English word list with an `int8` `65,536`-bucket token + `±1` neighbor FNV-1a classifier boosted `CodeMixBench` Macro Span-F1 by `+38.04 pp` while adding only ~`111.5 KiB` compressed weight overhead.
3. **Proper-Noun Guard + Fast Path in `detect()`:**
   Skips span evaluation when `probs_full["en"] < 0.05` and requires lowercase Indic matrix evidence (or hyphenated Indic suffixes like `-ta`, `-e`, `-r`) before re-weighting English, preserving `98.33%` English recall while cutting single-sentence latency from `5.35 ms` to `2.77 ms`.
