# Lipi Architecture

Lipi is a purpose-built, non-generative language identification architecture designed for **fast, deterministic, offline CPU and browser execution**.

## Three-Stage Pipeline

```text
Input Text
   │
   ▼
[Stage 1: Normalization & Unicode Script Profiler]
   ├─ NFC normalization + zero-width/control character stripping
   ├─ Exact Unicode codepoint script counts
   │
   ├─► Unique Script (Tamil, Telugu, Kannada, Malayalam, Gujarati, Gurmukhi, Odia, Meitei, Ol Chiki)
   │      └─► Direct script-validated classification + mixed-script check
   │
   ├─► Shared Native Script (Devanagari, Bengali-Assamese, Perso-Arabic)
   │      └─► Script-specific int8 FNV-1a TF-IDF Linear Specialist
   │
   └─► Latin Script (Romanized Indic + English — 21 classes)
          ├─► Branch A: int8 Hashed SubwordMLP (FNV-1a EmbeddingBag + LayerNorm + GELU + Skip)
          ├─► Branch B: int8 FNV-1a Sublinear-TF IDF Linear Classifier
          └─► Temperature-calibrated weighted probability ensemble
   │
   ▼
[Stage 3: Calibration, Ambiguity & Code-Mixing Layer]
   ├─ Temperature scaling calibrated on dev split
   ├─ Short/non-linguistic uncertainty guard (`isUncertain`)
   ├─ Close-pair / low-margin ambiguity flag (`isAmbiguous`)
   └─ Mixed-script + lexical English ratio detector (`codeMixed`)
```

## Design Rationale

1. **Why Script Routing?**  
   Routing by Unicode script eliminates interference between native-script and romanized vocabularies, allowing the entire capacity of the Latin-script model to focus on separating romanized Indian languages (`Hinglish`, `Tanglish`, `Banglish`, `Tenglish`, `Roman Urdu`, etc.) and English.
2. **Why FNV-1a Subword Hashing?**  
   FNV-1a over UTF-8 byte slices of boundary-padded character n-grams (`2..5`) and word unigrams requires zero vocabulary files or tokenizers and computes **bit-for-bit identically** in Python (`NumPy`) and JavaScript (`TypedArray` + `TextEncoder`).
3. **Why Hybrid SubwordMLP + Linear?**  
   The sparse TF-IDF linear head captures sharp lexical/n-gram specificity, while the `SubwordMLP` EmbeddingBag + LayerNorm + GELU head learns non-linear combinations of morphemes. Combining both consistently outperformed every individual architecture on the held-out development set.
4. **Why `int8` Per-Row Quantization + Gzip?**  
   Compressing embedding and classifier matrices into per-row `int8` weights with `float16` scales reduces bundle size by ~4x (and ~7x with gzip) with negligible accuracy loss and sub-millisecond CPU inference.
