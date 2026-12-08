# Lipi — Project Progress & Engineering Log

**Tagline:** Understand India's Languages, Even When They're Not Written in Their Scripts.

## Environment & Infrastructure
- **Host:** HP EliteBook 725 G4, AMD PRO A12-9800B R7 (4 logical cores), 8 GB RAM (~7.43 GB usable), Windows 10 Pro 64-bit, CPU-only
- **Workspace:** `D:\lipi` (C: drive kept clean; caches under `D:\DevCache`)
- **Python Envs:**
  - `D:\lipi\.venv` (Python 3.13.2: PyTorch 2.13, scikit-learn 1.9.1, SciPy 1.18.1, NumPy 2.5.4, ONNX/ONNXRuntime 1.32, indic-transliteration, huggingface_hub, pyarrow)
  - `D:\lipi\.venv312` (Python 3.12.1: fasttext-wheel 0.9.2 for fastText baseline & IndicLID/GlotLID benchmark reproduction)
- **Node.js:** v22.16.0 / npm 10.9.2
- **GitHub:** Authenticated as `A35-777` (repo `A35-777/lipi` available)
- **Cloudflare:** Authenticated via MCP (`Toaringoel@gmail.com's Account`)
- **Product Hunt:** Authenticated via MCP (`arin_goel`)
- **Package Names:** `lipi-lid` (available on both npm and PyPI; `lipi` is already taken on both registries)
- **Pending Credentials (for publishing tomorrow):**
  - Hugging Face write token (`HF_TOKEN`)
  - npm auth (`npm adduser` / token)
  - PyPI token (`~/.pypirc` / `TWINE_PASSWORD`)

## Phase Tracker
- [x] Phase 1: Environment, hardware, CLI, MCP, and package-name inspection
- [x] Phase 2: Dataset license audit, acquisition, cleaning, deduplication, and leak-free splits
- [x] Phase 3: Synthetic romanization & code-mixing augmentation pipeline (Aksharantar + phonetic + informal variations)
- [x] Phase 4: Multi-architecture experiments on `dev.jsonl` (Romanized+English + Native Specialists)
- [ ] Phase 5: Rigorous comparative benchmarks on `test.jsonl` (vs `IndicLID-FTN`, `IndicLID-FTR`, `GlotLID-v4-small`, custom `fastText` baseline)
- [ ] Phase 6: Model optimization & int8 quantized weight export for Python + Browser/Node.js JS SDK
- [ ] Phase 7: JavaScript/TypeScript SDK (`lipi-lid`) + tests
- [ ] Phase 8: Python SDK (`lipi-lid`) + tests
- [ ] Phase 9: GitHub repository (`A35-777/lipi`), CI workflows, README, docs, and `v1.0.0` release
- [ ] Phase 10: Hugging Face model repo (`A35-777/lipi`) & Space
- [ ] Phase 11: Cloudflare Pages website (`lipi.pages.dev`) with live browser-side inference & QA
- [ ] Phase 12: Product Hunt launch kit & MCP draft preparation

## Processed Splits (`D:\lipi\data\processed\`)
- `train.jsonl`: **409,627** rows (`162,988` native, `220,661` romanized, `25,978` English)
- `dev.jsonl`: **33,746** rows (`21,267` native, `10,981` romanized, `1,498` English)
- `test.jsonl`: **25,520** rows (`12,523` native, `11,499` romanized, `1,498` English)
- `test_ood_native.jsonl`: **8,797** rows (IndicCorpV2 held-out native)
- `test_codemix.jsonl`: **723** rows (Filtered Dakshina Natural CodeMixed, deduplicated against train/dev)

## Dev-Set Experiment Results (`D:\lipi\experiments\experiment_log.json`)
### Romanized + English (`train=246,639`, `dev=12,479`, 23 classes)
| Experiment | All Acc | All Macro-F1 (23 cls*) | Core-12 Acc | Core-12 Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| `1_ComplementNB_Hash196k` | 0.9122 | 0.8021 | 0.9175 | 0.9280 |
| `4_FastCharCNN_k2-4_c32` (3 ep, 100k) | 0.7916 | 0.6178 | 0.8037 | 0.8188 |
| `2_HashTFIDF_LogLoss_a1e5` | 0.9433 | 0.8263 | 0.9478 | 0.9523 |
| `2_HashTFIDF_LogLoss_bal` | 0.9474 | 0.8309 | 0.9491 | 0.9558 |
| `2b_FNV1a_Linear_B131072_Cal` | 0.9479 | 0.8325 | 0.9525 | 0.9566 |
| `2b_FNV1a_Linear_B98304` | 0.9482 | 0.8321 | 0.9528 | 0.9568 |
| `3_SubwordMLP_B65536_D64` | 0.9501 | 0.8342 | 0.9519 | 0.9573 |
| `3_SubwordMLP_B98304_D96` | 0.9509 | 0.8338 | 0.9523 | 0.9583 |
| `2_HashTFIDF_LogLoss_a3e6` | 0.9520 | 0.8372 | 0.9550 | 0.9592 |
| **`5_Portable_MLP(0.50)_FNVLin(0.50)`** | **0.9542** | **0.8395** | **0.9569** | **0.9612** |
| `5_Hybrid_MLP55_HashLin45` | 0.9546 | 0.8397 | 0.9566 | 0.9612 |

*\*Note: `doi` and `sat` have 0 romanized samples in `dev.jsonl` (native-primary), which pulls 23-class macro average down by 2/23.*

### Native-Script Specialists (FNV-1a Linear, Dev)
- `Native-Bengali` (`bn, as, mni`): **0.9955 Acc**, **0.9938 Macro-F1** (`T=0.9`)
- `Native-Arabic` (`ur, sd, ks`): **0.9948 Acc**, **0.9950 Macro-F1** (`T=1.2`)
- `Native-Devanagari` (`hi, mr, ne, sa, mai, kok, brx, doi, ks`): **0.9299 Acc**, **0.9333 Macro-F1** (`T=1.0`) — resume tomorrow with Devanagari optimization + int8 export.

## Saved Checkpoints (`D:\lipi\experiments\`)
- `best_mlp_latn.pt` (`SubwordMLP_B65536_D64`)
- `fnv_linear_latn.joblib` (`FNV1a_Linear_B131072`)
- `best_linear_latn.joblib` (`HashTFIDF_LogLoss_a3e6`)
- `best_cnn_latn.pt` (`FastCharCNN_k2-4_c32`)
- `native_specialists.joblib` (`Devanagari`, `Bengali`, `Arabic`)
- `experiment_log.json`

## Resume Tomorrow
1. Optional Devanagari specialist tuning + qualitative spot check (`task-437` was cancelled cleanly on pause).
2. Run `eval_competitors.py` in `.venv312` (`fastText` baseline, `IndicLID-FTN`, `IndicLID-FTR`, `GlotLID-v4-small`) on `test.jsonl`, `test_ood_native.jsonl`, `test_codemix.jsonl`.
3. Export int8-quantized Lipi weights + build `packages/python` & `packages/javascript` SDKs with calibration, uncertainty, and code-mix detection.
4. Run unified reproducible benchmark (`benchmarks/results.json`, `per_language.csv`, `confusion_matrix.json`, `latency.json`).
5. Publish GitHub repo (`A35-777/lipi`), Cloudflare Pages site (`lipi.pages.dev`), Product Hunt launch kit, and HF/npm/PyPI releases (requesting tokens only when needed).
