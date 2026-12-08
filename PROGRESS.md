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
- **Pending User Credentials / Final Publish Approval:**
  - Hugging Face write token (`HF_TOKEN`) -> upload `model/` to `A35-777/lipi` and `demo/hf_space/` to Hugging Face Spaces
  - npm auth (`npm adduser` / `NPM_TOKEN`) -> `npm publish --access public` in `packages/javascript`
  - PyPI token (`~/.pypirc` / `TWINE_PASSWORD`) -> `twine upload dist/*` in `packages/python`
  - Product Hunt launch date & submission approval -> unscheduled draft created at `https://www.producthunt.com/posts/lipi-2/edit` (`launch_id: 1350019`)

## Phase Tracker
- [x] Phase 1: Environment, hardware, CLI, MCP, and package-name inspection
- [x] Phase 2: Dataset license audit, acquisition, cleaning, deduplication, and leak-free splits
- [x] Phase 3: Synthetic romanization & code-mixing augmentation pipeline (Aksharantar + phonetic + informal variations)
- [x] Phase 4: Multi-architecture experiments on `dev.jsonl` (Romanized+English + Native Specialists)
- [x] Phase 5: Rigorous comparative benchmarks on `test.jsonl` (vs `IndicLID-FTN`, `IndicLID-FTR`, `GlotLID-v4-small`, custom `fastText` baseline)
- [x] Phase 6: Model optimization & int8 quantized weight export (`lipi-v1.bin.gz`, 5.909 MB compressed)
- [x] Phase 7: JavaScript/TypeScript SDK (`lipi-lid`, Browser + Node.js) built & tested (`npm test`, `npm pack`)
- [x] Phase 8: Python SDK (`lipi-lid`) built & tested (`pytest tests/python`, wheel/sdist built)
- [x] Phase 9: GitHub repository (`https://github.com/A35-777/lipi`), CI workflows, README, docs, and `v1.0.0` release
- [x] Phase 10 (Prepared): Hugging Face Space files (`demo/hf_space/`) & `model/model_card.md` ready; awaits `HF_TOKEN`
- [x] Phase 11: Cloudflare Pages website (`https://lipi-7h0.pages.dev`) deployed with live offline inference & desktop/mobile browser QA passed
- [x] Phase 12 (Prepared): Product Hunt launch kit (`docs/product_hunt_launch.md`) & unscheduled draft (`launch_id: 1350019`) with thumbnail + 4 gallery assets; awaits explicit user launch-date/submit approval

## Processed Splits (`D:\lipi\data\processed\`)
- `train.jsonl`: **407,149** rows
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

## Final Test Benchmark Summary (`D:\lipi\benchmarks\results.json`)
- **Overall Test (`25,520` rows, 23 classes):** `0.97159` Acc (`0.96770` Macro-F1; Core-12 `0.97171` Acc / `0.97597` Macro-F1)
- **Romanized + English (`12,997` rows, 21 classes):** **0.95507 Acc** (`0.92111` Macro-F1; Core-12 **0.95822** Acc / **0.96256** Macro-F1)
  - vs `IndicLID-FTR` (`269.35 MB`): `0.70439` Acc (`+25.07 pp`)
  - vs `GlotLID-v4-small` (`33.71 MB`): `0.73325` Acc (`+22.18 pp`)
  - vs `fastText` baseline (`287.09 MB`): `0.91236` Acc (`+4.27 pp`)
- **Native Bhasha (`12,523` rows, 22 classes):** **0.98874 Acc** (`0.98528` Macro-F1)
- **Native OOD IndicCorpV2 (`8,797` rows, 22 classes):** **0.96487 Acc** (`0.96530` Macro-F1)
- **Latency & Footprint (`lipi-v1.bin.gz`):** `5.909 MB` compressed, `154.44 ms` load, `2.125 ms` avg CPU (`2.976 ms` P95), `486.8 docs/sec` batch-256.
