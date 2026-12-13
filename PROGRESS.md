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

---

## Lipi Next (`v2.0.0`) Upgrade Summary (2026-12-08)

- **Immutable v1.0.0 Archive:** `model/v1.0.0/` and `benchmarks/v1.0.0/` preserved unchanged alongside git tag `v1.0.0`.
- **Root-Cause Audits & Data Repairs:**
  - `Bhasha-Abhijnaanam` `mai` (`109/438`, `24.9%` pure-English misannotations in romanized field) cleaned (`23` corrupted test rows separated into `test_bhasha_clean.jsonl`) and enriched with permissive `MIT`/`Apache-2.0` Maithili corpora.
  - `IndicCorpV2` `gom.txt` (`19.3%` Marathi markers vs `2.6%` Konkani) excluded from training and replaced with MIT-licensed Devanagari Konkani corpus + `konkani-bench` OOD.
- **Upgraded Zero-Leakage Splits (`data/next/`):** `train_next.jsonl` (`496,371`), `dev_next.jsonl` (`34,129`), `test_bhasha_clean.jsonl` (`25,497`), `test_strict_ood.jsonl` (`5,681`), `test_short_messages.jsonl` (`2,786`), `cm_span_train.jsonl` (`17,111`), `cm_span_dev.jsonl` (`681`), `cm_span_test.jsonl` (`1,022`), `leak_report = 0`.
- **Exported Bundle (`model/next/weights/lipi-next-v2.bin.gz`):** `10,008,720 B` (`9.545 MiB` / `10.009 MB` compressed; `14.051 MiB` / `14.733 MB` raw), `13,430,879` trainable params (Dual-Bag SubwordMLP `6.58M`, Wide-Linear `262k` `5.51M`, Contextual Span Tagger `65.5k`, Dual Native Specialists `1.28M`).
- **Final Benchmarks (`benchmarks/next/results.json` & `benchmarks/comparisons/v1_vs_next.json`):**
  - `overall_test` (`25,520`): **`97.68%`** (vs v1 `97.16%`)
  - `bhasha_clean_rom` (`12,974`): **`96.29%`** (`kok` F1 `84.35%` vs `63.87%`, `mai` F1 `70.89%` vs `50.88%`)
  - `strict_ood_rom_all` (`3,981`): **`89.43%`** (+16.38 pp over v1 `73.05%`, vs `fastText` `62.30%`, `IndicLID-FTR` `53.96%`, `GlotLID` `29.92%`)
  - `short_messages_rom` (`1,952` <=4w): **`77.36%`** (`85.13%` selective accuracy vs v1 `72.18%`)
  - `codemix_dakshina` (`723`): **`95.44%`** (+18.53 pp over v1 `76.90%`)
  - `cm_span_test` (`1,022` tweets / `11,790` tokens): **`96.50%` Macro Span-F1** (`96.61%` token acc vs heuristic `58.47%`)
  - `native_bhasha` (`12,523`): **`99.31%`**; `strict_ood_native` (`1,700`): **`99.94%`**
  - CPU Latency: `2.77 ms` avg (`396.7 docs/sec`)
- **SDKs, Distributions & Website (Published & Verified):**
  - **GitHub (`lipi-next` & `v2.0.0` release):** https://github.com/A35-777/lipi/releases/tag/v2.0.0 (CI green across Python `3.10–3.13` and Node `20, 22`)
  - **Cloudflare Pages:** https://lipi-7h0.pages.dev/ (verified desktop + mobile QA)
  - **PyPI (`lipi-lid==2.0.0`):** https://pypi.org/project/lipi-lid/ (verified clean venv install)
  - **npm (`lipi-lid@2.0.0`):** https://www.npmjs.com/package/lipi-lid (verified clean ESM/CJS install)
  - **Hugging Face Model:** https://huggingface.co/A35-777/Lipi_AI (public `HTTP 200`, `10,008,720 B` weights + config + metadata + model card)
  - **Launch Kit:** `docs/product_hunt_launch.md` staged for maker confirmation.

---

## Lipi SDK `v2.0.1` Release Summary (2026-12-13)

- **Python & JS SDKs (`lipi-lid` `2.0.1`, preserving `Lipi Next v2.0.0` weights):**
  - Added zero-dependency Python CLI (`lipi` / `python -m lipi`), runnable `examples/`, issue templates, strict bundle/batch validation guards, and the cross-SDK mixed-script native segment tagging fix.
  - Updated model cards, `CHANGELOG.md`, `CITATION.cff`, `docs/benchmarks.md` (`pyarrow` prerequisite + author-reported attribution), and `website/` playground UX fixes.
- **Published & Verified:**
  - **GitHub (`v2.0.1`):** https://github.com/A35-777/lipi/releases/tag/v2.0.1
  - **PyPI (`lipi-lid==2.0.1`):** https://pypi.org/project/lipi-lid/2.0.1/
  - **npm (`lipi-lid@2.0.1`):** https://www.npmjs.com/package/lipi-lid
  - **Cloudflare Pages:** https://lipi-7h0.pages.dev/
  - **Hugging Face Model Card:** https://huggingface.co/A35-777/Lipi_AI (`13,430,879` parameters & `v2.0.1` SDK quickstart synced)
