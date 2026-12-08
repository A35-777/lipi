# Datasets, Provenance Audit & Licensing

All Lipi training and evaluation corpora are exclusively open, commercially permissive datasets (`CC0-1.0`, `MIT`, `Apache-2.0`, `CC-BY-4.0`). No restricted (`CC-BY-NC`, `CC-BY-SA`, or proprietary) dataset is used in training.

## Upstream Dataset Fairness & Quality Findings (v2.0.0 Audit)

During the Lipi Next data audit (`training/data_pipeline/build_next_splits.py`), two upstream label quality issues were identified and documented:

1. **AI4Bharat `Bhasha-Abhijnaanam` — Maithili (`mai`) English Labels:**
   `109 / 438` (`24.9%`) of the `romanized sentence` rows in `Bhasha-Abhijnaanam` Maithili contain English Wikipedia translations rather than romanized Maithili (e.g., *"The lack of transport infrastructure is a big drawback."* paired with Devanagari Maithili *"परिवहनक बुनियादी ढांचाक कमी एक टा बड़का कमी छैक ।"*).
   - **Action in Lipi Next:** Filtered out confirmed pure-English rows from `mai` training/dev splits, kept the historical `v1.0.0` `test.jsonl` immutable for reproducibility, and added a separate `test_bhasha_clean.jsonl` evaluation (`mai_f1` improved `50.88%` → `70.89%`).
2. **AI4Bharat `IndicCorpV2` — Konkani (`gom.txt` / `kok`) Marathi Contamination:**
   Inspection showed `19.3%` (`2,316 / 12,000`) of sampled `IndicCorpV2` Konkani lines contain exclusive Marathi function words (`आहे`, `नाही`, `झाली`, `म्हणून`) vs. `2.6%` Konkani markers (`आसा`, `म्हूण`, `ताका`).
   - **Action in Lipi Next:** Excluded `IndicCorpV2` `gom.txt` completely from `train_next` and replaced it with authentic Konkani books (`omdeep22/Konkani_books_corpus-v2`, MIT), lifting Romanized Konkani F1 from `63.87%` → `84.35%` and Native Konkani F1 from `88.42%` → `98.83%`.

## Complete Corpus Inventory

| Dataset | Role | License | Split Isolation |
| :--- | :--- | :--- | :--- |
| `ai4bharat/Bhasha-Abhijnaanam` | Core Native + Human Romanized (22 Indic) | `CC0-1.0` | Record-level SHA-1 70/15/15; `test` never in train |
| `cis-lmu/GlotCC-V1` | Filtered Web Romanized | `CC0-1.0` | Filtered spam/English; doc-level 70/15/15 |
| `ai4bharat/IndicCorpV2` | Native + En + Synth (`gom.txt` excluded in v2) | `CC0-1.0` | `ood_native` & `test` held out strictly |
| `ai4bharat/Aksharantar` | Transliteration Lexicons | `CC0-1.0` / `CC-BY-4.0` | Lexicon lookup only |
| `findnitai/english-to-hinglish` | Conversational Hinglish + En | `Apache-2.0` | Disjoint train/dev/test offsets |
| `Telugu-LLM-Labs/uonlp_culturaX_telugu_romanized_100k` | Web Telugu Romanized | `MIT` | Disjoint train/dev/test |
| `omdeep22/Konkani_books_corpus-v2` | Clean Devanagari Konkani | `MIT` | Train + Dev only (purged Marathi lines) |
| `abhiprd2000/Maithili_Sentiment_8K` | Conversational Maithili | `Apache-2.0` | `[0:25000]` train; `[55000:56500]` Native OOD test |
| `Bansal123/maithili-instruction-tuning` | Conversational Maithili | `MIT` | Train only |
| `Abhishekcr448/Hinglish-Everyday-Conversations-1M` | Natural Short Chat Hinglish | `MIT` | `[:10000]` train; `[35000:]` held-out OOD/Short test |
| `vishnu-n/Tanglish-Corpus-185k` | Social Tanglish | `CC-BY-4.0` | `[:10000]` train; `[80000:]` held-out Short test |
| `istiaqfuad/bangla-english-banglish-pairs` | Natural Banglish Chat | `CC-BY-4.0` | Train only (`10,000` streamed) |
| `Ayon128/Banglish-English` | Banglish + English (`train.csv` train / `test.csv` OOD) | `MIT` | Strict file split (`test.csv` = **0% train**) |
| `sifat-febo/banglish_bench` | Casual Short Banglish OOD | `Apache-2.0` | **Strict OOD Eval Only (0% in train)** |
| `zaltahir/roman-urdu-parl-clean` (`validation`) | Roman Urdu OOD | `Apache-2.0` | **Strict OOD Eval Only (0% in train)** |
| `vishnu-n/TanglishSTS` | Tanglish OOD | `CC-BY-4.0` | **Strict OOD Eval Only (0% in train)** |
| `Telugu-LLM-Labs/telugu_teknium_GPTeacher...` | Telugu Romanized OOD | `MIT` | **Strict OOD Eval Only (0% in train)** |
| `konkani/konkani-bench` | Goan Romi & Devanagari Konkani OOD | `MIT` | **Strict OOD Eval Only (0% in train)** |
| `CodeMixBench/CodeMixBench` (`lid_hineng`, `lid_mareng`, `lid_nepeng`) | Word/Span Code-Mix LID + OOD | `Apache-2.0` | Tweet-level SHA-1 split 50% train / 20% dev / 30% test |
| `user-anto/Filtered_Dakshina_Natural_CodeMixed` | Natural Code-Mixed Sentences | `MIT` | **Eval Only (0% in train, deduped against train/dev)** |
