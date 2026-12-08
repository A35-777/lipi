# Datasets & Licensing

Lipi is trained exclusively on open, commercially permissive datasets. All data processing scripts (`training/datasets/acquire_data.py`, `training/preprocessing/clean_and_split.py`, `training/preprocessing/rebalance_splits.py`) enforce strict deduplication and record-level split isolation so that native and romanized forms of the same underlying sentence never cross between train, dev, and test splits.

## Training & Evaluation Corpora

| Dataset | Source | License | Usage in Lipi |
| :--- | :--- | :--- | :--- |
| **Bhasha-Abhijnaanam** | AI4Bharat | CC0-1.0 (Public Domain) | Core native & human-romanized Indic dataset across 22 Indian languages (70% train / 15% dev / 15% test split at the sentence-record level) |
| **GlotCC-V1** | CIS-LMU | CC0-1.0 (Public Domain) | Filtered web-crawled romanized Indian language segments (strict spam, English-leakage, and SFW filters applied) |
| **IndicCorpV2** | AI4Bharat | CC0-1.0 (Public Domain) | Clean native-script Indic sentences + English corpus + OOD native evaluation split + base sentences for synthetic romanization |
| **Aksharantar** | AI4Bharat | CC0-1.0 (mined) / CC-BY-4.0 (manual) | Word-level transliteration lexicons (up to 45k words per language) used for multi-variant synthetic romanization |
| **english-to-hinglish** | Community (`findnitai`) | Apache-2.0 | Conversational Hinglish training/dev/test splits |
| **CulturaX Telugu Romanized** | Telugu-LLM-Labs | MIT | Web-domain romanized Telugu sentences |
| **Filtered Dakshina Natural CodeMixed** | Community (`user-anto`) | MIT | Unseen natural code-mixed evaluation set (`bn, hi, kn, mr, ta, te`), deduplicated against all train/dev sentences |

## Competitor Models (Evaluated Only, Never Used in Training)
- `ai4bharat/IndicLID-FTN` (MIT)
- `ai4bharat/IndicLID-FTR`
- `cis-lmu/glotlid` (`model_v4_small.ftz`)
