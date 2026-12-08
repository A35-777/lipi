"""Evaluate IndicLID-FTR, GlotLID-v4-small, and custom fastText baseline on Strict OOD and Short Messages.

Runs in D:\\lipi\\.venv312 (Python 3.12 + fasttext-wheel).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import fasttext
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.eval_competitors import find_hf_snapshot_file, map_glotlid_label, map_indiclid_label
from training.languages import LANG_BY_CODE

DATA_NEXT = ROOT / "data" / "next"
DATA_PROC = ROOT / "data" / "processed"
EXP_DIR = ROOT / "experiments"
BENCH_COMP = ROOT / "benchmarks" / "comparisons"
BENCH_COMP.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def eval_ft_model(model, rows: List[dict], mapper, supported_filter: set | None = None) -> dict:
    sub = [r for r in rows if (supported_filter is None or r["lang"] in supported_filter)]
    texts = [r["text"].replace("\n", " ").strip() for r in sub]
    y_true = [r["lang"] for r in sub]
    y_pred: List[str] = []
    lats: List[float] = []

    for i, t in enumerate(texts):
        t0 = time.perf_counter()
        lbls, _ = model.predict(t, k=1)
        dt = (time.perf_counter() - t0) * 1000.0
        if i < 1000:
            lats.append(dt)
        y_pred.append(mapper(lbls[0]) if lbls else "other")

    present = sorted(set(y_true))
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
    prec, rec, f1s, sup = precision_recall_fscore_support(y_true, y_pred, labels=present, zero_division=0)
    per_lang = {
        present[i]: {"precision": round(float(prec[i]), 5), "recall": round(float(rec[i]), 5), "f1": round(float(f1s[i]), 5), "support": int(sup[i])}
        for i in range(len(present))
    }
    return {
        "count": len(sub),
        "classes": len(present),
        "accuracy": round(float(acc), 5),
        "macro_f1": round(float(mf1), 5),
        "avg_latency_ms": round(float(np.mean(lats)), 4) if lats else 0.0,
        "per_language": per_lang,
    }


def main() -> None:
    strict_ood = load_jsonl(DATA_NEXT / "test_strict_ood.jsonl")
    ood_rom = [r for r in strict_ood if r["script_type"] in ("romanized", "english")]
    ood_nat = [r for r in strict_ood if r["script_type"] == "native"]

    short_rows = load_jsonl(DATA_NEXT / "test_short_messages.jsonl")
    short_rom = [r for r in short_rows if r["script_type"] in ("romanized", "english")]

    clean_bhasha = load_jsonl(DATA_NEXT / "test_bhasha_clean.jsonl")
    clean_bhasha_rom = [r for r in clean_bhasha if r["script_type"] in ("romanized", "english")]

    # Common supported romanized set across IndicLID-FTR / GlotLID / Lipi (all IndicLID-FTR supports Indic + en; note IndicLID-FTR doesn't train 'en' well or labels en as eng/other)
    ft_bin = EXP_DIR / "baseline_fasttext_latn.bin"
    ftr_bin = find_hf_snapshot_file("ai4bharat/IndicLID-FTR", "model_baseline_roman.bin")
    ftn_bin = find_hf_snapshot_file("ai4bharat/IndicLID-FTN", "model_baseline_roman.bin")
    glot_bin = find_hf_snapshot_file("cis-lmu/glotlid", "model_v4_small.ftz")

    out = {}
    for name, bin_path, mapper in [
        ("fastText_baseline_latn", ft_bin, lambda x: x.replace("__label__", "")),
        ("IndicLID_FTR", ftr_bin, map_indiclid_label),
        ("GlotLID_v4_small", glot_bin, map_glotlid_label),
    ]:
        print(f"[eval_comp_next] Loading {name} ({bin_path.stat().st_size/1048576:.2f} MiB)...", flush=True)
        m = fasttext.load_model(str(bin_path))
        size_mib = round(bin_path.stat().st_size / 1048576, 3)
        size_mb = round(bin_path.stat().st_size / 1000000, 3)
        res_ood_all = eval_ft_model(m, ood_rom, mapper)
        res_ood_indic = eval_ft_model(m, [r for r in ood_rom if r["lang"] != "en"], mapper)
        res_short_rom = eval_ft_model(m, short_rom, mapper)
        res_clean_bh = eval_ft_model(m, clean_bhasha_rom, mapper)
        out[name] = {
            "size_mib": size_mib,
            "size_mb": size_mb,
            "strict_ood_rom_all": res_ood_all,
            "strict_ood_rom_indic_only": res_ood_indic,
            "short_messages_rom": res_short_rom,
            "bhasha_clean_rom": res_clean_bh,
        }
        if name == "GlotLID_v4_small":
            out[name]["strict_ood_native"] = eval_ft_model(m, ood_nat, mapper)
        del m

    print("[eval_comp_next] Loading IndicLID_FTN...", flush=True)
    ftn = fasttext.load_model(str(ftn_bin))
    out["IndicLID_FTN"] = {
        "size_mib": round(ftn_bin.stat().st_size / 1048576, 3),
        "size_mb": round(ftn_bin.stat().st_size / 1000000, 3),
        "strict_ood_native": eval_ft_model(ftn, ood_nat, map_indiclid_label),
    }

    (BENCH_COMP / "competitors_next.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[eval_comp_next] Saved benchmarks/comparisons/competitors_next.json!", flush=True)


if __name__ == "__main__":
    main()
