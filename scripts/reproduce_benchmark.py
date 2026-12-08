"""Reproducible end-to-end benchmark for Lipi v1.0.0 and external baselines.

Generates:
- benchmarks/results.json
- benchmarks/per_language.csv
- benchmarks/confusion_matrix.json
- benchmarks/latency.json
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import psutil
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "python" / "src"))
sys.path.insert(0, str(ROOT))

from lipi import Lipi
from training.languages import LANG_BY_CODE

DATA_PROC = ROOT / "data" / "processed"
BENCH_DIR = ROOT / "benchmarks"
BENCH_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f]


def eval_subset(detector: Lipi, rows: List[dict], subset_name: str, compute_latency: bool = False) -> dict:
    y_true = [r["lang"] for r in rows]
    y_pred: List[str] = []
    latencies: List[float] = []

    for i, r in enumerate(rows):
        t0 = time.perf_counter()
        res = detector.detect(r["text"])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if compute_latency or i < 1500:
            latencies.append(dt_ms)
        y_pred.append(res.language)

    present = sorted(set(y_true))
    core_present = [l for l in present if l in LANG_BY_CODE and LANG_BY_CODE[l].tier == 1]

    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
    wf1 = f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)

    core_idx = [i for i, y in enumerate(y_true) if y in core_present]
    core_acc = accuracy_score([y_true[i] for i in core_idx], [y_pred[i] for i in core_idx]) if core_idx else 0.0
    core_f1 = f1_score([y_true[i] for i in core_idx], [y_pred[i] for i in core_idx], labels=core_present, average="macro", zero_division=0) if core_idx else 0.0

    short_idx = [i for i, r in enumerate(rows) if len(r["text"].split()) <= 5]
    long_idx = [i for i, r in enumerate(rows) if len(r["text"].split()) >= 12]
    short_acc = accuracy_score([y_true[i] for i in short_idx], [y_pred[i] for i in short_idx]) if short_idx else 0.0
    long_acc = accuracy_score([y_true[i] for i in long_idx], [y_pred[i] for i in long_idx]) if long_idx else 0.0

    return {
        "subset": subset_name,
        "count": len(rows),
        "classes_evaluated": len(present),
        "accuracy": round(float(acc), 5),
        "macro_f1": round(float(mf1), 5),
        "weighted_f1": round(float(wf1), 5),
        "core12_accuracy": round(float(core_acc), 5),
        "core12_macro_f1": round(float(core_f1), 5),
        "short_msg_accuracy": round(float(short_acc), 5),
        "short_msg_count": len(short_idx),
        "long_msg_accuracy": round(float(long_acc), 5),
        "long_msg_count": len(long_idx),
        "avg_latency_ms": round(float(np.mean(latencies)), 4) if latencies else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 4) if latencies else 0.0,
        "_y_true": y_true,
        "_y_pred": y_pred,
    }


def main() -> None:
    proc = psutil.Process()
    rss_before = proc.memory_info().rss / (1024 * 1024)
    weights_path = ROOT / "model" / "weights" / "lipi-v1.bin.gz"
    t_load0 = time.perf_counter()
    detector = Lipi.load(weights_path)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    rss_after = proc.memory_info().rss / (1024 * 1024)

    test_rows = load_jsonl(DATA_PROC / "test.jsonl")
    test_ood = load_jsonl(DATA_PROC / "test_ood_native.jsonl")
    test_cm = load_jsonl(DATA_PROC / "test_codemix.jsonl")

    test_rom = [r for r in test_rows if r["script_type"] in ("romanized", "english")]
    test_rom_only = [r for r in test_rows if r["script_type"] == "romanized"]
    test_en = [r for r in test_rows if r["script_type"] == "english"]
    test_nat = [r for r in test_rows if r["script_type"] == "native"]
    test_bhasha_rom = [r for r in test_rom if r["source"].startswith("bhasha_")]
    test_web_rom = [r for r in test_rom if not r["source"].startswith("bhasha_") and r["lang"] != "en"]

    subsets = {
        "overall_test": eval_subset(detector, test_rows, "Overall Test (Native + Romanized + En)"),
        "romanized_plus_en": eval_subset(detector, test_rom, "Romanized + English", compute_latency=True),
        "romanized_indic_only": eval_subset(detector, test_rom_only, "Romanized Indic Only"),
        "bhasha_romanized": eval_subset(detector, test_bhasha_rom, "Bhasha-Abhijnaanam Romanized"),
        "web_conversational_romanized": eval_subset(detector, test_web_rom, "Web/Conversational Romanized (GlotCC+Hinglish+CulturaX)"),
        "english": eval_subset(detector, test_en, "English"),
        "native_bhasha": eval_subset(detector, test_nat, "Native Script (Bhasha Test)"),
        "native_ood_indiccorp": eval_subset(detector, test_ood, "Native Script (IndicCorpV2 OOD)"),
        "codemix_dakshina": eval_subset(detector, test_cm, "Natural Code-Mixed (Unseen Dakshina)"),
    }

    # Ambiguous pair evaluations on test_rom
    pair_specs = [
        ("hi_vs_ur", {"hi", "ur"}),
        ("hi_vs_mr", {"hi", "mr"}),
        ("pa_vs_sd", {"pa", "sd"}),
        ("bn_vs_as", {"bn", "as"}),
        ("ta_vs_ml", {"ta", "ml"}),
    ]
    ambiguous_eval = {}
    for pname, pset in pair_specs:
        pair_rows = [r for r in test_rom if r["lang"] in pset]
        if pair_rows:
            sub_res = eval_subset(detector, pair_rows, pname)
            sub_res.pop("_y_true", None)
            sub_res.pop("_y_pred", None)
            ambiguous_eval[pname] = sub_res

    # Per-language CSV (Romanized+En AND Native separately)
    per_lang_rows = []
    for split_label, sub in [("romanized_plus_en", subsets["romanized_plus_en"]), ("native_bhasha", subsets["native_bhasha"])]:
        yt, yp = sub["_y_true"], sub["_y_pred"]
        lbls = sorted(set(yt))
        prec, rec, f1s, sup = precision_recall_fscore_support(yt, yp, labels=lbls, zero_division=0)
        for i, l in enumerate(lbls):
            per_lang_rows.append({
                "split": split_label,
                "language": l,
                "name": LANG_BY_CODE[l].name if l in LANG_BY_CODE else l,
                "precision": round(float(prec[i]), 5),
                "recall": round(float(rec[i]), 5),
                "f1": round(float(f1s[i]), 5),
                "support": int(sup[i]),
            })

    with open(BENCH_DIR / "per_language.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "language", "name", "precision", "recall", "f1", "support"])
        writer.writeheader()
        writer.writerows(per_lang_rows)

    # Confusion matrix for Romanized + En
    rom_sub = subsets["romanized_plus_en"]
    cm_labels = sorted(set(rom_sub["_y_true"]))
    cm = confusion_matrix(rom_sub["_y_true"], rom_sub["_y_pred"], labels=cm_labels).tolist()
    with open(BENCH_DIR / "confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump({"split": "romanized_plus_en", "labels": cm_labels, "matrix": cm}, f, indent=2)

    # Strip internal prediction arrays before saving results.json
    clean_subsets = {}
    for k, v in subsets.items():
        clean_subsets[k] = {kk: vv for kk, vv in v.items() if not kk.startswith("_")}

    # Latency benchmark (1,000 single calls + batch of 256)
    sample_texts = [r["text"] for r in test_rom[:1000]]
    single_times = []
    for t in sample_texts:
        t0 = time.perf_counter()
        detector.detect(t)
        single_times.append((time.perf_counter() - t0) * 1000.0)
    t_b0 = time.perf_counter()
    detector.detect_batch(sample_texts[:256])
    batch_256_ms = (time.perf_counter() - t_b0) * 1000.0

    latency_info = {
        "model_load_ms": round(load_ms, 2),
        "weights_compressed_mb": round(weights_path.stat().st_size / (1024 * 1024), 3),
        "memory_delta_mb": round(max(0.0, rss_after - rss_before), 2),
        "single_avg_ms": round(float(np.mean(single_times)), 4),
        "single_p50_ms": round(float(np.percentile(single_times, 50)), 4),
        "single_p95_ms": round(float(np.percentile(single_times, 95)), 4),
        "batch_256_total_ms": round(batch_256_ms, 2),
        "throughput_docs_per_sec": round(256.0 / (batch_256_ms / 1000.0), 1),
    }
    with open(BENCH_DIR / "latency.json", "w", encoding="utf-8") as f:
        json.dump(latency_info, f, indent=2)

    # Merge competitor results if present
    comp_path = BENCH_DIR / "competitors.json"
    competitors = json.loads(comp_path.read_text(encoding="utf-8")) if comp_path.exists() else {}

    final_results = {
        "lipi_version": "1.0.0",
        "lipi_subsets": clean_subsets,
        "ambiguous_pairs": ambiguous_eval,
        "latency": latency_info,
        "competitors": competitors,
    }
    with open(BENCH_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)

    print("\n=== LIPI v1.0.0 BENCHMARK SUMMARY ===")
    for k, v in clean_subsets.items():
        print(f"  {k:32s} | n={v['count']:5d} | Acc={v['accuracy']:.4f} | MacroF1={v['macro_f1']:.4f} | Core12={v['core12_accuracy']:.4f}/{v['core12_macro_f1']:.4f}")
    print("\n=== LATENCY & FOOTPRINT ===")
    print(json.dumps(latency_info, indent=2))


if __name__ == "__main__":
    main()
