"""Train and evaluate fastText baseline + external baselines (IndicLID, GlotLID) on identical test sets.

Runs inside D:\\lipi\\.venv312 (Python 3.12 + fasttext-wheel).
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import fasttext
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.languages import ALL_CODES, LANG_BY_CODE, LANG_BY_ISO3

DATA_PROC = ROOT / "data" / "processed"
EXP_DIR = ROOT / "experiments"
BENCH_DIR = ROOT / "benchmarks"
BENCH_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f]


def write_fasttext_file(rows: List[dict], out_path: Path) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            txt = r["text"].replace("\n", " ").replace("\r", " ").strip()
            if txt:
                f.write(f"__label__{r['lang']} {txt}\n")


def find_hf_snapshot_file(repo_slug: str, filename: str) -> Path:
    base = Path(r"D:\DevCache\hf\hub") / f"models--{repo_slug.replace('/', '--')}" / "snapshots"
    for snap in base.iterdir():
        cand = snap / filename
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not find {repo_slug}/{filename} in {base}")


def map_indiclid_label(lbl: str) -> str:
    # e.g. __label__hin_Latn -> hin -> hi
    clean = lbl.replace("__label__", "")
    iso3 = clean.split("_")[0]
    if iso3 in LANG_BY_ISO3:
        return LANG_BY_ISO3[iso3].code
    return "other"


def map_glotlid_label(lbl: str) -> str:
    # e.g. __label__hin_Latn or __label__hin -> hi
    clean = lbl.replace("__label__", "")
    iso3 = clean.split("_")[0]
    if iso3 == "pes":
        return "other"
    if iso3 in LANG_BY_ISO3:
        return LANG_BY_ISO3[iso3].code
    return "other"


def measure_model_on_rows(
    model,
    rows: List[dict],
    label_mapper,
    name: str,
    max_latency_samples: int = 1000,
) -> dict:
    texts = [r["text"].replace("\n", " ").strip() for r in rows]
    y_true = [r["lang"] for r in rows]
    y_pred: List[str] = []

    latencies_ms: List[float] = []
    for idx, t in enumerate(texts):
        if idx < max_latency_samples:
            t0 = time.perf_counter()
            lbls, _ = model.predict(t, k=1)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        else:
            lbls, _ = model.predict(t, k=1)
        y_pred.append(label_mapper(lbls[0]) if lbls else "other")

    present_labels = sorted(set(y_true))
    core_labels = [l for l in present_labels if l in LANG_BY_CODE and LANG_BY_CODE[l].tier == 1]

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)
    core_idx = [i for i, y in enumerate(y_true) if y in core_labels]
    core_acc = accuracy_score([y_true[i] for i in core_idx], [y_pred[i] for i in core_idx]) if core_idx else 0.0
    core_f1 = f1_score([y_true[i] for i in core_idx], [y_pred[i] for i in core_idx], labels=core_labels, average="macro", zero_division=0) if core_idx else 0.0

    # Short messages (<= 5 words)
    short_idx = [i for i, t in enumerate(texts) if len(t.split()) <= 5]
    short_acc = accuracy_score([y_true[i] for i in short_idx], [y_pred[i] for i in short_idx]) if short_idx else 0.0

    return {
        "name": name,
        "count": len(rows),
        "accuracy": round(float(acc), 5),
        "macro_f1": round(float(macro_f1), 5),
        "core12_accuracy": round(float(core_acc), 5),
        "core12_macro_f1": round(float(core_f1), 5),
        "short_msg_accuracy": round(float(short_acc), 5),
        "avg_latency_ms": round(float(np.mean(latencies_ms)), 4) if latencies_ms else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 4) if latencies_ms else 0.0,
    }


def main() -> None:
    train_rows = load_jsonl(DATA_PROC / "train.jsonl")
    dev_rows = load_jsonl(DATA_PROC / "dev.jsonl")
    test_rows = load_jsonl(DATA_PROC / "test.jsonl")
    test_cm = load_jsonl(DATA_PROC / "test_codemix.jsonl")
    test_ood = load_jsonl(DATA_PROC / "test_ood_native.jsonl")

    test_rom = [r for r in test_rows if r["script_type"] in ("romanized", "english")]
    test_nat = [r for r in test_rows if r["script_type"] == "native"]
    test_bhasha_rom = [r for r in test_rom if r["source"].startswith("bhasha_")]
    test_web_rom = [r for r in test_rom if not r["source"].startswith("bhasha_") and r["lang"] != "en"]

    results = {}

    # 1. Train & evaluate custom fastText baseline (on Latin train -> Latin test)
    tr_lat = [r for r in train_rows if r["script_type"] in ("romanized", "english")]
    ft_train_file = EXP_DIR / "ft_train_latn.txt"
    write_fasttext_file(tr_lat, ft_train_file)

    print("[fastText baseline] Training fastText supervised on Latin train...")
    ft_model = fasttext.train_supervised(
        input=str(ft_train_file),
        lr=0.4,
        epoch=12,
        wordNgrams=2,
        minn=2,
        maxn=5,
        dim=64,
        bucket=300000,
        loss="softmax",
        thread=4,
    )
    ft_bin = EXP_DIR / "baseline_fasttext_latn.bin"
    ft_model.save_model(str(ft_bin))
    ft_size_mb = round(ft_bin.stat().st_size / (1024 * 1024), 2)

    results["fastText_baseline_latn"] = {
        "model_size_mb": ft_size_mb,
        "test_romanized_all": measure_model_on_rows(ft_model, test_rom, lambda x: x.replace("__label__", ""), "fastText_baseline (Romanized+En)"),
        "test_bhasha_romanized": measure_model_on_rows(ft_model, test_bhasha_rom, lambda x: x.replace("__label__", ""), "fastText_baseline (Bhasha Rom)"),
        "test_codemix": measure_model_on_rows(ft_model, test_cm, lambda x: x.replace("__label__", ""), "fastText_baseline (CodeMix)"),
    }
    del ft_model
    gc.collect()

    # 2. Evaluate AI4Bharat IndicLID-FTR (Romanized)
    ftr_path = find_hf_snapshot_file("ai4bharat/IndicLID-FTR", "model_baseline_roman.bin")
    print(f"[IndicLID-FTR] Evaluating {ftr_path}...")
    ftr = fasttext.load_model(str(ftr_path))
    results["IndicLID_FTR"] = {
        "model_size_mb": round(ftr_path.stat().st_size / (1024 * 1024), 2),
        "test_romanized_all": measure_model_on_rows(ftr, test_rom, map_indiclid_label, "IndicLID-FTR (Romanized+En)"),
        "test_bhasha_romanized": measure_model_on_rows(ftr, test_bhasha_rom, map_indiclid_label, "IndicLID-FTR (Bhasha Rom)"),
        "test_web_romanized": measure_model_on_rows(ftr, test_web_rom, map_indiclid_label, "IndicLID-FTR (Web/OOD Rom)"),
        "test_codemix": measure_model_on_rows(ftr, test_cm, map_indiclid_label, "IndicLID-FTR (CodeMix)"),
    }
    del ftr
    gc.collect()

    # 3. Evaluate AI4Bharat IndicLID-FTN (Native)
    ftn_path = find_hf_snapshot_file("ai4bharat/IndicLID-FTN", "model_baseline_roman.bin")
    print(f"[IndicLID-FTN] Evaluating {ftn_path}...")
    ftn = fasttext.load_model(str(ftn_path))
    results["IndicLID_FTN"] = {
        "model_size_mb": round(ftn_path.stat().st_size / (1024 * 1024), 2),
        "test_native": measure_model_on_rows(ftn, test_nat, map_indiclid_label, "IndicLID-FTN (Native)"),
        "test_ood_native": measure_model_on_rows(ftn, test_ood, map_indiclid_label, "IndicLID-FTN (IndicCorp OOD Native)"),
    }
    del ftn
    gc.collect()

    # 4. Evaluate GlotLID v4 small
    glot_path = find_hf_snapshot_file("cis-lmu/glotlid", "model_v4_small.ftz")
    print(f"[GlotLID-v4-small] Evaluating {glot_path}...")
    glot = fasttext.load_model(str(glot_path))
    results["GlotLID_v4_small"] = {
        "model_size_mb": round(glot_path.stat().st_size / (1024 * 1024), 2),
        "test_romanized_all": measure_model_on_rows(glot, test_rom, map_glotlid_label, "GlotLID-v4-small (Romanized+En)"),
        "test_native": measure_model_on_rows(glot, test_nat, map_glotlid_label, "GlotLID-v4-small (Native)"),
        "test_codemix": measure_model_on_rows(glot, test_cm, map_glotlid_label, "GlotLID-v4-small (CodeMix)"),
    }
    del glot
    gc.collect()

    out_path = BENCH_DIR / "competitors.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[eval_competitors] Saved competitor results -> {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
