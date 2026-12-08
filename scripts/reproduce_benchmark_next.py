"""Reproducible unified benchmark suite for Lipi Next (v2.0.0) vs Lipi v1.0.0 and external baselines.

Evaluates 4 distinct benchmark categories:
1. Original v1.0.0 Benchmarks (+ cleaned Bhasha Maithili diagnostic)
2. Strict Zero-Exposure External OOD Benchmark (data/next/test_strict_ood.jsonl)
3. Dedicated Short-Text Benchmark (data/next/test_short_messages.jsonl)
4. Code-Mixed Sentence (test_codemix.jsonl) & Word-Level Span Benchmark (data/next/cm_span_test.jsonl)

Generates:
- benchmarks/next/results.json
- benchmarks/next/per_language.csv
- benchmarks/next/confusion_matrix.json
- benchmarks/next/latency.json
- benchmarks/comparisons/v1_vs_next.json
- benchmarks/comparisons/accuracy_vs_size.png
- benchmarks/comparisons/v1_vs_next_comparison.png
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import psutil
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "python" / "src"))
sys.path.insert(0, str(ROOT))

from lipi import Lipi
from training.experiments.train_span_tagger import V1_EN_MARKERS, _CLEAN_TOK_RE, clean_word, is_other_token
from training.languages import LANG_BY_CODE

DATA_PROC = ROOT / "data" / "processed"
DATA_NEXT = ROOT / "data" / "next"
BENCH_NEXT = ROOT / "benchmarks" / "next"
BENCH_COMP = ROOT / "benchmarks" / "comparisons"
BENCH_NEXT.mkdir(parents=True, exist_ok=True)
BENCH_COMP.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def compute_ece_from_confs(confs: List[float], correct: List[int], n_bins: int = 10) -> float:
    c = np.array(confs, dtype=np.float32)
    y = np.array(correct, dtype=np.float32)
    n = len(c)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (c >= lo) & (c < hi if b < n_bins - 1 else c <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(y[mask].mean()) - float(c[mask].mean()))
    return round(float(ece), 5)


def eval_detector(detector: Lipi, rows: List[dict], name: str, track_latency: bool = False) -> dict:
    y_true = [r["lang"] for r in rows]
    y_pred: List[str] = []
    confs: List[float] = []
    uncertains: List[bool] = []
    lats: List[float] = []

    for i, r in enumerate(rows):
        t0 = time.perf_counter()
        res = detector.detect(r["text"])
        dt = (time.perf_counter() - t0) * 1000.0
        if track_latency or i < 1000:
            lats.append(dt)
        y_pred.append(res.language)
        confs.append(res.confidence)
        uncertains.append(res.is_uncertain)

    present = sorted(set(y_true))
    core_present = [l for l in present if l in LANG_BY_CODE and LANG_BY_CODE[l].tier == 1]
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
    wf1 = f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)

    c_idx = [i for i, y in enumerate(y_true) if y in core_present]
    c_acc = accuracy_score([y_true[i] for i in c_idx], [y_pred[i] for i in c_idx]) if c_idx else 0.0
    c_f1 = f1_score([y_true[i] for i in c_idx], [y_pred[i] for i in c_idx], labels=core_present, average="macro", zero_division=0) if c_idx else 0.0

    short_idx = [i for i, r in enumerate(rows) if len(r["text"].split()) <= 5]
    long_idx = [i for i, r in enumerate(rows) if len(r["text"].split()) >= 12]
    short_acc = accuracy_score([y_true[i] for i in short_idx], [y_pred[i] for i in short_idx]) if short_idx else 0.0
    long_acc = accuracy_score([y_true[i] for i in long_idx], [y_pred[i] for i in long_idx]) if long_idx else 0.0

    conf_idx = [i for i, u in enumerate(uncertains) if not u]
    selective_acc = accuracy_score([y_true[i] for i in conf_idx], [y_pred[i] for i in conf_idx]) if conf_idx else 0.0
    abstention_rate = 1.0 - (len(conf_idx) / max(1, len(rows)))

    correct_flags = [1 if yt == yp else 0 for yt, yp in zip(y_true, y_pred)]
    ece = compute_ece_from_confs(confs, correct_flags)

    return {
        "subset": name,
        "count": len(rows),
        "classes_evaluated": len(present),
        "accuracy": round(float(acc), 5),
        "macro_f1": round(float(mf1), 5),
        "weighted_f1": round(float(wf1), 5),
        "core12_accuracy": round(float(c_acc), 5),
        "core12_macro_f1": round(float(c_f1), 5),
        "short_msg_accuracy": round(float(short_acc), 5),
        "short_msg_count": len(short_idx),
        "long_msg_accuracy": round(float(long_acc), 5),
        "long_msg_count": len(long_idx),
        "selective_accuracy": round(float(selective_acc), 5),
        "abstention_rate": round(float(abstention_rate), 5),
        "ece": ece,
        "avg_latency_ms": round(float(np.mean(lats)), 4) if lats else 0.0,
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 4) if lats else 0.0,
        "_y_true": y_true,
        "_y_pred": y_pred,
    }


def eval_span_benchmark(det_next: Lipi, cm_span_test: List[dict]) -> dict:
    """Evaluate word/span code-mixing on unseen CodeMixBench test tweets (n=1,022)."""
    y_true, y_pred_next, y_pred_v1 = [], [], []
    cm_gt, cm_pr_next, cm_pr_v1 = [], [], []
    detailed_lats = []

    for idx, r in enumerate(cm_span_test):
        toks, tags = r["tokens"], r["tags"]
        p_next = det_next.score_span_tokens(toks)
        if idx < 300:
            t0 = time.perf_counter()
            det_next.detect_detailed(r["text"])
            detailed_lats.append((time.perf_counter() - t0) * 1000.0)

        has_eg = has_ig = False
        has_en_n = has_in_n = False
        has_en_1 = has_in_1 = False
        for i, (tk, tg) in enumerate(zip(toks, tags)):
            if is_other_token(tk) or tg in ("other", "mixed") or p_next[i] is None:
                continue
            gt = 0 if tg == "en" else 1
            pr_n = 1 if p_next[i] >= 0.5 else 0
            w_cl = _CLEAN_TOK_RE.sub("", clean_word(tk))
            pr_1 = 0 if w_cl in V1_EN_MARKERS else 1
            y_true.append(gt)
            y_pred_next.append(pr_n)
            y_pred_v1.append(pr_1)
            if gt == 0: has_eg = True
            else: has_ig = True
            if pr_n == 0: has_en_n = True
            else: has_in_n = True
            if pr_1 == 0: has_en_1 = True
            else: has_in_1 = True

        cm_gt.append(1 if (has_eg and has_ig) else 0)
        cm_pr_next.append(1 if (has_en_n and has_in_n) else 0)
        cm_pr_v1.append(1 if (has_en_1 and has_in_1) else 0)

    def summarize(yp, cmp):
        acc = accuracy_score(y_true, yp)
        prec, rec, f1s, sup = precision_recall_fscore_support(y_true, yp, labels=[0, 1], zero_division=0)
        return {
            "tweets_evaluated": len(cm_span_test),
            "tokens_evaluated": len(y_true),
            "token_accuracy": round(float(acc), 5),
            "span_precision_macro": round(float((prec[0] + prec[1]) / 2.0), 5),
            "span_recall_macro": round(float((rec[0] + rec[1]) / 2.0), 5),
            "span_f1_macro": round(float((f1s[0] + f1s[1]) / 2.0), 5),
            "en_token_f1": round(float(f1s[0]), 5),
            "indic_token_f1": round(float(f1s[1]), 5),
            "codemix_detection_f1": round(float(f1_score(cm_gt, cmp, zero_division=0)), 5),
        }

    res_n = summarize(y_pred_next, cm_pr_next)
    res_n["avg_detailed_latency_ms"] = round(float(np.mean(detailed_lats)), 4)
    res_1 = summarize(y_pred_v1, cm_pr_v1)
    return {"lipi_next": res_n, "lipi_v1_heuristic": res_1}


def generate_charts(v1_res: dict, next_subsets: dict, comp_v1: dict, comp_next: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[charts] matplotlib unavailable: {e}")
        return

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cbd5e1"})

    # Chart 1: v1.0.0 vs Lipi Next across key evaluations
    cats = ["Romanized+En\n(Original Test)", "Clean Bhasha\n(Mai Bug Fixed)", "Strict OOD\n(Zero Exposure)", "Short Messages\n(<=4 words)", "Code-Mixed\n(Dakshina)", "Native OOD\n(IndicCorpV2)"]
    v1_vals = [
        v1_res["lipi_subsets"]["romanized_plus_en"]["accuracy"] * 100,
        next_subsets["v1_on_bhasha_clean_rom"]["accuracy"] * 100,
        next_subsets["v1_on_strict_ood_rom"]["accuracy"] * 100,
        next_subsets["v1_on_short_rom"]["accuracy"] * 100,
        v1_res["lipi_subsets"]["codemix_dakshina"]["accuracy"] * 100,
        v1_res["lipi_subsets"]["native_ood_indiccorp"]["accuracy"] * 100,
    ]
    nxt_vals = [
        next_subsets["romanized_plus_en"]["accuracy"] * 100,
        next_subsets["bhasha_clean_rom"]["accuracy"] * 100,
        next_subsets["strict_ood_rom_all"]["accuracy"] * 100,
        next_subsets["short_messages_rom"]["accuracy"] * 100,
        next_subsets["codemix_dakshina"]["accuracy"] * 100,
        next_subsets["native_ood_indiccorp"]["accuracy"] * 100,
    ]

    x = np.arange(len(cats))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=160)
    b1 = ax.bar(x - w / 2, v1_vals, w, label="Lipi v1.0.0 (5.91 MiB)", color="#94a3b8")
    b2 = ax.bar(x + w / 2, nxt_vals, w, label="Lipi Next v2.0.0 (9.55 MiB)", color="#4f46e5")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Lipi v1.0.0 vs. Lipi Next (v2.0.0) Across Original, Strict OOD, Short & Code-Mixed Benchmarks", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylim(50, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8, color="#475569")
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#312e81")
    plt.tight_layout()
    fig.savefig(BENCH_COMP / "v1_vs_next_comparison.png")
    plt.close(fig)

    # Chart 2: Accuracy vs Model Size (MiB) on Strict Zero-Exposure OOD
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=160)
    points = [
        ("Lipi Next v2.0.0", 9.55, next_subsets["strict_ood_rom_all"]["accuracy"] * 100, "#4f46e5", 180),
        ("Lipi v1.0.0", 5.91, next_subsets["v1_on_strict_ood_rom"]["accuracy"] * 100, "#10b981", 150),
    ]
    if comp_next:
        points.append(("GlotLID v4 small", comp_next["GlotLID_v4_small"]["size_mib"], comp_next["GlotLID_v4_small"]["strict_ood_rom_all"]["accuracy"] * 100, "#f59e0b", 150))
        points.append(("IndicLID-FTR", comp_next["IndicLID_FTR"]["size_mib"], comp_next["IndicLID_FTR"]["strict_ood_rom_all"]["accuracy"] * 100, "#ef4444", 180))
        points.append(("fastText baseline", comp_next["fastText_baseline_latn"]["size_mib"], comp_next["fastText_baseline_latn"]["strict_ood_rom_all"]["accuracy"] * 100, "#64748b", 180))
    for lbl, sz, acc, col, ms in points:
        ax.scatter([sz], [acc], s=ms, color=col, alpha=0.92, zorder=4)
        dx = 1.08 if sz > 50 else 1.25
        ax.annotate(f"{lbl}\n({sz:.1f} MiB, {acc:.1f}%)", xy=(sz, acc), xytext=(sz * dx, acc - 2.2), fontsize=8.5, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlabel("Model Disk Size (MiB, log scale)")
    ax.set_ylabel("Strict Zero-Exposure OOD Accuracy (%)")
    ax.set_title("Strict Zero-Exposure External OOD Romanized+English Accuracy vs. Model Footprint", fontweight="bold")
    ax.set_ylim(25, 100)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(BENCH_COMP / "accuracy_vs_size.png")
    plt.close(fig)
    print("[charts] Saved benchmark comparison PNGs in benchmarks/comparisons/", flush=True)


def main() -> None:
    proc = psutil.Process()
    rss_before = proc.memory_info().rss / 1048576

    v1_weights = ROOT / "model" / "v1.0.0" / "weights" / "lipi-v1.bin.gz"
    next_weights = ROOT / "model" / "next" / "weights" / "lipi-next-v2.bin.gz"

    t_load0 = time.perf_counter()
    det_next = Lipi.load(next_weights)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    rss_after = proc.memory_info().rss / 1048576

    det_v1 = Lipi.load(v1_weights)

    # Load all test datasets
    test_v1 = load_jsonl(DATA_PROC / "test.jsonl")
    test_ood_nat = load_jsonl(DATA_PROC / "test_ood_native.jsonl")
    test_cm = load_jsonl(DATA_PROC / "test_codemix.jsonl")
    test_bh_clean = load_jsonl(DATA_NEXT / "test_bhasha_clean.jsonl")
    test_strict_ood = load_jsonl(DATA_NEXT / "test_strict_ood.jsonl")
    test_short = load_jsonl(DATA_NEXT / "test_short_messages.jsonl")
    cm_span_test = load_jsonl(DATA_NEXT / "cm_span_test.jsonl")

    t_v1_rom = [r for r in test_v1 if r["script_type"] in ("romanized", "english")]
    t_v1_rom_only = [r for r in test_v1 if r["script_type"] == "romanized"]
    t_v1_bh_rom = [r for r in t_v1_rom if r["source"].startswith("bhasha_")]
    t_v1_web_rom = [r for r in t_v1_rom if not r["source"].startswith("bhasha_") and r["lang"] != "en"]
    t_v1_en = [r for r in test_v1 if r["script_type"] == "english"]
    t_v1_nat = [r for r in test_v1 if r["script_type"] == "native"]

    bh_clean_rom = [r for r in test_bh_clean if r["script_type"] in ("romanized", "english")]
    strict_ood_rom = [r for r in test_strict_ood if r["script_type"] in ("romanized", "english")]
    strict_ood_indic = [r for r in strict_ood_rom if r["lang"] != "en"]
    strict_ood_nat = [r for r in test_strict_ood if r["script_type"] == "native"]
    short_rom = [r for r in test_short if r["script_type"] in ("romanized", "english")]

    print("[bench_next] Evaluating Lipi Next v2.0.0 across all 4 benchmark suites...", flush=True)
    next_subsets = {
        # Category 1: Original v1.0.0 Benchmark + cleaned mai diagnostic
        "overall_test": eval_detector(det_next, test_v1, "Original Overall Test (v1 test.jsonl)"),
        "romanized_plus_en": eval_detector(det_next, t_v1_rom, "Original Romanized + English", track_latency=True),
        "romanized_indic_only": eval_detector(det_next, t_v1_rom_only, "Original Romanized Indic Only"),
        "bhasha_romanized": eval_detector(det_next, t_v1_bh_rom, "Original Bhasha Romanized"),
        "web_conversational_romanized": eval_detector(det_next, t_v1_web_rom, "Original Web/Conv Romanized"),
        "english": eval_detector(det_next, t_v1_en, "Original English"),
        "native_bhasha": eval_detector(det_next, t_v1_nat, "Original Native (Bhasha)"),
        "native_ood_indiccorp": eval_detector(det_next, test_ood_nat, "Native OOD (IndicCorpV2)"),
        "bhasha_clean_rom": eval_detector(det_next, bh_clean_rom, "Cleaned Bhasha+En Romanized (Mai Bug Fixed)"),
        "bhasha_clean_overall": eval_detector(det_next, test_bh_clean, "Cleaned Bhasha Overall"),
        # Category 2: Strict Zero-Exposure External OOD
        "strict_ood_rom_all": eval_detector(det_next, strict_ood_rom, "Strict Zero-Exposure OOD (Romanized + En)"),
        "strict_ood_rom_indic_only": eval_detector(det_next, strict_ood_indic, "Strict Zero-Exposure OOD (Indic Only)"),
        "strict_ood_native": eval_detector(det_next, strict_ood_nat, "Strict Zero-Exposure OOD (Native kok+mai)"),
        # Category 3: Dedicated Short Conversational Messages
        "short_messages_all": eval_detector(det_next, test_short, "Dedicated Short Messages (<=4 words, All)"),
        "short_messages_rom": eval_detector(det_next, short_rom, "Dedicated Short Messages (<=4 words, Rom+En)"),
        # Category 4: Code-Mixed Sentence Benchmark
        "codemix_dakshina": eval_detector(det_next, test_cm, "Unseen Dakshina Code-Mixed (Sentence)"),
        # Fair v1.0.0 runs on new benchmarks
        "v1_on_bhasha_clean_rom": eval_detector(det_v1, bh_clean_rom, "Lipi v1.0.0 on Cleaned Bhasha Rom+En"),
        "v1_on_strict_ood_rom": eval_detector(det_v1, strict_ood_rom, "Lipi v1.0.0 on Strict OOD Rom+En"),
        "v1_on_strict_ood_indic": eval_detector(det_v1, strict_ood_indic, "Lipi v1.0.0 on Strict OOD Indic Only"),
        "v1_on_strict_ood_native": eval_detector(det_v1, strict_ood_nat, "Lipi v1.0.0 on Strict OOD Native"),
        "v1_on_short_rom": eval_detector(det_v1, short_rom, "Lipi v1.0.0 on Short Messages Rom+En"),
    }

    # Ambiguous Pairs on clean Bhasha+En Romanized + Original Romanized
    pair_specs = [("hi_vs_ur", {"hi", "ur"}), ("hi_vs_mr", {"hi", "mr"}), ("mr_vs_kok", {"mr", "kok"}), ("pa_vs_sd", {"pa", "sd"}), ("bn_vs_as", {"bn", "as"}), ("ta_vs_ml", {"ta", "ml"})]
    amb_eval = {}
    for pname, pset in pair_specs:
        pr = [r for r in bh_clean_rom if r["lang"] in pset]
        if pr:
            sr = eval_detector(det_next, pr, pname)
            sr.pop("_y_true", None); sr.pop("_y_pred", None)
            amb_eval[pname] = sr

    # Category 4b: Word/Span-Level CodeMixBench Evaluation
    span_bench = eval_span_benchmark(det_next, cm_span_test)
    print("[bench_next] Span Benchmark:", json.dumps(span_bench, indent=2), flush=True)

    # Per-language CSV across Cleaned Bhasha Romanized, Native Bhasha, Strict OOD Rom, and Short Rom
    per_lang_rows = []
    for label, sub in [
        ("bhasha_clean_rom", next_subsets["bhasha_clean_rom"]),
        ("native_bhasha", next_subsets["native_bhasha"]),
        ("strict_ood_rom_all", next_subsets["strict_ood_rom_all"]),
        ("short_messages_rom", next_subsets["short_messages_rom"]),
    ]:
        yt, yp = sub["_y_true"], sub["_y_pred"]
        lbls = sorted(set(yt))
        prec, rec, f1s, sup = precision_recall_fscore_support(yt, yp, labels=lbls, zero_division=0)
        for i, l in enumerate(lbls):
            per_lang_rows.append({
                "split": label,
                "language": l,
                "name": LANG_BY_CODE[l].name if l in LANG_BY_CODE else l,
                "precision": round(float(prec[i]), 5),
                "recall": round(float(rec[i]), 5),
                "f1": round(float(f1s[i]), 5),
                "support": int(sup[i]),
            })
    with open(BENCH_NEXT / "per_language.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "language", "name", "precision", "recall", "f1", "support"])
        w.writeheader()
        w.writerows(per_lang_rows)

    # Confusion Matrix on Cleaned Bhasha Rom+En & Strict OOD Rom
    cm_clean = next_subsets["bhasha_clean_rom"]
    lbls_clean = sorted(set(cm_clean["_y_true"]))
    cm_mat = confusion_matrix(cm_clean["_y_true"], cm_clean["_y_pred"], labels=lbls_clean).tolist()
    cm_ood = next_subsets["strict_ood_rom_all"]
    lbls_ood = sorted(set(cm_ood["_y_true"]))
    cm_ood_mat = confusion_matrix(cm_ood["_y_true"], cm_ood["_y_pred"], labels=lbls_ood).tolist()
    (BENCH_NEXT / "confusion_matrix.json").write_text(
        json.dumps({"bhasha_clean_rom": {"labels": lbls_clean, "matrix": cm_mat}, "strict_ood_rom": {"labels": lbls_ood, "matrix": cm_ood_mat}}, indent=2),
        encoding="utf-8",
    )

    # Latency & Memory Footprint (1000 single calls + batch-256 + 300 detailed calls)
    samples = [r["text"] for r in t_v1_rom[:1000]]
    s_times, d_times = [], []
    for t in samples:
        t0 = time.perf_counter()
        det_next.detect(t)
        s_times.append((time.perf_counter() - t0) * 1000.0)
    for t in samples[:300]:
        t0 = time.perf_counter()
        det_next.detect_detailed(t)
        d_times.append((time.perf_counter() - t0) * 1000.0)
    tb0 = time.perf_counter()
    det_next.detect_batch(samples[:256])
    b256_ms = (time.perf_counter() - tb0) * 1000.0

    gz_bytes = next_weights.stat().st_size
    latency_info = {
        "model_load_ms": round(load_ms, 2),
        "weights_compressed_bytes": gz_bytes,
        "weights_compressed_mib": round(gz_bytes / 1048576, 3),
        "weights_compressed_mb": round(gz_bytes / 1000000, 3),
        "memory_delta_mib": round(max(0.0, rss_after - rss_before), 2),
        "single_avg_ms": round(float(np.mean(s_times)), 4),
        "single_p50_ms": round(float(np.percentile(s_times, 50)), 4),
        "single_p95_ms": round(float(np.percentile(s_times, 95)), 4),
        "detailed_avg_ms": round(float(np.mean(d_times)), 4),
        "batch_256_total_ms": round(b256_ms, 2),
        "throughput_docs_per_sec": round(256.0 / (b256_ms / 1000.0), 1),
    }
    (BENCH_NEXT / "latency.json").write_text(json.dumps(latency_info, indent=2), encoding="utf-8")

    clean_subsets = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in next_subsets.items()}
    v1_hist = json.loads((ROOT / "benchmarks" / "v1.0.0" / "results.json").read_text(encoding="utf-8"))
    comp_v1 = json.loads((ROOT / "benchmarks" / "v1.0.0" / "competitors.json").read_text(encoding="utf-8"))
    comp_next_p = BENCH_COMP / "competitors_next.json"
    comp_next = json.loads(comp_next_p.read_text(encoding="utf-8")) if comp_next_p.exists() else {}

    out_results = {
        "lipi_version": "2.0.0",
        "lipi_next_subsets": clean_subsets,
        "ambiguous_pairs": amb_eval,
        "span_codemix_benchmark": span_bench,
        "latency": latency_info,
        "competitors_original": comp_v1,
        "competitors_strict_ood_and_short": comp_next,
    }
    (BENCH_NEXT / "results.json").write_text(json.dumps(out_results, indent=2), encoding="utf-8")

    # Summary v1 vs Next comparison JSON
    summary_cmp = {
        "v1.0.0": {
            "version": "1.0.0",
            "compressed_mib": round(v1_weights.stat().st_size / 1048576, 3),
            "overall_test_acc": v1_hist["lipi_subsets"]["overall_test"]["accuracy"],
            "romanized_plus_en_acc": v1_hist["lipi_subsets"]["romanized_plus_en"]["accuracy"],
            "bhasha_clean_rom_acc": clean_subsets["v1_on_bhasha_clean_rom"]["accuracy"],
            "strict_ood_rom_acc": clean_subsets["v1_on_strict_ood_rom"]["accuracy"],
            "short_messages_rom_acc": clean_subsets["v1_on_short_rom"]["accuracy"],
            "codemix_dakshina_acc": v1_hist["lipi_subsets"]["codemix_dakshina"]["accuracy"],
            "native_bhasha_acc": v1_hist["lipi_subsets"]["native_bhasha"]["accuracy"],
            "native_ood_indiccorp_acc": v1_hist["lipi_subsets"]["native_ood_indiccorp"]["accuracy"],
            "span_token_f1_macro": span_bench["lipi_v1_heuristic"]["span_f1_macro"],
            "avg_latency_ms": v1_hist["latency"]["single_avg_ms"],
        },
        "lipi_next_v2.0.0": {
            "version": "2.0.0",
            "compressed_mib": latency_info["weights_compressed_mib"],
            "overall_test_acc": clean_subsets["overall_test"]["accuracy"],
            "romanized_plus_en_acc": clean_subsets["romanized_plus_en"]["accuracy"],
            "bhasha_clean_rom_acc": clean_subsets["bhasha_clean_rom"]["accuracy"],
            "strict_ood_rom_acc": clean_subsets["strict_ood_rom_all"]["accuracy"],
            "short_messages_rom_acc": clean_subsets["short_messages_rom"]["accuracy"],
            "codemix_dakshina_acc": clean_subsets["codemix_dakshina"]["accuracy"],
            "native_bhasha_acc": clean_subsets["native_bhasha"]["accuracy"],
            "native_ood_indiccorp_acc": clean_subsets["native_ood_indiccorp"]["accuracy"],
            "span_token_f1_macro": span_bench["lipi_next"]["span_f1_macro"],
            "avg_latency_ms": latency_info["single_avg_ms"],
            "throughput_docs_per_sec": latency_info["throughput_docs_per_sec"],
        },
    }
    (BENCH_COMP / "v1_vs_next.json").write_text(json.dumps(summary_cmp, indent=2), encoding="utf-8")
    generate_charts(v1_hist, clean_subsets, comp_v1, comp_next)

    print("\n=== SUMMARY: LIPI v1.0.0 vs LIPI NEXT v2.0.0 ===", flush=True)
    print(json.dumps(summary_cmp, indent=2), flush=True)


if __name__ == "__main__":
    main()
