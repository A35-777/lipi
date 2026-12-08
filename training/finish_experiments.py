"""Finish dev experiments: evaluate saved Linear/MLP + ensembles, compact CharCNN, and Native Specialists."""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.languages import LANG_BY_CODE, SCRIPT_TO_LANGS, analyze_scripts
from training.train_experiments import (
    SubwordMLP,
    evaluate_predictions,
    fit_temperature,
    load_jsonl,
    pack_fnv_features,
    packed_to_csr,
    slice_batch_bag,
)

DATA_PROC = ROOT / "data" / "processed"
EXP_DIR = ROOT / "experiments"


class FastCharCNN(nn.Module):
    def __init__(self, num_classes: int, emb_dim: int = 24, channels: int = 48, dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(258, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(emb_dim, channels, kernel_size=k, padding=k // 2) for k in (2, 3, 4)
        ])
        self.fc = nn.Linear(channels * 3 * 2, 96)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(96, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            h = F.gelu(conv(e))
            pooled.append(h.max(dim=2).values)
            pooled.append(h.mean(dim=2))
        return self.head(self.drop(F.gelu(self.fc(torch.cat(pooled, dim=1)))))


def encode_bytes_fast(texts: List[str], max_len: int = 96) -> torch.Tensor:
    arr = np.zeros((len(texts), max_len), dtype=np.uint8)
    for i, t in enumerate(texts):
        b = (" " + t.lower() + " ").encode("utf-8", errors="ignore")[:max_len]
        for j, byte in enumerate(b):
            arr[i, j] = byte + 1
    return torch.from_numpy(arr)


def main() -> None:
    torch.set_num_threads(4)
    train_rows = load_jsonl(DATA_PROC / "train.jsonl")
    dev_rows = load_jsonl(DATA_PROC / "dev.jsonl")

    tr_lat = [r for r in train_rows if r["script_type"] in ("romanized", "english")]
    dv_lat = [r for r in dev_rows if r["script_type"] in ("romanized", "english")]
    labels = sorted({r["lang"] for r in tr_lat})
    l2i = {l: i for i, l in enumerate(labels)}
    core_labels = sorted({l for l in labels if LANG_BY_CODE[l].tier == 1})

    X_tr = [r["text"] for r in tr_lat]
    y_tr = [r["lang"] for r in tr_lat]
    X_dv = [r["text"] for r in dv_lat]
    y_dv = [r["lang"] for r in dv_lat]
    y_tr_idx = np.array([l2i[y] for y in y_tr], dtype=np.int64)
    y_dv_idx = np.array([l2i[y] for y in y_dv], dtype=np.int64)

    experiments: List[dict] = [
        {"name": "1_ComplementNB_Hash196k", "all_classes": {"accuracy": 0.9122, "macro_f1": 0.8021}, "core_12": {"accuracy": 0.9175, "macro_f1": 0.9280}},
        {"name": "2_HashTFIDF_LogLoss_a1e5", "all_classes": {"accuracy": 0.9433, "macro_f1": 0.8263}, "core_12": {"accuracy": 0.9478, "macro_f1": 0.9523}},
        {"name": "2_HashTFIDF_LogLoss_bal", "all_classes": {"accuracy": 0.9474, "macro_f1": 0.8309}, "core_12": {"accuracy": 0.9491, "macro_f1": 0.9558}},
        {"name": "2b_FNV1a_Linear_B131072", "all_classes": {"accuracy": 0.9479, "macro_f1": 0.8325}, "core_12": {"accuracy": 0.9525, "macro_f1": 0.9566}},
        {"name": "3_SubwordMLP_B65536_D64", "all_classes": {"accuracy": 0.9501, "macro_f1": 0.8342}, "core_12": {"accuracy": 0.9519, "macro_f1": 0.9573}},
    ]

    def eval_and_log(name: str, probs_dv: np.ndarray, extra: dict = {}) -> np.ndarray:
        preds = [labels[i] for i in probs_dv.argmax(axis=1)]
        all_m = evaluate_predictions(y_dv, preds, labels)
        core_idx = [i for i, y in enumerate(y_dv) if y in core_labels]
        core_m = evaluate_predictions([y_dv[i] for i in core_idx], [preds[i] for i in core_idx], core_labels)
        experiments.append({"name": name, "all_classes": all_m, "core_12": core_m, **extra})
        print(f"  -> {name:42s} | All Acc={all_m['accuracy']:.4f} F1={all_m['macro_f1']:.4f} | Core12 Acc={core_m['accuracy']:.4f} F1={core_m['macro_f1']:.4f}", flush=True)
        return probs_dv

    # 1. Load HashTFIDF best_linear_latn
    b_lin = joblib.load(EXP_DIR / "best_linear_latn.joblib")
    hash_probs = b_lin["clf"].predict_proba(b_lin["vec"].transform(X_dv))[:, [list(b_lin["clf"].classes_).index(l) for l in labels]]
    eval_and_log("2_HashTFIDF_LogLoss_a3e6", hash_probs)
    del b_lin
    gc.collect()

    # 2. Load FNV1a Linear + SubwordMLP
    dv_raw, dv_off = pack_fnv_features(X_dv, max_tokens=220)

    b_fnv = joblib.load(EXP_DIR / "fnv_linear_latn.joblib")
    buckets_fnv = b_fnv["buckets"]
    X_dv_csr = packed_to_csr((dv_raw % buckets_fnv).astype(np.int32), dv_off, buckets_fnv)
    # Apply saved idf and L2 norm
    X_dv_tf = X_dv_csr.multiply(b_fnv["idf"]).tocsr()
    norms = np.sqrt(X_dv_tf.multiply(X_dv_tf).sum(axis=1)).A1
    norms[norms == 0] = 1.0
    X_dv_tf = X_dv_tf.multiply(1.0 / norms[:, None])
    fnv_logits = X_dv_tf @ b_fnv["coef"].T + b_fnv["intercept"]
    fnv_temp = fit_temperature(fnv_logits, y_dv_idx)
    fnv_probs = F.softmax(torch.from_numpy(fnv_logits / fnv_temp), dim=1).numpy()
    eval_and_log(f"2b_FNV1a_Linear_B{buckets_fnv}_Cal", fnv_probs, {"temp": fnv_temp})

    ckpt = torch.load(EXP_DIR / "best_mlp_latn.pt", map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    mlp = SubwordMLP(cfg["buckets"], cfg["emb_dim"], cfg["hidden"], len(labels))
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.eval()
    dv_mod = (dv_raw % cfg["buckets"]).astype(np.int32)
    with torch.no_grad():
        flat, offs = slice_batch_bag(dv_mod, dv_off, np.arange(len(X_dv)))
        mlp_logits = mlp(flat, offs).numpy()
    mlp_temp = fit_temperature(mlp_logits, y_dv_idx)
    mlp_probs = F.softmax(torch.from_numpy(mlp_logits / mlp_temp), dim=1).numpy()
    eval_and_log(f"3_SubwordMLP_B{cfg['buckets']}_D{cfg['emb_dim']}", mlp_probs, {"temp": mlp_temp})
    del mlp, dv_raw, dv_off, dv_mod
    gc.collect()

    # 3. Fast Compact CharCNN (3 epochs, k=2..4, c=32, max_len=80 on stratified 100k subset for CPU speed)
    t0 = time.perf_counter()
    print("  [FastCharCNN] Training compact 1D-CNN (3 epochs, len=80, c=32)...", flush=True)
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(X_tr), size=min(100000, len(X_tr)), replace=False)
    X_tr_b = encode_bytes_fast([X_tr[i] for i in sub_idx], max_len=80)
    y_tr_sub = y_tr_idx[sub_idx]
    X_dv_b = encode_bytes_fast(X_dv, max_len=80)
    counts = Counter(y_tr_sub.tolist())
    max_c = max(counts.values())
    cls_weights = torch.tensor([min(2.8, math.sqrt(max_c / max(1, counts[i]))) for i in range(len(labels))], dtype=torch.float32)

    cnn = FastCharCNN(len(labels), emb_dim=20, channels=32, dropout=0.2)
    opt = torch.optim.AdamW(cnn.parameters(), lr=3.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3)
    crit = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.05)
    order = np.arange(len(sub_idx))
    for ep in range(3):
        ep_t0 = time.perf_counter()
        cnn.train()
        rng.shuffle(order)
        for s in range(0, len(sub_idx), 512):
            idx = order[s : s + 512]
            opt.zero_grad()
            loss = crit(cnn(X_tr_b[idx].long()), torch.from_numpy(y_tr_sub[idx]))
            loss.backward()
            opt.step()
        sched.step()
        print(f"    [FastCharCNN] epoch {ep+1}/3 done in {time.perf_counter()-ep_t0:.1f}s", flush=True)
    cnn.eval()
    with torch.no_grad():
        cnn_logits = np.vstack([cnn(X_dv_b[s : s + 512].long()).numpy() for s in range(0, len(X_dv), 512)])
    cnn_temp = fit_temperature(cnn_logits, y_dv_idx)
    cnn_probs = F.softmax(torch.from_numpy(cnn_logits / cnn_temp), dim=1).numpy()
    eval_and_log("4_FastCharCNN_k2-4_c32", cnn_probs, {"temp": cnn_temp, "fit_sec": round(time.perf_counter() - t0, 2)})
    torch.save({"state_dict": cnn.state_dict(), "labels": labels, "temp": cnn_temp}, EXP_DIR / "best_cnn_latn.pt")
    del X_tr_b, X_dv_b, cnn
    gc.collect()

    # 4. Portable Hybrid Ensembles (FNV1a Linear + SubwordMLP)
    best_ens_name, best_ens_probs, best_w = "", None, 0.5
    best_ens_f1 = -1.0
    for w_mlp in (0.35, 0.50, 0.60, 0.70):
        ens = w_mlp * mlp_probs + (1.0 - w_mlp) * fnv_probs
        eval_and_log(f"5_Portable_MLP({w_mlp:.2f})_FNVLin({1-w_mlp:.2f})", ens)
        f1 = f1_score(y_dv, [labels[i] for i in ens.argmax(1)], labels=labels, average="macro", zero_division=0)
        if f1 > best_ens_f1:
            best_ens_f1 = f1
            best_ens_name = f"5_Portable_MLP({w_mlp:.2f})_FNVLin({1-w_mlp:.2f})"
            best_ens_probs = ens
            best_w = w_mlp

    ens_hash = 0.55 * mlp_probs + 0.45 * hash_probs
    eval_and_log("5_Hybrid_MLP55_HashLin45", ens_hash)
    ens3 = 0.45 * mlp_probs + 0.40 * fnv_probs + 0.15 * cnn_probs
    eval_and_log("5_Hybrid_MLP45_FNV40_CNN15", ens3)

    # Print per-language dev F1 for best portable ensemble
    best_preds = [labels[i] for i in best_ens_probs.argmax(1)]
    print(f"\n[Dev Per-Language Report for {best_ens_name}]:", flush=True)
    print(classification_report(y_dv, best_preds, labels=labels, digits=4, zero_division=0), flush=True)

    # 5. Native Specialists
    print("\n[exp] Training Portable FNV-1a Native-Script Specialists...", flush=True)
    native_models = {}
    for script_family, buckets in [("Devanagari", 32768), ("Bengali", 16384), ("Arabic", 16384)]:
        allowed = set(SCRIPT_TO_LANGS[script_family])
        tr = [r for r in train_rows if r["script_type"] == "native" and r["lang"] in allowed and analyze_scripts(r["text"])["dominant_script"] == script_family]
        dv = [r for r in dev_rows if r["script_type"] == "native" and r["lang"] in allowed and analyze_scripts(r["text"])["dominant_script"] == script_family]
        if not tr or not dv:
            continue
        n_labels = sorted({r["lang"] for r in tr})
        nl2i = {l: i for i, l in enumerate(n_labels)}
        tr_r, tr_o = pack_fnv_features([r["text"] for r in tr], max_tokens=260)
        dv_r, dv_o = pack_fnv_features([r["text"] for r in dv], max_tokens=260)
        tf = TfidfTransformer(sublinear_tf=False)
        X_tr_tf = tf.fit_transform(packed_to_csr((tr_r % buckets).astype(np.int32), tr_o, buckets))
        X_dv_tf = tf.transform(packed_to_csr((dv_r % buckets).astype(np.int32), dv_o, buckets))
        y_n = np.array([nl2i[r["lang"]] for r in tr], dtype=np.int64)
        clf = SGDClassifier(loss="log_loss", alpha=4e-6, max_iter=35, tol=1e-3, n_jobs=1, random_state=42)
        clf.fit(X_tr_tf, y_n)
        n_logits = X_dv_tf @ clf.coef_.T + clf.intercept_
        n_temp = fit_temperature(n_logits, np.array([nl2i[r["lang"]] for r in dv], dtype=np.int64))
        probs = F.softmax(torch.from_numpy(n_logits / n_temp), dim=1).numpy()
        preds = [n_labels[i] for i in probs.argmax(1)]
        m = evaluate_predictions([r["lang"] for r in dv], preds, n_labels)
        print(f"  [Native-{script_family:10s}] classes={len(n_labels):2d} tr={len(tr):5d} dv={len(dv):4d} -> Acc={m['accuracy']:.4f} F1={m['macro_f1']:.4f} (T={n_temp})", flush=True)
        experiments.append({"name": f"Native_{script_family}_FNVLinear", "all_classes": m, "temp": n_temp})
        native_models[script_family] = {
            "buckets": buckets,
            "idf": tf.idf_.astype(np.float32),
            "coef": clf.coef_.astype(np.float32),
            "intercept": clf.intercept_.astype(np.float32),
            "labels": n_labels,
            "temp": n_temp,
        }
    joblib.dump(native_models, EXP_DIR / "native_specialists.joblib", compress=3)

    with open(EXP_DIR / "experiment_log.json", "w", encoding="utf-8") as f:
        json.dump({
            "experiments": experiments,
            "labels": labels,
            "best_mlp_cfg": cfg,
            "best_portable_ensemble": {"name": best_ens_name, "w_mlp": best_w, "mlp_temp": mlp_temp, "fnv_temp": fnv_temp},
        }, f, indent=2)
    print(f"\n[finish_experiments] Saved {EXP_DIR / 'experiment_log.json'}", flush=True)


if __name__ == "__main__":
    main()
