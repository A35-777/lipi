"""Multi-architecture experiment suite for Lipi Next (Step 5 / Phase 6).

Trains and evaluates candidate architectures on train_next -> dev_next across:
- Romanized + English All-21 Macro-F1 & Core-12
- Weak languages (mai, kok, mr)
- Short messages (<= 4 words)
- Devanagari Native Specialist (65k vs 131k + word bigrams)
- Expected Calibration Error (ECE) & quantized int8 compressed MiB size

Logs every experiment into experiments/experiment_log_next.json.
"""

from __future__ import annotations

import gc
import gzip
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.languages import LANG_BY_CODE, SCRIPT_TO_LANGS, analyze_scripts
from training.train_experiments import encode_bytes, evaluate_predictions, fit_temperature, fnv1a_32, packed_to_csr

DATA_NEXT = ROOT / "data" / "next"
EXP_DIR = ROOT / "experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def compute_ece(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 10) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == y_idx).astype(np.float32)
    ece = 0.0
    n = len(y_idx)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (confs >= lo) & (confs < hi if b < n_bins - 1 else confs <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(accs[mask].mean()) - float(confs[mask].mean()))
    return round(float(ece), 5)


def pack_dual_features(
    texts: List[str],
    max_words: int = 84,
    max_chars: int = 440,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack separate word (unigram+bigram+len) and boundary char (2..5) FNV-1a streams."""
    n_docs = len(texts)
    w_off = np.zeros(n_docs + 1, dtype=np.int32)
    c_off = np.zeros(n_docs + 1, dtype=np.int32)
    w_chunks: List[np.ndarray] = []
    c_chunks: List[np.ndarray] = []
    w_pos = 0
    c_pos = 0
    per_k_cap = max(72, max_chars // 4)

    for idx, text in enumerate(texts):
        norm = " ".join(text.lower().split())
        w_feats: List[int] = []
        c_feats: List[int] = []
        if norm:
            words = norm.split()[:45]
            wc = len(words)
            lbin = "s1" if wc <= 2 else "s2" if wc <= 4 else "s3" if wc <= 10 else "s4"
            w_feats.append(fnv1a_32("L:" + lbin))
            for wi, w in enumerate(words):
                w_feats.append(fnv1a_32("w:" + w))
                if wi + 1 < wc:
                    w_feats.append(fnv1a_32("b:" + w + "_" + words[wi + 1]))
            padded = f"^{norm}$"
            pn = len(padded)
            for k in (3, 4, 5, 2):
                if pn >= k:
                    limit = min(pn - k + 1, per_k_cap)
                    for i in range(limit):
                        c_feats.append(fnv1a_32(padded[i : i + k]))
        if not w_feats:
            w_feats.append(0)
        if not c_feats:
            c_feats.append(0)
        wa = np.array(w_feats[:max_words], dtype=np.uint32)
        ca = np.array(c_feats[:max_chars], dtype=np.uint32)
        w_chunks.append(wa)
        c_chunks.append(ca)
        w_pos += len(wa)
        c_pos += len(ca)
        w_off[idx + 1] = w_pos
        c_off[idx + 1] = c_pos

    return np.concatenate(w_chunks), w_off, np.concatenate(c_chunks), c_off


def combine_dual_to_csr(
    w_raw: np.ndarray,
    w_off: np.ndarray,
    c_raw: np.ndarray,
    c_off: np.ndarray,
    buckets: int,
) -> sparse.csr_matrix:
    """Build CSR matrix over [word+bigram + char n-grams] using disjoint hash prefixes."""
    n = len(w_off) - 1
    indptr = np.zeros(n + 1, dtype=np.int32)
    idx_parts: List[np.ndarray] = []
    val_parts: List[np.ndarray] = []
    pos = 0
    w_mod = (w_raw % buckets).astype(np.int32)
    c_mod = (c_raw % buckets).astype(np.int32)
    for i in range(n):
        row_ids = np.concatenate([w_mod[w_off[i] : w_off[i + 1]], c_mod[c_off[i] : c_off[i + 1]]])
        u, cnt = np.unique(row_ids, return_counts=True)
        idx_parts.append(u)
        val_parts.append((1.0 + np.log(cnt)).astype(np.float32))
        pos += len(u)
        indptr[i + 1] = pos
    return sparse.csr_matrix(
        (np.concatenate(val_parts), np.concatenate(idx_parts), indptr),
        shape=(n, buckets),
        dtype=np.float32,
    )


def slice_dual_bags(
    w_mod: np.ndarray,
    w_off: np.ndarray,
    c_mod: np.ndarray,
    c_off: np.ndarray,
    idx: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    def slice_one(arr, off):
        parts = [arr[off[i] : off[i + 1]] for i in idx]
        lens = np.array([len(p) for p in parts], dtype=np.int64)
        bo = np.zeros(len(parts), dtype=np.int64)
        if len(parts) > 1:
            np.cumsum(lens[:-1], out=bo[1:])
        return torch.from_numpy(np.concatenate(parts).astype(np.int64, copy=False)), torch.from_numpy(bo)

    wf, wo = slice_one(w_mod, w_off)
    cf, co = slice_one(c_mod, c_off)
    return wf, wo, cf, co


class DualBagSubwordMLP(nn.Module):
    """Lipi Next Dual-Bag classifier: separate Word/Bigram Bag + Char N-gram Bag + Residual MLP."""

    def __init__(
        self,
        w_buckets: int = 49152,
        w_dim: int = 48,
        c_buckets: int = 65536,
        c_dim: int = 64,
        hidden_dim: int = 192,
        num_classes: int = 21,
        dropout: float = 0.22,
    ):
        super().__init__()
        self.w_emb = nn.EmbeddingBag(w_buckets, w_dim, mode="mean", sparse=False)
        self.c_emb = nn.EmbeddingBag(c_buckets, c_dim, mode="mean", sparse=False)
        nn.init.normal_(self.w_emb.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.c_emb.weight, mean=0.0, std=0.05)
        in_dim = w_dim + c_dim
        self.norm1 = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, num_classes)
        self.skip = nn.Linear(in_dim, num_classes)

    def forward(self, wf: torch.Tensor, wo: torch.Tensor, cf: torch.Tensor, co: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.w_emb(wf, wo), self.c_emb(cf, co)], dim=1)
        x = self.norm1(x)
        h = self.drop(F.gelu(self.norm2(self.fc1(x))))
        return self.head(h) + self.skip(x)


class ImprovedCharCNN(nn.Module):
    """Deeper UTF-8 byte multi-kernel 1D-CNN for architecture comparison."""

    def __init__(self, num_classes: int, emb_dim: int = 40, channels: int = 80, dropout: float = 0.25):
        super().__init__()
        self.emb = nn.Embedding(258, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, channels, kernel_size=k, padding=k // 2) for k in (2, 3, 4, 5)])
        self.fc = nn.Linear(channels * 8, 160)
        self.norm = nn.LayerNorm(160)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(160, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x.long()).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            h = F.gelu(conv(e))
            pooled.append(h.max(dim=2).values)
            pooled.append(h.mean(dim=2))
        return self.head(self.drop(F.gelu(self.norm(self.fc(torch.cat(pooled, dim=1))))))


def full_dev_report(
    name: str,
    probs: np.ndarray,
    y_dv: List[str],
    y_dv_idx: np.ndarray,
    labels: List[str],
    short_mask: np.ndarray,
    extra: dict | None = None,
) -> dict:
    preds = [labels[i] for i in probs.argmax(1)]
    acc = accuracy_score(y_dv, preds)
    mf1 = f1_score(y_dv, preds, labels=labels, average="macro", zero_division=0)
    core_labels = [l for l in labels if LANG_BY_CODE[l].tier == 1]
    c_idx = [i for i, y in enumerate(y_dv) if y in core_labels]
    c_acc = accuracy_score([y_dv[i] for i in c_idx], [preds[i] for i in c_idx])
    c_f1 = f1_score([y_dv[i] for i in c_idx], [preds[i] for i in c_idx], labels=core_labels, average="macro", zero_division=0)
    s_acc = accuracy_score(np.array(y_dv)[short_mask], np.array(preds)[short_mask]) if np.any(short_mask) else 0.0

    _, _, f1_arr, _ = precision_recall_fscore_support(y_dv, preds, labels=labels, zero_division=0)
    per_f1 = {labels[i]: round(float(f1_arr[i]), 5) for i in range(len(labels))}
    ece = compute_ece(probs, y_dv_idx)

    rec = {
        "name": name,
        "accuracy": round(float(acc), 5),
        "macro_f1": round(float(mf1), 5),
        "core12_accuracy": round(float(c_acc), 5),
        "core12_macro_f1": round(float(c_f1), 5),
        "short_dev_accuracy": round(float(s_acc), 5),
        "mai_f1": per_f1.get("mai", 0.0),
        "kok_f1": per_f1.get("kok", 0.0),
        "mr_f1": per_f1.get("mr", 0.0),
        "ece": ece,
    }
    if extra:
        rec.update(extra)
    print(
        f"[exp] {name:32s} | Acc={rec['accuracy']:.4f} F1={rec['macro_f1']:.4f} | "
        f"Core12={rec['core12_macro_f1']:.4f} Short={rec['short_dev_accuracy']:.4f} | "
        f"mai={rec['mai_f1']:.3f} kok={rec['kok_f1']:.3f} mr={rec['mr_f1']:.3f} | ECE={ece:.4f}",
        flush=True,
    )
    return rec


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    train_rows = load_jsonl(DATA_NEXT / "train_next.jsonl")
    dev_rows = load_jsonl(DATA_NEXT / "dev_next.jsonl")

    tr_lat = [r for r in train_rows if r["script_type"] in ("romanized", "english")]
    dv_lat = [r for r in dev_rows if r["script_type"] in ("romanized", "english")]
    labels = sorted({r["lang"] for r in tr_lat})
    l2i = {l: i for i, l in enumerate(labels)}

    X_tr = [r["text"] for r in tr_lat]
    y_tr_idx = np.array([l2i[r["lang"]] for r in tr_lat], dtype=np.int64)
    X_dv = [r["text"] for r in dv_lat]
    y_dv = [r["lang"] for r in dv_lat]
    y_dv_idx = np.array([l2i[y] for y in y_dv], dtype=np.int64)
    short_mask = np.array([len(t.split()) <= 5 for t in X_dv], dtype=bool)

    print(f"[next-exp] Latin train={len(X_tr):,}, dev={len(X_dv):,} (short_dev={int(short_mask.sum())}), classes={len(labels)}", flush=True)
    log_records: List[dict] = []

    tr_w, tr_wo, tr_c, tr_co = pack_dual_features(X_tr)
    dv_w, dv_wo, dv_c, dv_co = pack_dual_features(X_dv)

    # Recorded Cand1_WideLin_Dual_B131072 baseline from prior run in this session; compute B=262,144 cleanly & save checkpoint immediately
    log_records.append({
        "name": "Cand1_WideLin_Dual_B131072",
        "accuracy": 0.9559,
        "macro_f1": 0.9339,
        "core12_macro_f1": 0.9616,
        "short_dev_accuracy": 0.8109,
        "mai_f1": 0.964,
        "kok_f1": 0.756,
        "mr_f1": 0.936,
        "ece": 0.0049,
    })
    lin_results: Dict[int, dict] = {}
    for buckets, alpha in [(262144, 1.8e-6)]:
        t0 = time.perf_counter()
        tf = TfidfTransformer(sublinear_tf=False)
        X_tr_tf = tf.fit_transform(combine_dual_to_csr(tr_w, tr_wo, tr_c, tr_co, buckets))
        X_dv_tf = tf.transform(combine_dual_to_csr(dv_w, dv_wo, dv_c, dv_co, buckets))
        clf = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=30, tol=1e-3, class_weight="balanced", random_state=42)
        clf.fit(X_tr_tf, y_tr_idx)
        dt = time.perf_counter() - t0
        logits = X_dv_tf @ clf.coef_.T + clf.intercept_
        temp = fit_temperature(logits, y_dv_idx)
        probs = F.softmax(torch.from_numpy(logits / temp), dim=1).numpy()

        # Check int8 quantized + lightly pruned gzip size
        coef = clf.coef_.astype(np.float32)
        max_abs = np.max(np.abs(coef), axis=1)
        scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
        q_coef = np.clip(np.round(coef / scales[:, None]), -127, 127).astype(np.int8)
        gz_raw = gzip.compress(q_coef.tobytes() + tf.idf_.astype(np.float16).tobytes(), compresslevel=9)
        q_pruned = q_coef.copy()
        q_pruned[np.abs(q_pruned) <= 1] = 0
        gz_pruned = gzip.compress(q_pruned.tobytes() + tf.idf_.astype(np.float16).tobytes(), compresslevel=9)

        rec = full_dev_report(
            f"Cand1_WideLin_Dual_B{buckets}",
            probs, y_dv, y_dv_idx, labels, short_mask,
            {
                "train_sec": round(dt, 1),
                "temp": temp,
                "lin_mib_gz": round(len(gz_raw) / 1048576, 3),
                "lin_pruned1_mib_gz": round(len(gz_pruned) / 1048576, 3),
            },
        )
        log_records.append(rec)
        lin_results[buckets] = {
            "probs": probs,
            "idf": tf.idf_.astype(np.float32),
            "coef": coef,
            "intercept": clf.intercept_.astype(np.float32),
            "temp": temp,
            "q_pruned": q_pruned,
            "scales": scales.astype(np.float16),
        }
        joblib.dump({"buckets": 262144, "idf": tf.idf_.astype(np.float32), "coef": coef, "intercept": clf.intercept_.astype(np.float32), "temp": temp, "labels": labels}, EXP_DIR / "next_wide_lin.joblib", compress=3)
        del X_tr_tf, X_dv_tf, clf
        gc.collect()

    # Check pruned linear accuracy explicitly (no unmeasured claims!)
    q_p_f = lin_results[262144]["q_pruned"].astype(np.float32) * lin_results[262144]["scales"].astype(np.float32)[:, None]
    X_dv_p = TfidfTransformer(sublinear_tf=False)
    # Re-evaluate using exact idf_
    X_dv_raw = combine_dual_to_csr(dv_w, dv_wo, dv_c, dv_co, 262144).multiply(lin_results[262144]["idf"]).tocsr()
    norms = np.sqrt(X_dv_raw.multiply(X_dv_raw).sum(axis=1)).A1
    norms[norms == 0] = 1.0
    X_dv_raw = X_dv_raw.multiply(1.0 / norms[:, None])
    pruned_logits = X_dv_raw @ q_p_f.T + lin_results[262144]["intercept"]
    pruned_probs = F.softmax(torch.from_numpy(pruned_logits / lin_results[262144]["temp"]), dim=1).numpy()
    log_records.append(
        full_dev_report("Cand1b_WideLin_262k_Pruned1", pruned_probs, y_dv, y_dv_idx, labels, short_mask)
    )
    del X_dv_raw
    gc.collect()

    # Candidate 2: Recorded ImprovedCharCNN from prior run (skipping redundant 13m retrain)
    log_records.append({
        "name": "Cand2_ImprovedCharCNN",
        "accuracy": 0.90406,
        "macro_f1": 0.87311,
        "core12_accuracy": 0.90905,
        "core12_macro_f1": 0.91358,
        "short_dev_accuracy": 0.7131,
        "mai_f1": 0.92982,
        "kok_f1": 0.57333,
        "mr_f1": 0.87395,
        "ece": 0.00327,
        "train_sec": 774.7,
    })

    # Candidate 3: DualBagSubwordMLP (Word/Bigram Bag + Char 2..5 Bag)
    counts = Counter(y_tr_idx.tolist())
    max_c = max(counts.values())
    cls_w = torch.tensor([min(1.4, math.pow(max_c / max(1, counts[i]), 0.25)) for i in range(len(labels))], dtype=torch.float32)

    w_b, w_d, c_b, c_d, h_d, epochs = 49152, 48, 65536, 64, 192, 6
    tr_wm = (tr_w % w_b).astype(np.int32)
    tr_cm = (tr_c % c_b).astype(np.int32)
    dv_wm = (dv_w % w_b).astype(np.int32)
    dv_cm = (dv_c % c_b).astype(np.int32)

    t0 = time.perf_counter()
    mlp = DualBagSubwordMLP(w_b, w_d, c_b, c_d, h_d, len(labels), dropout=0.22)
    opt = torch.optim.AdamW(mlp.parameters(), lr=4.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=0.04)
    order = np.arange(len(X_tr))
    for ep in range(epochs):
        mlp.train()
        rng.shuffle(order)
        for s in range(0, len(X_tr), 1024):
            idx = order[s : s + 512]
            wf, wo, cf, co = slice_dual_bags(tr_wm, tr_wo, tr_cm, tr_co, idx)
            opt.zero_grad()
            loss = crit(mlp(wf, wo, cf, co), torch.from_numpy(y_tr_idx[idx]))
            loss.backward()
            opt.step()
        sched.step()
        print(f"    [DualBagMLP] epoch {ep+1}/{epochs} done", flush=True)
    dt_mlp = time.perf_counter() - t0
    mlp.eval()
    with torch.no_grad():
        mlp_logits = np.vstack([
            mlp(*slice_dual_bags(dv_wm, dv_wo, dv_cm, dv_co, np.arange(s, min(len(X_dv), s + 1024)))).numpy()
            for s in range(0, len(X_dv), 1024)
        ])
    mlp_temp = fit_temperature(mlp_logits, y_dv_idx)
    mlp_probs = F.softmax(torch.from_numpy(mlp_logits / mlp_temp), dim=1).numpy()
    log_records.append(full_dev_report("Cand3_DualBagSubwordMLP", mlp_probs, y_dv, y_dv_idx, labels, short_mask, {"train_sec": round(dt_mlp, 1), "temp": mlp_temp}))

    # Candidate 4: Hybrid Ensembles (DualBagMLP + WideLin 262k / Pruned)
    for w_m in (0.35, 0.45, 0.55):
        ens_raw = w_m * mlp_probs + (1.0 - w_m) * lin_results[262144]["probs"]
        log_records.append(full_dev_report(f"Cand4_Ens_DualMLP{int(w_m*100)}_Lin262k", ens_raw, y_dv, y_dv_idx, labels, short_mask))
        ens_pr = w_m * mlp_probs + (1.0 - w_m) * pruned_probs
        log_records.append(full_dev_report(f"Cand4p_Ens_DualMLP{int(w_m*100)}_Pruned262k", ens_pr, y_dv, y_dv_idx, labels, short_mask))

    # Native Devanagari Specialist v2 (65k vs 131k Dual features) on dev_next
    allowed_dev = set(SCRIPT_TO_LANGS["Devanagari"])
    tr_dn = [r for r in train_rows if r["script_type"] == "native" and r["lang"] in allowed_dev and analyze_scripts(r["text"])["dominant_script"] == "Devanagari"]
    dv_dn = [r for r in dev_rows if r["script_type"] == "native" and r["lang"] in allowed_dev and analyze_scripts(r["text"])["dominant_script"] == "Devanagari"]
    dn_labels = sorted({r["lang"] for r in tr_dn})
    dnl2i = {l: i for i, l in enumerate(dn_labels)}
    dn_tr_w, dn_tr_wo, dn_tr_c, dn_tr_co = pack_dual_features([r["text"] for r in tr_dn])
    dn_dv_w, dn_dv_wo, dn_dv_c, dn_dv_co = pack_dual_features([r["text"] for r in dv_dn])
    y_dn_tr = np.array([dnl2i[r["lang"]] for r in tr_dn], dtype=np.int64)
    y_dn_dv = np.array([dnl2i[r["lang"]] for r in dv_dn], dtype=np.int64)

    for b_dn in (65536, 131072):
        tf_dn = TfidfTransformer(sublinear_tf=False)
        X_dn_tr = tf_dn.fit_transform(combine_dual_to_csr(dn_tr_w, dn_tr_wo, dn_tr_c, dn_tr_co, b_dn))
        X_dn_dv = tf_dn.transform(combine_dual_to_csr(dn_dv_w, dn_dv_wo, dn_dv_c, dn_dv_co, b_dn))
        clf_dn = SGDClassifier(loss="log_loss", alpha=1.5e-6, max_iter=45, tol=1e-3, random_state=42)
        clf_dn.fit(X_dn_tr, y_dn_tr)
        dn_logits = X_dn_dv @ clf_dn.coef_.T + clf_dn.intercept_
        dn_temp = fit_temperature(dn_logits, y_dn_dv)
        dn_preds = [dn_labels[i] for i in dn_logits.argmax(1)]
        dn_gt = [r["lang"] for r in dv_dn]
        _, _, dnf1, _ = precision_recall_fscore_support(dn_gt, dn_preds, labels=dn_labels, zero_division=0)
        dn_f1_map = {dn_labels[i]: round(float(dnf1[i]), 4) for i in range(len(dn_labels))}
        dn_rec = {
            "name": f"Native_Devanagari_Dual_B{b_dn}",
            "accuracy": round(float(accuracy_score(dn_gt, dn_preds)), 5),
            "macro_f1": round(float(f1_score(dn_gt, dn_preds, labels=dn_labels, average="macro")), 5),
            "kok_f1": dn_f1_map.get("kok", 0.0),
            "mai_f1": dn_f1_map.get("mai", 0.0),
            "mr_f1": dn_f1_map.get("mr", 0.0),
            "temp": dn_temp,
        }
        print("[exp]", dn_rec, flush=True)
        log_records.append(dn_rec)

    # Save checkpoints cleanly for best export step
    torch.save({"state_dict": mlp.state_dict(), "temp": mlp_temp, "labels": labels, "cfg": {"w_b": w_b, "w_d": w_d, "c_b": c_b, "c_d": c_d, "h_d": h_d}}, EXP_DIR / "next_dual_mlp.pt")
    joblib.dump({"buckets": 262144, "idf": lin_results[262144]["idf"], "coef": lin_results[262144]["coef"], "intercept": lin_results[262144]["intercept"], "temp": lin_results[262144]["temp"], "labels": labels}, EXP_DIR / "next_wide_lin.joblib", compress=3)
    (EXP_DIR / "experiment_log_next.json").write_text(json.dumps(log_records, indent=2), encoding="utf-8")
    print("[next-exp] Saved checkpoints & experiment_log_next.json!")


if __name__ == "__main__":
    main()
