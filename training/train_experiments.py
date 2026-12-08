"""Memory-safe multi-architecture training and hyperparameter experiment suite for Lipi.

Uses packed int32 FNV-1a subword arrays (<400 MB RAM) and evaluates strictly on dev.jsonl.
"""

from __future__ import annotations

import gc
import json
import math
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
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.languages import LANG_BY_CODE, SCRIPT_TO_LANGS, analyze_scripts

DATA_PROC = ROOT / "data" / "processed"
EXP_DIR = ROOT / "experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f]


def fnv1a_32(s: str) -> int:
    h = 2166136261
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def pack_fnv_features(texts: List[str], max_tokens: int = 520) -> Tuple[np.ndarray, np.ndarray]:
    """Pack multi-scale 32-bit FNV-1a hashes (words + balanced per n-gram order) into uint32 arrays."""
    offsets = np.zeros(len(texts) + 1, dtype=np.int32)
    chunks: List[np.ndarray] = []
    pos = 0
    per_k_cap = max(80, (max_tokens - 45) // 4)
    for idx, text in enumerate(texts):
        norm = " ".join(text.lower().split())
        feats: List[int] = []
        if norm:
            for w in norm.split()[:45]:
                if len(w) >= 2:
                    feats.append(fnv1a_32("w:" + w))
            padded = f"^{norm}$"
            n = len(padded)
            for k in (3, 4, 5, 2):
                if n >= k:
                    limit = min(n - k + 1, per_k_cap)
                    for i in range(limit):
                        feats.append(fnv1a_32(padded[i : i + k]))
        if not feats:
            feats.append(0)
        arr = np.array(feats[:max_tokens], dtype=np.uint32)
        chunks.append(arr)
        pos += len(arr)
        offsets[idx + 1] = pos
    flat = np.concatenate(chunks)
    return flat, offsets


def slice_batch_bag(flat_mod: np.ndarray, offsets: np.ndarray, idx: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    parts = [flat_mod[offsets[i] : offsets[i + 1]] for i in idx]
    lengths = np.array([len(p) for p in parts], dtype=np.int64)
    batch_offsets = np.zeros(len(parts), dtype=np.int64)
    if len(parts) > 1:
        np.cumsum(lengths[:-1], out=batch_offsets[1:])
    flat_batch = np.concatenate(parts).astype(np.int64, copy=False)
    return torch.from_numpy(flat_batch), torch.from_numpy(batch_offsets)


class SubwordMLP(nn.Module):
    """Compact hashed-subword EmbeddingBag + residual MLP classifier."""

    def __init__(self, num_buckets: int, emb_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.25):
        super().__init__()
        self.emb = nn.EmbeddingBag(num_buckets, emb_dim, mode="mean", sparse=False)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.05)
        self.norm1 = nn.LayerNorm(emb_dim)
        self.fc1 = nn.Linear(emb_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, num_classes)
        self.skip = nn.Linear(emb_dim, num_classes)

    def forward(self, flat_ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        x = self.norm1(self.emb(flat_ids, offsets))
        h = self.drop(F.gelu(self.norm2(self.fc1(x))))
        return self.head(h) + self.skip(x)


class CharCNN(nn.Module):
    """Compact byte-level multi-kernel 1D-CNN for language identification."""

    def __init__(self, num_classes: int, emb_dim: int = 32, channels: int = 64, dropout: float = 0.25):
        super().__init__()
        self.emb = nn.Embedding(258, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(emb_dim, channels, kernel_size=k, padding=k // 2) for k in (2, 3, 4, 5)
        ])
        self.fc = nn.Linear(channels * 4 * 2, 128)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            h = F.gelu(conv(e))
            pooled.append(h.max(dim=2).values)
            pooled.append(h.mean(dim=2))
        return self.head(self.drop(F.gelu(self.fc(torch.cat(pooled, dim=1)))))


def encode_bytes(texts: List[str], max_len: int = 128) -> torch.Tensor:
    arr = np.zeros((len(texts), max_len), dtype=np.uint8)
    for i, t in enumerate(texts):
        b = (" " + t.lower() + " ").encode("utf-8", errors="ignore")[:max_len]
        for j, byte in enumerate(b):
            arr[i, j] = byte + 1
    return torch.from_numpy(arr)


def evaluate_predictions(y_true: List[str], y_pred: List[str], label_subset: List[str] | None = None) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    labels = label_subset or sorted(set(y_true))
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    return {"accuracy": round(float(acc), 5), "macro_f1": round(float(macro_f1), 5), "weighted_f1": round(float(weighted_f1), 5)}


def fit_temperature(logits: np.ndarray, y_idx: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    t_tensor = torch.tensor(logits, dtype=torch.float32)
    y_tensor = torch.tensor(y_idx, dtype=torch.long)
    for t in np.linspace(0.5, 2.5, 41):
        nll = F.cross_entropy(t_tensor / float(t), y_tensor).item()
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 3)


def packed_to_csr(flat_mod: np.ndarray, offsets: np.ndarray, num_buckets: int) -> sparse.csr_matrix:
    """Build sublinear-TF CSR matrix directly from packed int32 array without huge Python lists."""
    n_docs = len(offsets) - 1
    indices_list: List[np.ndarray] = []
    data_list: List[np.ndarray] = []
    new_indptr = np.zeros(n_docs + 1, dtype=np.int32)
    pos = 0
    for i in range(n_docs):
        seg = flat_mod[offsets[i] : offsets[i + 1]]
        uniq, cnt = np.unique(seg, return_counts=True)
        indices_list.append(uniq.astype(np.int32, copy=False))
        data_list.append((1.0 + np.log(cnt.astype(np.float32))).astype(np.float32, copy=False))
        pos += len(uniq)
        new_indptr[i + 1] = pos
    return sparse.csr_matrix(
        (np.concatenate(data_list), np.concatenate(indices_list), new_indptr),
        shape=(n_docs, num_buckets),
        dtype=np.float32,
    )


def main() -> None:
    train_rows = load_jsonl(DATA_PROC / "train.jsonl")
    dev_rows = load_jsonl(DATA_PROC / "dev.jsonl")
    print(f"[train_experiments] Loaded train={len(train_rows):,}, dev={len(dev_rows):,}", flush=True)

    tr_lat = [r for r in train_rows if r["script_type"] in ("romanized", "english")]
    dv_lat = [r for r in dev_rows if r["script_type"] in ("romanized", "english")]
    labels = sorted({r["lang"] for r in tr_lat})
    label_to_id = {l: i for i, l in enumerate(labels)}
    core_labels = sorted({l for l in labels if LANG_BY_CODE[l].tier == 1})

    X_tr = [r["text"] for r in tr_lat]
    y_tr = [r["lang"] for r in tr_lat]
    X_dv = [r["text"] for r in dv_lat]
    y_dv = [r["lang"] for r in dv_lat]
    y_tr_idx = np.array([label_to_id[y] for y in y_tr], dtype=np.int64)
    y_dv_idx = np.array([label_to_id[y] for y in y_dv], dtype=np.int64)

    experiments: List[dict] = []

    def eval_and_log(name: str, probs_dv: np.ndarray, extra: dict) -> np.ndarray:
        preds = [labels[i] for i in probs_dv.argmax(axis=1)]
        all_m = evaluate_predictions(y_dv, preds, labels)
        core_idx = [i for i, y in enumerate(y_dv) if y in core_labels]
        core_m = evaluate_predictions([y_dv[i] for i in core_idx], [preds[i] for i in core_idx], core_labels)
        experiments.append({"name": name, "all_classes": all_m, "core_12": core_m, **extra})
        print(f"  -> {name:42s} | All Acc={all_m['accuracy']:.4f} F1={all_m['macro_f1']:.4f} | Core12 Acc={core_m['accuracy']:.4f} F1={core_m['macro_f1']:.4f}", flush=True)
        return probs_dv

    # Record earlier ComplementNB + HashTFIDF results if best_linear_latn.joblib already exists, else compute
    best_lin_path = EXP_DIR / "best_linear_latn.joblib"
    best_lin_probs = None
    if best_lin_path.exists():
        print("  [HashTFIDF] Evaluating cached best_linear_latn.joblib on dev...", flush=True)
        bundle = joblib.load(best_lin_path)
        X_dv_v = bundle["vec"].transform(X_dv)
        best_lin_probs = bundle["clf"].predict_proba(X_dv_v)[:, [list(bundle["clf"].classes_).index(l) for l in labels]]
        eval_and_log("2_HashTFIDF_LogLoss_a3e6", best_lin_probs, {"cached": True})
        del bundle, X_dv_v
        gc.collect()

    # Pack FNV-1a raw 32-bit hashes ONCE (~200 MB RAM total!)
    t_pack = time.perf_counter()
    print("  [FNV1a] Packing raw FNV-1a subword features (int32)...", flush=True)
    tr_raw, tr_off = pack_fnv_features(X_tr, max_tokens=220)
    dv_raw, dv_off = pack_fnv_features(X_dv, max_tokens=220)
    print(f"  [FNV1a] Packed {len(tr_raw):,} train hashes ({tr_raw.nbytes/1e6:.1f} MB) in {time.perf_counter()-t_pack:.1f}s", flush=True)

    # 2b. Portable FNV-1a Linear Log-Loss (98,304 & 131,072 buckets)
    best_fnv_probs = None
    best_fnv_score = -1.0
    for buckets, alpha in [(98304, 3e-6), (131072, 2.5e-6)]:
        t0 = time.perf_counter()
        tr_mod = (tr_raw % buckets).astype(np.int32)
        dv_mod = (dv_raw % buckets).astype(np.int32)
        X_tr_csr = packed_to_csr(tr_mod, tr_off, buckets)
        X_dv_csr = packed_to_csr(dv_mod, dv_off, buckets)
        tf = TfidfTransformer(sublinear_tf=False)
        X_tr_tf = tf.fit_transform(X_tr_csr)
        X_dv_tf = tf.transform(X_dv_csr)
        del X_tr_csr, X_dv_csr
        gc.collect()

        clf = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=30, tol=1e-3, n_jobs=1, random_state=42)
        clf.fit(X_tr_tf, y_tr_idx)
        probs = clf.predict_proba(X_dv_tf)
        eval_and_log(f"2b_FNV1a_Linear_B{buckets}", probs, {"buckets": buckets, "alpha": alpha, "fit_sec": round(time.perf_counter() - t0, 2)})
        sc = f1_score(y_dv, [labels[i] for i in probs.argmax(1)], labels=labels, average="macro", zero_division=0)
        if sc > best_fnv_score:
            best_fnv_score = sc
            best_fnv_probs = probs
            joblib.dump({
                "buckets": buckets,
                "idf": tf.idf_.astype(np.float32),
                "coef": clf.coef_.astype(np.float32),
                "intercept": clf.intercept_.astype(np.float32),
                "labels": labels,
            }, EXP_DIR / "fnv_linear_latn.joblib", compress=3)
        del tr_mod, dv_mod, X_tr_tf, X_dv_tf, clf
        gc.collect()

    # 3. Portable Hashed SubwordMLP (PyTorch EmbeddingBag + LayerNorm + GELU + Skip)
    torch.set_num_threads(4)
    counts = Counter(y_tr_idx.tolist())
    max_c = max(counts.values())
    cls_weights = torch.tensor([min(2.8, math.sqrt(max_c / max(1, counts[i]))) for i in range(len(labels))], dtype=torch.float32)

    best_mlp_score = -1.0
    best_mlp_probs = None
    best_mlp_state = None
    best_mlp_cfg = None

    for num_buckets, emb_dim, hidden_dim, epochs in [(65536, 64, 128, 6), (98304, 96, 160, 7)]:
        t0 = time.perf_counter()
        print(f"  [MLP] Training SubwordMLP (buckets={num_buckets}, dim={emb_dim}, epochs={epochs})...", flush=True)
        tr_mod = (tr_raw % num_buckets).astype(np.int32)
        dv_mod = (dv_raw % num_buckets).astype(np.int32)

        model = SubwordMLP(num_buckets, emb_dim, hidden_dim, len(labels), dropout=0.25)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.05)

        n_tr = len(X_tr)
        order = np.arange(n_tr)
        rng = np.random.default_rng(42)
        for ep in range(epochs):
            model.train()
            rng.shuffle(order)
            for start in range(0, n_tr, 512):
                idx = order[start : start + 512]
                flat, offs = slice_batch_bag(tr_mod, tr_off, idx)
                yb = torch.from_numpy(y_tr_idx[idx])
                opt.zero_grad()
                loss = criterion(model(flat, offs), yb)
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        dv_logits_list = []
        with torch.no_grad():
            for start in range(0, len(X_dv), 1024):
                idx = np.arange(start, min(len(X_dv), start + 1024))
                flat, offs = slice_batch_bag(dv_mod, dv_off, idx)
                dv_logits_list.append(model(flat, offs).numpy())
        dv_logits = np.vstack(dv_logits_list)
        temp = fit_temperature(dv_logits, y_dv_idx)
        probs = F.softmax(torch.from_numpy(dv_logits / temp), dim=1).numpy()
        eval_and_log(f"3_SubwordMLP_B{num_buckets}_D{emb_dim}", probs, {"buckets": num_buckets, "emb_dim": emb_dim, "hidden": hidden_dim, "temp": temp, "fit_sec": round(time.perf_counter() - t0, 2)})
        sc = f1_score(y_dv, [labels[i] for i in probs.argmax(1)], labels=labels, average="macro", zero_division=0)
        if sc > best_mlp_score:
            best_mlp_score = sc
            best_mlp_probs = probs
            best_mlp_cfg = {"buckets": num_buckets, "emb_dim": emb_dim, "hidden": hidden_dim, "temp": temp}
            best_mlp_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        del tr_mod, dv_mod, model
        gc.collect()

    if best_mlp_state:
        torch.save({"state_dict": best_mlp_state, "config": best_mlp_cfg, "labels": labels}, EXP_DIR / "best_mlp_latn.pt")

    del tr_raw, tr_off, dv_raw, dv_off
    gc.collect()

    # 4. Compact Byte-Level CharCNN
    t0 = time.perf_counter()
    print("  [CharCNN] Training compact multi-kernel 1D-CNN (6 epochs)...", flush=True)
    X_tr_bytes = encode_bytes(X_tr, max_len=128)
    X_dv_bytes = encode_bytes(X_dv, max_len=128)
    cnn = CharCNN(len(labels), emb_dim=32, channels=64, dropout=0.25)
    opt = torch.optim.AdamW(cnn.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs_cnn = 6
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_cnn)
    criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.05)

    order = np.arange(len(X_tr))
    rng = np.random.default_rng(42)
    for ep in range(epochs_cnn):
        cnn.train()
        rng.shuffle(order)
        for start in range(0, len(X_tr), 512):
            idx = order[start : start + 512]
            xb = X_tr_bytes[idx].long()
            yb = torch.from_numpy(y_tr_idx[idx])
            opt.zero_grad()
            loss = criterion(cnn(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

    cnn.eval()
    cnn_logits_list = []
    with torch.no_grad():
        for start in range(0, len(X_dv), 512):
            cnn_logits_list.append(cnn(X_dv_bytes[start : start + 512].long()).numpy())
    cnn_logits = np.vstack(cnn_logits_list)
    cnn_temp = fit_temperature(cnn_logits, y_dv_idx)
    cnn_probs = F.softmax(torch.from_numpy(cnn_logits / cnn_temp), dim=1).numpy()
    eval_and_log("4_CharCNN_k2-5_c64", cnn_probs, {"temp": cnn_temp, "fit_sec": round(time.perf_counter() - t0, 2)})
    torch.save({"state_dict": cnn.state_dict(), "labels": labels, "temp": cnn_temp}, EXP_DIR / "best_cnn_latn.pt")
    del X_tr_bytes, X_dv_bytes, cnn
    gc.collect()

    # 5. Portable Hybrid Ensembles
    if best_fnv_probs is not None and best_mlp_probs is not None:
        for w_mlp in (0.35, 0.50, 0.65):
            ens = w_mlp * best_mlp_probs + (1.0 - w_mlp) * best_fnv_probs
            eval_and_log(f"5_Portable_MLP({w_mlp})_FNVLin({1-w_mlp:.2f})", ens, {})
    if best_lin_probs is not None and best_mlp_probs is not None:
        ens_all = 0.45 * best_mlp_probs + 0.40 * best_lin_probs + 0.15 * cnn_probs
        eval_and_log("5_Hybrid_MLP45_HashLin40_CNN15", ens_all, {})

    # 6. Native-Script Specialists (Devanagari, Bengali, Arabic)
    print("\n[exp] Training Portable FNV-1a Native-Script Specialists...", flush=True)
    native_models = {}
    for script_family, buckets in [("Devanagari", 32768), ("Bengali", 16384), ("Arabic", 16384)]:
        allowed = set(SCRIPT_TO_LANGS[script_family])
        tr = [r for r in train_rows if r["script_type"] == "native" and r["lang"] in allowed and analyze_scripts(r["text"])["dominant_script"] == script_family]
        dv = [r for r in dev_rows if r["script_type"] == "native" and r["lang"] in allowed and analyze_scripts(r["text"])["dominant_script"] == script_family]
        if not tr or not dv:
            continue
        n_labels = sorted({r["lang"] for r in tr})
        l2i = {l: i for i, l in enumerate(n_labels)}
        tr_r, tr_o = pack_fnv_features([r["text"] for r in tr], max_tokens=260)
        dv_r, dv_o = pack_fnv_features([r["text"] for r in dv], max_tokens=260)
        tf = TfidfTransformer(sublinear_tf=False)
        X_tr_tf = tf.fit_transform(packed_to_csr((tr_r % buckets).astype(np.int32), tr_o, buckets))
        X_dv_tf = tf.transform(packed_to_csr((dv_r % buckets).astype(np.int32), dv_o, buckets))
        y_n = np.array([l2i[r["lang"]] for r in tr], dtype=np.int64)
        clf = SGDClassifier(loss="log_loss", alpha=4e-6, max_iter=35, tol=1e-3, n_jobs=1, random_state=42)
        clf.fit(X_tr_tf, y_n)
        probs = clf.predict_proba(X_dv_tf)
        preds = [n_labels[i] for i in probs.argmax(1)]
        m = evaluate_predictions([r["lang"] for r in dv], preds, n_labels)
        print(f"  [Native-{script_family:10s}] classes={len(n_labels):2d} tr={len(tr):5d} dv={len(dv):4d} -> Acc={m['accuracy']:.4f} F1={m['macro_f1']:.4f}", flush=True)
        experiments.append({"name": f"Native_{script_family}_FNVLinear", "all_classes": m})
        native_models[script_family] = {
            "buckets": buckets,
            "idf": tf.idf_.astype(np.float32),
            "coef": clf.coef_.astype(np.float32),
            "intercept": clf.intercept_.astype(np.float32),
            "labels": n_labels,
        }
    joblib.dump(native_models, EXP_DIR / "native_specialists.joblib", compress=3)

    with open(EXP_DIR / "experiment_log.json", "w", encoding="utf-8") as f:
        json.dump({"experiments": experiments, "labels": labels, "best_mlp_cfg": best_mlp_cfg}, f, indent=2)
    print(f"\n[train_experiments] Complete! Saved {EXP_DIR / 'experiment_log.json'}", flush=True)


if __name__ == "__main__":
    main()
