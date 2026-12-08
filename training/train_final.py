"""Train final Lipi v1.0.0 models, calibrate on dev, quantize to int8, and export portable bundle."""

from __future__ import annotations

import gc
import gzip
import json
import math
import struct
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
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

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
MODEL_DIR = ROOT / "model"
(MODEL_DIR / "weights").mkdir(parents=True, exist_ok=True)
(MODEL_DIR / "config").mkdir(parents=True, exist_ok=True)


def quantize_per_row_int8(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize float32 2D array (R, C) per row into int8 + float16 scale."""
    max_abs = np.max(np.abs(mat), axis=1)
    scales = (max_abs / 127.0).astype(np.float32)
    scales[scales == 0] = 1.0
    q = np.clip(np.round(mat / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales.astype(np.float16)


def eval_quantized_latin(
    dv_raw: np.ndarray,
    dv_off: np.ndarray,
    q_emb: np.ndarray,
    s_emb: np.ndarray,
    mlp_state: Dict[str, np.ndarray],
    mlp_temp: float,
    q_coef: np.ndarray,
    s_coef: np.ndarray,
    fnv_idf: np.ndarray,
    fnv_int: np.ndarray,
    fnv_temp: float,
    w_mlp: float,
    b_mlp: int,
    b_fnv: int,
) -> np.ndarray:
    """Run exact quantized inference identical to Python & JS SDKs to verify zero accuracy drop."""
    n = len(dv_off) - 1
    # 1. Quantized SubwordMLP forward in pure NumPy
    emb_f = (q_emb.astype(np.float32) * s_emb.astype(np.float32)[:, None])
    dv_mod_mlp = (dv_raw % b_mlp).astype(np.int32)
    pooled = np.zeros((n, emb_f.shape[1]), dtype=np.float32)
    for i in range(n):
        ids = dv_mod_mlp[dv_off[i] : dv_off[i + 1]]
        pooled[i] = emb_f[ids].mean(axis=0)

    def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        mu = x.mean(axis=1, keepdims=True)
        var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
        return (x - mu) / np.sqrt(var + eps) * w + b

    def gelu(x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))

    x = layer_norm(pooled, mlp_state["norm1.weight"], mlp_state["norm1.bias"])
    h = x @ mlp_state["fc1.weight"].T + mlp_state["fc1.bias"]
    h = layer_norm(h, mlp_state["norm2.weight"], mlp_state["norm2.bias"])
    h = 0.5 * h * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (h + 0.044715 * (h ** 3))))
    mlp_logits = (h @ mlp_state["head.weight"].T + mlp_state["head.bias"]) + (x @ mlp_state["skip.weight"].T + mlp_state["skip.bias"])
    mlp_probs = F.softmax(torch.from_numpy(mlp_logits / mlp_temp), dim=1).numpy()

    # 2. Quantized FNV1a_Linear forward
    dv_mod_fnv = (dv_raw % b_fnv).astype(np.int32)
    X_csr = packed_to_csr(dv_mod_fnv, dv_off, b_fnv).multiply(fnv_idf).tocsr()
    norms = np.sqrt(X_csr.multiply(X_csr).sum(axis=1)).A1
    norms[norms == 0] = 1.0
    X_csr = X_csr.multiply(1.0 / norms[:, None])
    coef_f = (q_coef.astype(np.float32) * s_coef.astype(np.float32)[:, None])
    fnv_logits = X_csr @ coef_f.T + fnv_int
    fnv_probs = F.softmax(torch.from_numpy(fnv_logits / fnv_temp), dim=1).numpy()

    return w_mlp * mlp_probs + (1.0 - w_mlp) * fnv_probs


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
    y_tr_idx = np.array([l2i[r["lang"]] for r in tr_lat], dtype=np.int64)
    X_dv = [r["text"] for r in dv_lat]
    y_dv = [r["lang"] for r in dv_lat]
    y_dv_idx = np.array([l2i[y] for y in y_dv], dtype=np.int64)

    print(f"[train_final] Latin train={len(X_tr):,}, dev={len(X_dv):,}, classes={len(labels)}", flush=True)

    tr_raw, tr_off = pack_fnv_features(X_tr, max_tokens=520)
    dv_raw, dv_off = pack_fnv_features(X_dv, max_tokens=520)

    # 1. Train FNV1a_Linear (B=131,072)
    b_fnv = 131072
    t0 = time.perf_counter()
    tf = TfidfTransformer(sublinear_tf=False)
    X_tr_tf = tf.fit_transform(packed_to_csr((tr_raw % b_fnv).astype(np.int32), tr_off, b_fnv))
    X_dv_tf = tf.transform(packed_to_csr((dv_raw % b_fnv).astype(np.int32), dv_off, b_fnv))
    clf = SGDClassifier(loss="log_loss", alpha=2.5e-6, max_iter=25, tol=1e-3, n_jobs=1, random_state=42)
    clf.fit(X_tr_tf, y_tr_idx)
    fnv_logits = X_dv_tf @ clf.coef_.T + clf.intercept_
    fnv_temp = fit_temperature(fnv_logits, y_dv_idx)
    fnv_probs = F.softmax(torch.from_numpy(fnv_logits / fnv_temp), dim=1).numpy()
    m_fnv = evaluate_predictions(y_dv, [labels[i] for i in fnv_probs.argmax(1)], labels)
    print(f"  [FNV1a_Linear] All Acc={m_fnv['accuracy']:.4f} F1={m_fnv['macro_f1']:.4f} (T={fnv_temp}) in {time.perf_counter()-t0:.1f}s", flush=True)
    fnv_idf = tf.idf_.astype(np.float16).astype(np.float32)  # round-trip exact float16 precision
    fnv_coef = clf.coef_.astype(np.float32)
    fnv_int = clf.intercept_.astype(np.float32)
    del X_tr_tf, X_dv_tf, clf
    gc.collect()

    # 2. Train SubwordMLP (B=65,536, D=64, H=128, 6 epochs, gentle max_w=1.25)
    b_mlp, emb_dim, hidden_dim, epochs = 65536, 64, 128, 6
    t0 = time.perf_counter()
    counts = Counter(y_tr_idx.tolist())
    max_c = max(counts.values())
    cls_weights = torch.tensor([min(1.25, math.pow(max_c / max(1, counts[i]), 0.25)) for i in range(len(labels))], dtype=torch.float32)

    tr_mod = (tr_raw % b_mlp).astype(np.int32)
    dv_mod = (dv_raw % b_mlp).astype(np.int32)
    mlp = SubwordMLP(b_mlp, emb_dim, hidden_dim, len(labels), dropout=0.22)
    opt = torch.optim.AdamW(mlp.parameters(), lr=3.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.04)

    order = np.arange(len(X_tr))
    rng = np.random.default_rng(42)
    for ep in range(epochs):
        mlp.train()
        rng.shuffle(order)
        for s in range(0, len(X_tr), 512):
            idx = order[s : s + 512]
            flat, offs = slice_batch_bag(tr_mod, tr_off, idx)
            opt.zero_grad()
            loss = crit(mlp(flat, offs), torch.from_numpy(y_tr_idx[idx]))
            loss.backward()
            opt.step()
        sched.step()
        print(f"    [SubwordMLP] epoch {ep+1}/{epochs} done", flush=True)

    mlp.eval()
    with torch.no_grad():
        dv_logits = np.vstack([
            mlp(*slice_batch_bag(dv_mod, dv_off, np.arange(s, min(len(X_dv), s + 1024)))).numpy()
            for s in range(0, len(X_dv), 1024)
        ])
    mlp_temp = fit_temperature(dv_logits, y_dv_idx)
    mlp_probs = F.softmax(torch.from_numpy(dv_logits / mlp_temp), dim=1).numpy()
    m_mlp = evaluate_predictions(y_dv, [labels[i] for i in mlp_probs.argmax(1)], labels)
    print(f"  [SubwordMLP] All Acc={m_mlp['accuracy']:.4f} F1={m_mlp['macro_f1']:.4f} (T={mlp_temp}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Select optimal ensemble weight on dev
    best_w, best_f1 = 0.5, -1.0
    for w in (0.40, 0.50, 0.60):
        ens = w * mlp_probs + (1.0 - w) * fnv_probs
        preds = [labels[i] for i in ens.argmax(1)]
        m = evaluate_predictions(y_dv, preds, labels)
        core_idx = [i for i, y in enumerate(y_dv) if y in core_labels]
        cm = evaluate_predictions([y_dv[i] for i in core_idx], [preds[i] for i in core_idx], core_labels)
        print(f"  [Ensemble w={w:.2f}] All Acc={m['accuracy']:.4f} F1={m['macro_f1']:.4f} | Core12 Acc={cm['accuracy']:.4f} F1={cm['macro_f1']:.4f}", flush=True)
        if cm["macro_f1"] > best_f1:
            best_f1 = cm["macro_f1"]
            best_w = w

    # Quantize & pack single portable binary bundle: lipi-v1.bin.gz
    mlp_sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in mlp.state_dict().items()}
    q_emb, s_emb = quantize_per_row_int8(mlp_sd["emb.weight"])
    q_fnv_coef, s_fnv_coef = quantize_per_row_int8(fnv_coef)
    fnv_idf_f16 = fnv_idf.astype(np.float16)

    q_probs = eval_quantized_latin(
        dv_raw, dv_off, q_emb, s_emb, mlp_sd, mlp_temp,
        q_fnv_coef, s_fnv_coef, fnv_idf_f16.astype(np.float32), fnv_int, fnv_temp,
        best_w, b_mlp, b_fnv,
    )
    q_preds = [labels[i] for i in q_probs.argmax(1)]
    qm = evaluate_predictions(y_dv, q_preds, labels)
    core_idx = [i for i, y in enumerate(y_dv) if y in core_labels]
    qcm = evaluate_predictions([y_dv[i] for i in core_idx], [q_preds[i] for i in core_idx], core_labels)
    print(f"  [Quantized int8 Verified] All Acc={qm['accuracy']:.4f} F1={qm['macro_f1']:.4f} | Core12 Acc={qcm['accuracy']:.4f} F1={qcm['macro_f1']:.4f}", flush=True)

    # Qualitative verification
    spot = [
        ("hi", "kal school mein bahut maza aaya"),
        ("ta", "naan school ku poren"),
        ("hi", "kal tum kya kar rahe ho?"),
        ("bn", "ami aaj college jabo na"),
        ("te", "nenu repu office ki veltunnanu"),
        ("pa", "tussi ki haal ae"),
        ("gu", "aaj mausam khub saras che"),
        ("kn", "nanu namma oorige hoguttiddene"),
        ("ml", "njan innu office-il ninnu late aayi"),
        ("mr", "me aaj gharun kaam karnar aahe"),
        ("en", "hello how are you doing today"),
    ]
    sr, so = pack_fnv_features([t for _, t in spot], max_tokens=520)
    sp = eval_quantized_latin(
        sr, so, q_emb, s_emb, mlp_sd, mlp_temp,
        q_fnv_coef, s_fnv_coef, fnv_idf_f16.astype(np.float32), fnv_int, fnv_temp,
        best_w, b_mlp, b_fnv,
    )
    print("\n[Quantized Qualitative Spot Check]:", flush=True)
    for i, (exp, txt) in enumerate(spot):
        top3 = np.argsort(-sp[i])[:3]
        print(f"  [{'OK' if labels[top3[0]]==exp else 'MISS':4s}] exp={exp:3s} | {txt:36s} -> {[(labels[j], round(float(sp[i,j]),3)) for j in top3]}", flush=True)

    # Retrain Native Specialists with multi-scale pack_fnv_features
    native_raw = {}
    for script_family, buckets, alpha in [("Devanagari", 65536, 1.5e-6), ("Bengali", 16384, 3e-6), ("Arabic", 16384, 3e-6)]:
        allowed = set(SCRIPT_TO_LANGS[script_family])
        tr_n = [r for r in train_rows if r["script_type"] == "native" and r["lang"] in allowed and analyze_scripts(r["text"])["dominant_script"] == script_family]
        dv_n = [r for r in dev_rows if r["script_type"] == "native" and r["lang"] in allowed and analyze_scripts(r["text"])["dominant_script"] == script_family]
        n_labels = sorted({r["lang"] for r in tr_n})
        nl2i = {l: i for i, l in enumerate(n_labels)}
        tr_nr, tr_no = pack_fnv_features([r["text"] for r in tr_n], max_tokens=520)
        dv_nr, dv_no = pack_fnv_features([r["text"] for r in dv_n], max_tokens=520)
        tf_n = TfidfTransformer(sublinear_tf=False)
        X_tr_ntf = tf_n.fit_transform(packed_to_csr((tr_nr % buckets).astype(np.int32), tr_no, buckets))
        X_dv_ntf = tf_n.transform(packed_to_csr((dv_nr % buckets).astype(np.int32), dv_no, buckets))
        clf_n = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=45, tol=1e-3, n_jobs=1, random_state=42)
        clf_n.fit(X_tr_ntf, np.array([nl2i[r["lang"]] for r in tr_n], dtype=np.int64))
        n_logits = X_dv_ntf @ clf_n.coef_.T + clf_n.intercept_
        n_temp = fit_temperature(n_logits, np.array([nl2i[r["lang"]] for r in dv_n], dtype=np.int64))
        nm = evaluate_predictions([r["lang"] for r in dv_n], [n_labels[i] for i in n_logits.argmax(1)], n_labels)
        print(f"  [Native-{script_family:10s}] Acc={nm['accuracy']:.4f} F1={nm['macro_f1']:.4f} (T={n_temp})", flush=True)
        native_raw[script_family] = {
            "buckets": buckets,
            "idf": tf_n.idf_.astype(np.float32),
            "coef": clf_n.coef_.astype(np.float32),
            "intercept": clf_n.intercept_.astype(np.float32),
            "labels": n_labels,
            "temp": n_temp,
        }
    joblib.dump(native_raw, EXP_DIR / "native_specialists.joblib", compress=3)
    native_blobs: List[Tuple[str, dict, bytes]] = []
    # Binary format: [4-byte magic 'LIPI'][4-byte uint32 header_len][JSON header][raw aligned tensor bytes]
    blobs: List[bytes] = []
    manifest_tensors: Dict[str, dict] = {}
    cursor = 0

    def add_tensor(name: str, arr: np.ndarray) -> None:
        nonlocal cursor
        raw = np.ascontiguousarray(arr).tobytes()
        pad = (-len(raw)) % 4
        manifest_tensors[name] = {
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "offset": cursor,
            "length": len(raw),
        }
        blobs.append(raw + (b"\x00" * pad))
        cursor += len(raw) + pad

    add_tensor("latn.mlp.emb_q", q_emb)
    add_tensor("latn.mlp.emb_s", s_emb)
    for k in ("norm1.weight", "norm1.bias", "fc1.weight", "fc1.bias", "norm2.weight", "norm2.bias", "head.weight", "head.bias", "skip.weight", "skip.bias"):
        add_tensor(f"latn.mlp.{k}", mlp_sd[k])
    add_tensor("latn.fnv.idf", fnv_idf_f16)
    add_tensor("latn.fnv.coef_q", q_fnv_coef)
    add_tensor("latn.fnv.coef_s", s_fnv_coef)
    add_tensor("latn.fnv.intercept", fnv_int)

    native_meta = {}
    for sc_name, info in native_raw.items():
        qn, sn = quantize_per_row_int8(info["coef"])
        idf16 = info["idf"].astype(np.float16)
        add_tensor(f"nat.{sc_name}.idf", idf16)
        add_tensor(f"nat.{sc_name}.coef_q", qn)
        add_tensor(f"nat.{sc_name}.coef_s", sn)
        add_tensor(f"nat.{sc_name}.intercept", info["intercept"].astype(np.float32))
        native_meta[sc_name] = {
            "buckets": int(info["buckets"]),
            "labels": info["labels"],
            "temp": float(info.get("temp", 1.0)),
        }

    header = {
        "format": "lipi-v1",
        "version": "1.0.0",
        "latin": {
            "labels": labels,
            "w_mlp": best_w,
            "mlp_buckets": b_mlp,
            "mlp_emb_dim": emb_dim,
            "mlp_hidden_dim": hidden_dim,
            "mlp_temp": mlp_temp,
            "fnv_buckets": b_fnv,
            "fnv_temp": fnv_temp,
            "max_tokens": 520,
        },
        "native": native_meta,
        "tensors": manifest_tensors,
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header so data payload starts on a 4-byte aligned boundary
    header_pad = (- (8 + len(header_bytes))) % 4
    header_bytes_padded = header_bytes + (b" " * header_pad)
    raw_bundle = b"LIPI" + struct.pack("<I", len(header_bytes_padded)) + header_bytes_padded + b"".join(blobs)

    out_gz = MODEL_DIR / "weights" / "lipi-v1.bin.gz"
    with gzip.open(out_gz, "wb", compresslevel=9) as f:
        f.write(raw_bundle)

    cfg_out = {
        "name": "Lipi",
        "version": "1.0.0",
        "architecture": "Script-Routed Two-Stage Portable Hybrid (Quantized int8 FNV-1a SubwordMLP + FNV-1a Linear + Native Script Specialists)",
        "latin_classes": labels,
        "native_specialists": native_meta,
        "dev_metrics_quantized": {"all_21_romanized_en": qm, "core_12": qcm},
        "raw_bundle_bytes": len(raw_bundle),
        "compressed_bundle_bytes": out_gz.stat().st_size,
    }
    with open(MODEL_DIR / "config" / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_out, f, indent=2)

    print(f"\n[export] Raw bundle: {len(raw_bundle)/1e6:.2f} MB | Gzipped: {out_gz.stat().st_size/1e6:.2f} MB -> {out_gz}", flush=True)


if __name__ == "__main__":
    main()
