"""Export, quantize, calibrate, and verify Lipi Next (v2.0.0) portable model bundle.

Outputs:
- model/next/weights/lipi-next-v2.bin.gz
- model/next/config/config.json
"""

from __future__ import annotations

import gc
import gzip
import json
import math
import random
import re
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.experiments.run_next_experiments import (
    combine_dual_to_csr,
    compute_ece,
    load_jsonl,
    pack_dual_features,
)
from training.experiments.train_span_tagger import (
    eval_dev_tweets,
    extract_word_context_hashes,
    hashes_to_csr,
    is_other_token,
)
from training.languages import LANG_BY_CODE, SCRIPT_TO_LANGS, analyze_scripts
from training.train_experiments import evaluate_predictions, fit_temperature, fnv1a_32

DATA_NEXT = ROOT / "data" / "next"
EXP_DIR = ROOT / "experiments"
MODEL_NEXT_DIR = ROOT / "model" / "next"
(MODEL_NEXT_DIR / "weights").mkdir(parents=True, exist_ok=True)
(MODEL_NEXT_DIR / "config").mkdir(parents=True, exist_ok=True)
(MODEL_NEXT_DIR / "metadata").mkdir(parents=True, exist_ok=True)


def quantize_per_row_int8(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    max_abs = np.max(np.abs(mat), axis=1)
    scales = (max_abs / 127.0).astype(np.float32)
    scales[scales == 0] = 1.0
    q = np.clip(np.round(mat / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales.astype(np.float16)


def quantize_1d_int8(vec: np.ndarray) -> Tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(vec)))
    scale = (max_abs / 127.0) if max_abs > 0 else 1.0
    q = np.clip(np.round(vec / scale), -127, 127).astype(np.int8)
    return q, float(scale)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(axis=1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def eval_quantized_latin_next(
    w_raw: np.ndarray,
    w_off: np.ndarray,
    c_raw: np.ndarray,
    c_off: np.ndarray,
    qw_emb: np.ndarray,
    sw_emb: np.ndarray,
    qc_emb: np.ndarray,
    sc_emb: np.ndarray,
    mlp_sd: Dict[str, np.ndarray],
    mlp_temp: float,
    q_lin: np.ndarray,
    s_lin: np.ndarray,
    lin_idf: np.ndarray,
    lin_int: np.ndarray,
    lin_temp: float,
    w_b: int,
    c_b: int,
    lin_b: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return quantized (mlp_probs, lin_probs) matching SDK runtime exact math."""
    n = len(w_off) - 1
    w_emb_f = qw_emb.astype(np.float32) * sw_emb.astype(np.float32)[:, None]
    c_emb_f = qc_emb.astype(np.float32) * sc_emb.astype(np.float32)[:, None]
    wm = (w_raw % w_b).astype(np.int32)
    cm = (c_raw % c_b).astype(np.int32)

    pooled = np.zeros((n, w_emb_f.shape[1] + c_emb_f.shape[1]), dtype=np.float32)
    wd = w_emb_f.shape[1]
    for i in range(n):
        pooled[i, :wd] = w_emb_f[wm[w_off[i] : w_off[i + 1]]].mean(axis=0)
        pooled[i, wd:] = c_emb_f[cm[c_off[i] : c_off[i + 1]]].mean(axis=0)

    x = layer_norm(pooled, mlp_sd["norm1.weight"], mlp_sd["norm1.bias"])
    h = layer_norm(x @ mlp_sd["fc1.weight"].T + mlp_sd["fc1.bias"], mlp_sd["norm2.weight"], mlp_sd["norm2.bias"])
    h = 0.5 * h * (1.0 + np.tanh(0.7978845608028654 * (h + 0.044715 * (h ** 3))))
    mlp_logits = (h @ mlp_sd["head.weight"].T + mlp_sd["head.bias"]) + (x @ mlp_sd["skip.weight"].T + mlp_sd["skip.bias"])
    mlp_probs = F.softmax(torch.from_numpy(mlp_logits / mlp_temp), dim=1).numpy()

    X_csr = combine_dual_to_csr(w_raw, w_off, c_raw, c_off, lin_b).multiply(lin_idf).tocsr()
    norms = np.sqrt(X_csr.multiply(X_csr).sum(axis=1)).A1
    norms[norms == 0] = 1.0
    X_csr = X_csr.multiply(1.0 / norms[:, None])
    lin_f = q_lin.astype(np.float32) * s_lin.astype(np.float32)[:, None]
    lin_logits = X_csr @ lin_f.T + lin_int
    lin_probs = F.softmax(torch.from_numpy(lin_logits / lin_temp), dim=1).numpy()
    return mlp_probs, lin_probs


def train_and_quantize_span_model() -> dict:
    """Train contextual word-span classifier (ctx=True, B=65,536) and check Dravidian/Eastern pure tokens on cm_span_dev."""
    with open(DATA_NEXT / "cm_span_train.jsonl", encoding="utf-8") as f:
        cm_tr = [json.loads(ln) for ln in f if ln.strip()]
    with open(DATA_NEXT / "cm_span_dev.jsonl", encoding="utf-8") as f:
        cm_dv = [json.loads(ln) for ln in f if ln.strip()]

    feats, ys = [], []
    for r in cm_tr:
        rep = 4 if r["source"].startswith("codemixbench_") else 1
        toks, tags = r["tokens"], r["tags"]
        for _ in range(rep):
            for idx, (tk, tg) in enumerate(zip(toks, tags)):
                if is_other_token(tk) or tg in ("other", "mixed"):
                    continue
                feats.append(extract_word_context_hashes(toks, idx, True))
                ys.append(0 if tg == "en" else 1)

    buckets = 65536
    X = hashes_to_csr(feats, buckets)
    tf = TfidfTransformer(sublinear_tf=False)
    clf = SGDClassifier(loss="log_loss", alpha=1.5e-5, max_iter=40, tol=1e-3, class_weight="balanced", random_state=42)
    clf.fit(tf.fit_transform(X), np.array(ys, dtype=np.int64))

    idf = tf.idf_.astype(np.float16)
    coef_q, coef_s = quantize_1d_int8(clf.coef_[0].astype(np.float32))
    intercept = float(clf.intercept_[0])
    idf_f = idf.astype(np.float32)

    def pred_q(toks):
        out = []
        for idx, tk in enumerate(toks):
            if is_other_token(tk):
                out.append(None)
                continue
            hs = extract_word_context_hashes(toks, idx, True)
            c = Counter(h % buckets for h in hs)
            ks = np.array(list(c.keys()), dtype=np.int32)
            ws = np.array([1.0 + math.log(c[int(k)]) for k in ks], dtype=np.float32) * idf_f[ks]
            nrm = float(np.linalg.norm(ws))
            if nrm > 0:
                ws /= nrm
            logit = float(np.dot(ws, coef_q[ks].astype(np.float32) * coef_s)) + intercept
            out.append(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit)))))
        return out

    m_q = eval_dev_tweets(cm_dv, pred_q)
    print("[train_final_next] Quantized Span Model on cm_span_dev:", m_q, flush=True)
    return {
        "buckets": buckets,
        "idf": idf,
        "coef_q": coef_q,
        "coef_s": coef_s,
        "intercept": intercept,
        "dev_metrics": m_q,
    }


def main() -> None:
    train_rows = load_jsonl(DATA_NEXT / "train_next.jsonl")
    dev_rows = load_jsonl(DATA_NEXT / "dev_next.jsonl")

    # 1. Load Latin MLP + WideLinear checkpoints
    mlp_ckpt = torch.load(EXP_DIR / "next_dual_mlp.pt", map_location="cpu", weights_only=True)
    lin_ckpt = joblib.load(EXP_DIR / "next_wide_lin.joblib")
    labels: List[str] = mlp_ckpt["labels"]
    cfg = mlp_ckpt["cfg"]
    assert labels == lin_ckpt["labels"]
    l2i = {l: i for i, l in enumerate(labels)}

    dv_lat = [r for r in dev_rows if r["script_type"] in ("romanized", "english")]
    X_dv = [r["text"] for r in dv_lat]
    y_dv = [r["lang"] for r in dv_lat]
    y_dv_idx = np.array([l2i[y] for y in y_dv], dtype=np.int64)
    core_labels = sorted({l for l in labels if LANG_BY_CODE[l].tier == 1})

    dv_w, dv_wo, dv_c, dv_co = pack_dual_features(X_dv)

    mlp_sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in mlp_ckpt["state_dict"].items()}
    qw_emb, sw_emb = quantize_per_row_int8(mlp_sd["w_emb.weight"])
    qc_emb, sc_emb = quantize_per_row_int8(mlp_sd["c_emb.weight"])
    q_lin, s_lin = quantize_per_row_int8(lin_ckpt["coef"])
    lin_idf_f16 = lin_ckpt["idf"].astype(np.float16)

    mlp_p, lin_p = eval_quantized_latin_next(
        dv_w, dv_wo, dv_c, dv_co,
        qw_emb, sw_emb, qc_emb, sc_emb,
        mlp_sd, float(mlp_ckpt["temp"]),
        q_lin, s_lin, lin_idf_f16.astype(np.float32), lin_ckpt["intercept"], float(lin_ckpt["temp"]),
        cfg["w_b"], cfg["c_b"], int(lin_ckpt["buckets"]),
    )

    # Sweep length-aware blend (w_short for <=4 words, w_long for >=5 words) on dev_next
    wc_arr = np.array([len(t.split()) for t in X_dv])
    is_short = wc_arr <= 4
    best_pair = (0.45, 0.50)
    best_score = -1.0
    for ws in (0.35, 0.45, 0.55):
        for wl in (0.45, 0.50, 0.55):
            w_vec = np.where(is_short, ws, wl)[:, None].astype(np.float32)
            probs = w_vec * mlp_p + (1.0 - w_vec) * lin_p
            preds = [labels[i] for i in probs.argmax(1)]
            m_all = evaluate_predictions(y_dv, preds, labels)
            m_sh = evaluate_predictions(list(np.array(y_dv)[is_short]), list(np.array(preds)[is_short]))
            score = m_all["macro_f1"] + 0.35 * m_sh["accuracy"]
            if score > best_score:
                best_score = score
                best_pair = (ws, wl)
                best_probs = probs
    w_short, w_long = best_pair
    preds_best = [labels[i] for i in best_probs.argmax(1)]
    m_all = evaluate_predictions(y_dv, preds_best, labels)
    c_idx = [i for i, y in enumerate(y_dv) if y in core_labels]
    m_core = evaluate_predictions([y_dv[i] for i in c_idx], [preds_best[i] for i in c_idx], core_labels)
    ece_best = compute_ece(best_probs, y_dv_idx)
    print(
        f"[train_final_next] Quantized Latin Selected (w_short={w_short}, w_long={w_long}): "
        f"All Acc={m_all['accuracy']:.5f} F1={m_all['macro_f1']:.5f} | "
        f"Core12 Acc={m_core['accuracy']:.5f} F1={m_core['macro_f1']:.5f} | ECE={ece_best:.5f}",
        flush=True,
    )

    # 2. Train Span Classifier
    span_info = train_and_quantize_span_model()

    # 3. Train Native Specialists v2 (Devanagari B=131072, Bengali B=16384, Arabic B=16384) using Dual features!
    native_raw = {}
    native_dev_metrics = {}
    for script_family, buckets, alpha in [("Devanagari", 131072, 1.5e-6), ("Bengali", 16384, 3e-6), ("Arabic", 16384, 3e-6)]:
        allowed = set(SCRIPT_TO_LANGS[script_family])
        tr_n = [r for r in train_rows if r["script_type"] == "native" and r["lang"] in allowed and analyze_scripts(r["text"])["dominant_script"] == script_family]
        dv_n = [r for r in dev_rows if r["script_type"] == "native" and r["lang"] in allowed and analyze_scripts(r["text"])["dominant_script"] == script_family]
        n_labels = sorted({r["lang"] for r in tr_n})
        nl2i = {l: i for i, l in enumerate(n_labels)}
        tr_nw, tr_nwo, tr_nc, tr_nco = pack_dual_features([r["text"] for r in tr_n])
        dv_nw, dv_nwo, dv_nc, dv_nco = pack_dual_features([r["text"] for r in dv_n])
        tf_n = TfidfTransformer(sublinear_tf=False)
        X_tr_ntf = tf_n.fit_transform(combine_dual_to_csr(tr_nw, tr_nwo, tr_nc, tr_nco, buckets))
        X_dv_ntf = tf_n.transform(combine_dual_to_csr(dv_nw, dv_nwo, dv_nc, dv_nco, buckets))
        clf_n = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=45, tol=1e-3, random_state=42)
        clf_n.fit(X_tr_ntf, np.array([nl2i[r["lang"]] for r in tr_n], dtype=np.int64))
        n_logits = X_dv_ntf @ clf_n.coef_.T + clf_n.intercept_
        n_temp = fit_temperature(n_logits, np.array([nl2i[r["lang"]] for r in dv_n], dtype=np.int64))
        nm = evaluate_predictions([r["lang"] for r in dv_n], [n_labels[i] for i in n_logits.argmax(1)], n_labels)
        print(f"  [Native-{script_family:10s}] Acc={nm['accuracy']:.5f} F1={nm['macro_f1']:.5f} (T={n_temp})", flush=True)
        native_dev_metrics[script_family] = nm
        native_raw[script_family] = {
            "buckets": buckets,
            "idf": tf_n.idf_.astype(np.float32),
            "coef": clf_n.coef_.astype(np.float32),
            "intercept": clf_n.intercept_.astype(np.float32),
            "labels": n_labels,
            "temp": n_temp,
        }

    # 4. Pack aligned binary bundle: lipi-next-v2.bin.gz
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

    add_tensor("latn.mlp.w_emb_q", qw_emb)
    add_tensor("latn.mlp.w_emb_s", sw_emb)
    add_tensor("latn.mlp.c_emb_q", qc_emb)
    add_tensor("latn.mlp.c_emb_s", sc_emb)
    for k in ("norm1.weight", "norm1.bias", "fc1.weight", "fc1.bias", "norm2.weight", "norm2.bias", "head.weight", "head.bias", "skip.weight", "skip.bias"):
        add_tensor(f"latn.mlp.{k}", mlp_sd[k])

    add_tensor("latn.lin.idf", lin_idf_f16)
    add_tensor("latn.lin.coef_q", q_lin)
    add_tensor("latn.lin.coef_s", s_lin)
    add_tensor("latn.lin.intercept", lin_ckpt["intercept"].astype(np.float32))

    # Contextual Span Model tensors
    add_tensor("span.idf", span_info["idf"])
    add_tensor("span.coef_q", span_info["coef_q"])

    native_meta = {}
    for sc_name, info in native_raw.items():
        qn, sn = quantize_per_row_int8(info["coef"])
        add_tensor(f"nat.{sc_name}.idf", info["idf"].astype(np.float16))
        add_tensor(f"nat.{sc_name}.coef_q", qn)
        add_tensor(f"nat.{sc_name}.coef_s", sn)
        add_tensor(f"nat.{sc_name}.intercept", info["intercept"].astype(np.float32))
        native_meta[sc_name] = {
            "buckets": int(info["buckets"]),
            "labels": info["labels"],
            "temp": float(info["temp"]),
        }

    header = {
        "format": "lipi-next-v2",
        "version": "2.0.0",
        "latin": {
            "labels": labels,
            "w_mlp_short": w_short,
            "w_mlp_long": w_long,
            "w_buckets": cfg["w_b"],
            "w_dim": cfg["w_d"],
            "c_buckets": cfg["c_b"],
            "c_dim": cfg["c_d"],
            "hidden_dim": cfg["h_d"],
            "mlp_temp": float(mlp_ckpt["temp"]),
            "lin_buckets": int(lin_ckpt["buckets"]),
            "lin_temp": float(lin_ckpt["temp"]),
            "max_words": 84,
            "max_chars": 440,
        },
        "span": {
            "buckets": span_info["buckets"],
            "coef_s": span_info["coef_s"],
            "intercept": span_info["intercept"],
        },
        "native": native_meta,
        "tensors": manifest_tensors,
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_pad = (-(8 + len(header_bytes))) % 4
    header_bytes_padded = header_bytes + (b" " * header_pad)
    raw_bundle = b"LIPI" + struct.pack("<I", len(header_bytes_padded)) + header_bytes_padded + b"".join(blobs)

    out_gz = MODEL_NEXT_DIR / "weights" / "lipi-next-v2.bin.gz"
    with gzip.open(out_gz, "wb", compresslevel=9) as f:
        f.write(raw_bundle)

    raw_bytes = len(raw_bundle)
    gz_bytes = out_gz.stat().st_size

    cfg_out = {
        "name": "Lipi Next",
        "version": "2.0.0",
        "architecture": "Three-Stage Script-Routed DualBagSubwordMLP + Wide-262k WordBigram Linear + Native Dual Specialists + Contextual Word-Span CodeMix Tagger",
        "latin_classes": labels,
        "native_specialists": native_meta,
        "span_model": {"buckets": span_info["buckets"], "dev_metrics": span_info["dev_metrics"]},
        "dev_metrics_quantized": {"all_21_romanized_en": m_all, "core_12": m_core, "ece": ece_best, "native": native_dev_metrics},
        "raw_bundle_bytes": raw_bytes,
        "compressed_bundle_bytes": gz_bytes,
        "raw_size_mib": round(raw_bytes / 1048576, 3),
        "raw_size_mb": round(raw_bytes / 1000000, 3),
        "compressed_size_mib": round(gz_bytes / 1048576, 3),
        "compressed_size_mb": round(gz_bytes / 1000000, 3),
    }
    (MODEL_NEXT_DIR / "config" / "config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

    # Compute exact parameter counts for model card & final report
    mlp_params = sum(int(np.prod(v.shape)) for v in mlp_sd.values())
    lin_params = int(np.prod(q_lin.shape)) + len(lin_ckpt["intercept"])
    span_params = int(len(span_info["coef_q"])) + 1
    nat_params = sum(int(np.prod(info["coef"].shape)) + len(info["intercept"]) for info in native_raw.values())
    meta_out = {
        "parameter_counts": {
            "latin_dual_mlp": mlp_params,
            "latin_wide_linear_262k": lin_params,
            "span_word_ctx_65k": span_params,
            "native_specialists_total": nat_params,
            "total_trainable_parameters": mlp_params + lin_params + span_params + nat_params,
        },
        "bundle_sizes": {
            "compressed_bytes": gz_bytes,
            "compressed_mib": round(gz_bytes / 1048576, 3),
            "compressed_mb": round(gz_bytes / 1000000, 3),
            "raw_bytes": raw_bytes,
            "raw_mib": round(raw_bytes / 1048576, 3),
            "raw_mb": round(raw_bytes / 1000000, 3),
        },
        "seed": 42,
        "dataset_version": "lipi-next-2026.12",
    }
    (MODEL_NEXT_DIR / "metadata" / "metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(
        f"\n[export] Raw: {raw_bytes:,} B ({raw_bytes/1048576:.2f} MiB / {raw_bytes/1e6:.2f} MB) | "
        f"Gzipped: {gz_bytes:,} B ({gz_bytes/1048576:.2f} MiB / {gz_bytes/1e6:.2f} MB) -> {out_gz}",
        flush=True,
    )


if __name__ == "__main__":
    main()
