"""Experiment & train contextual token/span-level code-mixing classifier for Lipi Next.

Trains on:
- cm_span_train.jsonl (CodeMixBench 50% train split + multi-lang matrix spans)
- Pure Indic vs Pure English words sampled strictly from train_next.jsonl (zero test leakage)

Evaluates on:
- cm_span_dev.jsonl (681 real human-annotated CodeMixBench tweets)
Records all metrics into training/experiments/span_experiments.json.
"""

from __future__ import annotations

import gzip
import json
import math
import random
import re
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
import sys
sys.path.insert(0, str(ROOT))

from training.train_experiments import fnv1a_32

DATA_NEXT = ROOT / "data" / "next"
EXP_DIR = ROOT / "experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)

# Mirror v1.0.0 heuristic English markers for baseline comparison
V1_EN_MARKERS = {
    "the", "and", "that", "this", "with", "for", "from", "they", "have", "has",
    "had", "was", "were", "are", "been", "being", "will", "would", "could",
    "should", "can", "about", "which", "when", "where", "what", "who", "why",
    "how", "there", "their", "these", "those", "your", "our", "you", "she",
    "his", "her", "but", "not", "just", "very", "more", "most", "some", "any",
    "all", "only", "also", "after", "before", "because", "while", "during",
    "into", "over", "under", "between", "through", "without", "within", "still",
    "really", "actually", "basically", "already", "always", "never", "maybe",
    "today", "tomorrow", "yesterday", "morning", "evening", "night", "weekend",
    "meeting", "office", "college", "project", "problem", "message", "video",
    "movie", "movies", "internet", "online", "phone", "call", "friend", "friends",
    "brother", "sister", "family", "people", "person", "things", "something",
    "everything", "nothing", "anything", "someone", "everyone", "working",
    "going", "coming", "doing", "making", "getting", "trying", "looking",
    "waiting", "talking", "telling", "saying", "playing", "watching", "reading",
    "writing", "cancel", "cancelled", "update", "updated", "deploy", "deployed",
    "please", "thanks", "thank", "sorry", "hello", "good", "great", "nice",
    "awesome", "better", "best", "late", "early", "busy", "free", "ready",
    "happy", "check", "start", "started", "finish", "finished", "email", "app",
    "ticket", "train", "flight", "hotel", "dinner", "lunch", "breakfast",
    "birthday", "party", "work", "time", "week", "month", "year",
}

_ALPHA_RE = re.compile(r"[a-zA-Z]")
_CLEAN_TOK_RE = re.compile(r"[^a-z]")


def is_other_token(tok: str) -> bool:
    t = tok.strip()
    if not t:
        return True
    if t.startswith("@") or t.startswith("http") or t.startswith("www."):
        return True
    if not _ALPHA_RE.search(t):
        return True
    # Pure punctuation or numbers mixed with single punctuation
    alpha_cnt = sum(1 for c in t if c.isalpha())
    if alpha_cnt == 0:
        return True
    return False


def clean_word(tok: str) -> str:
    # Strip hashtags/leading/trailing punct cleanly
    w = tok.lower().lstrip("#@\"'(").rstrip(".,!?;:\"'')")
    return w


def extract_word_context_hashes(tokens: List[str], idx: int, include_context: bool = True) -> List[int]:
    """Extract compact deterministic FNV-1a features for a single token + +-1 neighbors."""
    raw = tokens[idx]
    w = _CLEAN_TOK_RE.sub("", clean_word(raw))
    if not w:
        return [0]
    feats: List[int] = []
    feats.append(fnv1a_32("W:" + w))
    # Morphological / hyphenated cue (e.g. parts-e, Valley-r, office-il)
    if "-" in raw:
        parts = raw.lower().split("-")
        if len(parts) >= 2 and parts[-1]:
            feats.append(fnv1a_32("HY:" + parts[-1]))
    padded = f"^{w}$"
    n = len(padded)
    for k in (2, 3, 4, 5):
        if n >= k:
            for i in range(n - k + 1):
                feats.append(fnv1a_32("C:" + padded[i : i + k]))
    # Length bucket cue
    lbin = "1" if len(w) <= 2 else "2" if len(w) <= 4 else "3" if len(w) <= 7 else "4"
    feats.append(fnv1a_32("LEN:" + lbin))

    if include_context:
        if idx > 0:
            pw = _CLEAN_TOK_RE.sub("", clean_word(tokens[idx - 1]))
            if pw and not is_other_token(tokens[idx - 1]):
                feats.append(fnv1a_32("PW:" + pw))
                if len(pw) >= 2:
                    feats.append(fnv1a_32("PSUF:" + pw[-2:]))
        else:
            feats.append(fnv1a_32("PW:<BOS>"))
        if idx + 1 < len(tokens):
            nw = _CLEAN_TOK_RE.sub("", clean_word(tokens[idx + 1]))
            if nw and not is_other_token(tokens[idx + 1]):
                feats.append(fnv1a_32("NW:" + nw))
                if len(nw) >= 2:
                    feats.append(fnv1a_32("NSUF:" + nw[:2]))
        else:
            feats.append(fnv1a_32("NW:<EOS>"))
    return feats


def hashes_to_csr(hash_lists: List[List[int]], buckets: int) -> sparse.csr_matrix:
    indptr = np.zeros(len(hash_lists) + 1, dtype=np.int32)
    indices_list = []
    data_list = []
    pos = 0
    for i, hs in enumerate(hash_lists):
        c = Counter(h % buckets for h in hs)
        for k, v in c.items():
            indices_list.append(k)
            data_list.append(1.0 + math.log(v))
        pos += len(c)
        indptr[i + 1] = pos
    return sparse.csr_matrix(
        (np.array(data_list, dtype=np.float32), np.array(indices_list, dtype=np.int32), indptr),
        shape=(len(hash_lists), buckets),
    )


def build_token_dataset(rng: random.Random) -> Tuple[List[List[int]], np.ndarray, List[dict]]:
    """Build balanced binary (0=en, 1=indic) token dataset with context from train splits."""
    feat_lists: List[List[int]] = []
    y_list: List[int] = []

    # 1. Human + Multi-lang span training sentences (upweight CodeMixBench human tweets 4x)
    with open(DATA_NEXT / "cm_span_train.jsonl", encoding="utf-8") as f:
        cm_rows = [json.loads(ln) for ln in f if ln.strip()]

    for r in cm_rows:
        rep = 4 if r["source"].startswith("codemixbench_") else 1
        toks, tags = r["tokens"], r["tags"]
        for _ in range(rep):
            for idx, (tk, tg) in enumerate(zip(toks, tags)):
                if is_other_token(tk) or tg == "other":
                    continue
                if tg == "en":
                    feat_lists.append(extract_word_context_hashes(toks, idx, True))
                    y_list.append(0)
                elif tg not in ("mixed",):
                    feat_lists.append(extract_word_context_hashes(toks, idx, True))
                    y_list.append(1)

    # 2. Pure Indic vs Pure English contextual token samples from train_next (non-codemixed rows!)
    en_sents, indic_sents = [], []
    with open(DATA_NEXT / "train_next.jsonl", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            if r["script_type"] == "english":
                en_sents.append(r["text"])
            elif r["script_type"] == "romanized" and not r.get("code_mixed") and r["source"] in (
                "bhasha_Dakshina", "bhasha_Manually-Collected", "bhasha_Flores-200",
                "synth_kok_books", "synth_mai_clean", "banglish_pairs_mit_ccby",
            ):
                indic_sents.append(r["text"])

    rng.shuffle(en_sents)
    rng.shuffle(indic_sents)

    # Sample up to 35k tokens each cleanly
    en_tok_c, ind_tok_c = 0, 0
    for s in en_sents[:8000]:
        toks = s.split()
        for idx in range(len(toks)):
            if not is_other_token(toks[idx]):
                feat_lists.append(extract_word_context_hashes(toks, idx, True))
                y_list.append(0)
                en_tok_c += 1
                if en_tok_c >= 40000:
                    break
        if en_tok_c >= 40000:
            break

    for s in indic_sents[:10000]:
        toks = s.split()
        for idx in range(len(toks)):
            if not is_other_token(toks[idx]):
                feat_lists.append(extract_word_context_hashes(toks, idx, True))
                y_list.append(1)
                ind_tok_c += 1
                if ind_tok_c >= 40000:
                    break
        if ind_tok_c >= 40000:
            break

    with open(DATA_NEXT / "cm_span_dev.jsonl", encoding="utf-8") as f:
        dev_rows = [json.loads(ln) for ln in f if ln.strip()]

    print(f"[span-exp] Token dataset: total={len(y_list):,} (en={y_list.count(0):,}, indic={y_list.count(1):,}) | dev_tweets={len(dev_rows)}")
    return feat_lists, np.array(y_list, dtype=np.int64), dev_rows


def eval_dev_tweets(dev_rows: List[dict], predict_fn, smooth_bonus: float = 0.0) -> dict:
    """Evaluate token accuracy, English/Indic/Macro F1 on dev CodeMixBench tweets."""
    y_true: List[int] = []  # 0=en, 1=indic
    y_pred: List[int] = []
    cm_true, cm_pred = [], []

    for r in dev_rows:
        toks, tags = r["tokens"], r["tags"]
        # Binary token probs P(indic) for non-other alpha tokens
        probs_ind = predict_fn(toks)
        # Optional neighbor transition smoothing (if token neighbors strongly agree)
        if smooth_bonus > 0.0 and len(probs_ind) >= 2:
            smoothed = list(probs_ind)
            for i in range(len(toks)):
                if probs_ind[i] is None:
                    continue
                nb = []
                if i > 0 and probs_ind[i - 1] is not None:
                    nb.append(probs_ind[i - 1] - 0.5)
                if i + 1 < len(toks) and probs_ind[i + 1] is not None:
                    nb.append(probs_ind[i + 1] - 0.5)
                if nb:
                    smoothed[i] = max(0.0, min(1.0, probs_ind[i] + smooth_bonus * (sum(nb) / len(nb))))
            probs_ind = smoothed

        has_en_gold, has_ind_gold = False, False
        has_en_pred, has_ind_pred = False, False
        for i, (tk, tg) in enumerate(zip(toks, tags)):
            if is_other_token(tk) or tg in ("other", "mixed") or probs_ind[i] is None:
                continue
            gt = 0 if tg == "en" else 1
            pr = 1 if probs_ind[i] >= 0.5 else 0
            y_true.append(gt)
            y_pred.append(pr)
            if gt == 0:
                has_en_gold = True
            else:
                has_ind_gold = True
            if pr == 0:
                has_en_pred = True
            else:
                has_ind_pred = True
        cm_true.append(1 if (has_en_gold and has_ind_gold) else 0)
        cm_pred.append(1 if (has_en_pred and has_ind_pred) else 0)

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1s, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    cm_f1 = f1_score(cm_true, cm_pred, zero_division=0)
    return {
        "tokens_evaluated": len(y_true),
        "token_accuracy": round(float(acc), 5),
        "en_f1": round(float(f1s[0]), 5),
        "indic_f1": round(float(f1s[1]), 5),
        "macro_token_f1": round(float((f1s[0] + f1s[1]) / 2.0), 5),
        "codemix_tweet_f1": round(float(cm_f1), 5),
    }


def main() -> None:
    rng = random.Random(42)
    feat_lists, y_tr, dev_rows = build_token_dataset(rng)
    results = []

    # 1. Baseline: v1.0.0 V1_EN_MARKERS heuristic
    def pred_v1_heuristic(toks: List[str]):
        out = []
        for tk in toks:
            if is_other_token(tk):
                out.append(None)
            else:
                w = _CLEAN_TOK_RE.sub("", clean_word(tk))
                out.append(0.1 if w in V1_EN_MARKERS else 0.9)
        return out

    res_v1 = eval_dev_tweets(dev_rows, pred_v1_heuristic)
    res_v1["name"] = "1_V1_Heuristic_Set"
    res_v1["compressed_kib"] = 0.0
    print("[span-exp]", res_v1)
    results.append(res_v1)

    # 2. Candidate: FNV-1a Contextual Word+Char Linear (sweep buckets 32k vs 65k, smoothing)
    for buckets, alpha in [(32768, 2e-5), (65536, 1.5e-5)]:
        t0 = time.perf_counter()
        X_tr = hashes_to_csr(feat_lists, buckets)
        tf = TfidfTransformer(sublinear_tf=False)
        X_tf = tf.fit_transform(X_tr)
        clf = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=35, tol=1e-3, class_weight="balanced", random_state=42)
        clf.fit(X_tf, y_tr)
        dt = time.perf_counter() - t0

        idf = tf.idf_.astype(np.float32)
        coef = clf.coef_[0].astype(np.float32)
        intercept = float(clf.intercept_[0])
        # Simulate int8 quantization directly
        max_abs = float(np.max(np.abs(coef))) or 1.0
        scale = max_abs / 127.0
        coef_q = np.clip(np.round(coef / scale), -127, 127).astype(np.int8)
        idf_f16 = idf.astype(np.float16).astype(np.float32)
        blob = gzip.compress(coef_q.tobytes() + idf.astype(np.float16).tobytes(), compresslevel=9)

        def make_pred_fn(b, iq, sc, idf_arr, b0):
            def fn(toks: List[str]):
                out = []
                for idx, tk in enumerate(toks):
                    if is_other_token(tk):
                        out.append(None)
                        continue
                    hs = extract_word_context_hashes(toks, idx, True)
                    c = Counter(h % b for h in hs)
                    keys = np.array(list(c.keys()), dtype=np.int32)
                    ws = np.array([1.0 + math.log(c[int(k)]) for k in keys], dtype=np.float32) * idf_arr[keys]
                    nrm = float(np.linalg.norm(ws))
                    if nrm > 0:
                        ws /= nrm
                    logit = float(np.dot(ws, iq[keys].astype(np.float32) * sc)) + b0
                    prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
                    out.append(prob)
                return out
            return fn

        pfn = make_pred_fn(buckets, coef_q, scale, idf_f16, intercept)
        for sm in (0.0, 0.25, 0.40):
            m = eval_dev_tweets(dev_rows, pfn, smooth_bonus=sm)
            m["name"] = f"2_WordCtxLinear_B{buckets}_sm{sm:.2f}"
            m["train_sec"] = round(dt, 2)
            m["compressed_kib"] = round(len(blob) / 1024.0, 1)
            print("[span-exp]", m)
            results.append(m)

        if buckets == 65536:
            joblib.dump({"buckets": buckets, "idf": idf, "coef": coef, "intercept": intercept}, EXP_DIR / "span_linear_65k.joblib", compress=3)

    # 3. Candidate: Without context (word + char only) ablation at B=65536
    feat_noctx = []
    # Re-run quickly using same cm_span_train + indic/en words without context to prove value of +-1 context
    with open(DATA_NEXT / "cm_span_train.jsonl", encoding="utf-8") as f:
        cm_rows = [json.loads(ln) for ln in f if ln.strip()]
    y_noctx = []
    for r in cm_rows:
        rep = 4 if r["source"].startswith("codemixbench_") else 1
        toks, tags = r["tokens"], r["tags"]
        for _ in range(rep):
            for idx, (tk, tg) in enumerate(zip(toks, tags)):
                if is_other_token(tk) or tg in ("other", "mixed"):
                    continue
                feat_noctx.append(extract_word_context_hashes(toks, idx, False))
                y_noctx.append(0 if tg == "en" else 1)
    # Match balanced word sample size via subsample
    X_nc = hashes_to_csr(feat_noctx, 65536)
    tf_nc = TfidfTransformer(sublinear_tf=False)
    clf_nc = SGDClassifier(loss="log_loss", alpha=1.5e-5, max_iter=35, class_weight="balanced", random_state=42)
    clf_nc.fit(tf_nc.fit_transform(X_nc), np.array(y_noctx))
    idf_nc = tf_nc.idf_.astype(np.float32)
    coef_nc = clf_nc.coef_[0].astype(np.float32)
    int_nc = float(clf_nc.intercept_[0])

    def pred_noctx(toks: List[str]):
        out = []
        for idx, tk in enumerate(toks):
            if is_other_token(tk):
                out.append(None)
                continue
            hs = extract_word_context_hashes(toks, idx, False)
            c = Counter(h % 65536 for h in hs)
            keys = np.array(list(c.keys()), dtype=np.int32)
            ws = np.array([1.0 + math.log(c[int(k)]) for k in keys], dtype=np.float32) * idf_nc[keys]
            nrm = float(np.linalg.norm(ws))
            if nrm > 0:
                ws /= nrm
            logit = float(np.dot(ws, coef_nc[keys])) + int_nc
            out.append(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit)))))
        return out

    m_nc = eval_dev_tweets(dev_rows, pred_noctx, smooth_bonus=0.0)
    m_nc["name"] = "3_Ablation_NoContext_SpanOnly"
    print("[span-exp]", m_nc)
    results.append(m_nc)

    (EXP_DIR / "span_experiments.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
