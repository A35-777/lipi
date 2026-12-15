"""Core Lipi inference engine supporting Lipi Next (v2.0.0) and legacy Lipi v1.0.0 bundles."""

from __future__ import annotations

from functools import lru_cache
import gzip
import json
import math
import re
import struct
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .languages import (
    AMBIGUOUS_PAIRS,
    LANGUAGE_NAMES,
    UNIQUE_SCRIPT_LANG,
    classify_char_script,
    count_script_alpha,
    detect_lexical_codemix,
    is_non_linguistic_token,
    normalize_input,
    profile_scripts,
)

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "lipi-next-v2.bin.gz"
_LEGACY_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "lipi-v1.bin.gz"

_ALPHA_RE = re.compile(r"[a-zA-Z]")
_ASCII_NON_ALPHA_RE = re.compile(r"[^a-zA-Z]")
_CLEAN_TOK_RE = re.compile(r"[^a-z]")
_HYPH_SUFFIX_RE = re.compile(
    r"^([a-z0-9']+)-(e|r|er|te|ta|il|ku|la|oda|nu|ki|lo|na|chi|cha|chya|mein|se)$"
)
_LEADING_TRIM = "#@\"'([{\u201c\u2018"
_TRAILING_TRIM = ".,!?;:\"'')]}\u201d\u2019\u2026\u2014\u2013"


@dataclass(frozen=True)
class PredictionAlternative:
    language: str
    language_name: str
    confidence: float


@dataclass(frozen=True)
class LanguageSegment:
    text: str
    language: str
    language_name: str
    writing_style: str
    confidence: float
    is_uncertain: bool = False


@dataclass(frozen=True)
class DetectionResult:
    language: str
    language_name: str
    writing_style: str
    confidence: float
    code_mixed: bool
    is_uncertain: bool
    is_ambiguous: bool
    script: str
    alternatives: List[PredictionAlternative]
    latency_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DetailedDetectionResult:
    primary_language: str
    language: str
    language_name: str
    writing_style: str
    confidence: float
    is_code_mixed: bool
    code_mixed: bool
    is_uncertain: bool
    is_ambiguous: bool
    script: str
    languages_detected: List[str]
    segments: List[LanguageSegment]
    alternatives: List[PredictionAlternative]
    latency_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


_FNV_CACHE: Dict[str, int] = {}


def _fnv1a_32(s: str) -> int:
    cached = _FNV_CACHE.get(s)
    if cached is not None:
        return cached
    h = 2166136261
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    if len(_FNV_CACHE) < 65536:
        _FNV_CACHE[s] = h
    return h


def _extract_v1_hashes(text: str, max_tokens: int = 520) -> np.ndarray:
    norm = " ".join(text.lower().split())
    if not norm:
        return np.array([0], dtype=np.uint32)
    fnv = _fnv1a_32
    feats: List[int] = [fnv("w:" + w) for w in norm.split()[:45] if len(w) >= 2]
    padded = f"^{norm}$"
    n = len(padded)
    per_k_cap = max(80, (max_tokens - 45) // 4)
    for k in (3, 4, 5, 2):
        if n >= k:
            limit = min(n - k + 1, per_k_cap)
            for i in range(limit):
                feats.append(fnv(padded[i : i + k]))
    if not feats:
        feats.append(0)
    return np.array(feats[:max_tokens], dtype=np.uint32)


def _extract_dual_hashes(text: str, max_words: int = 84, max_chars: int = 440) -> Tuple[np.ndarray, np.ndarray, int]:
    norm = " ".join(text.lower().split())
    if not norm:
        return np.array([0], dtype=np.uint32), np.array([0], dtype=np.uint32), 0
    fnv = _fnv1a_32
    words = norm.split()[:45]
    wc = len(words)
    lbin = "s1" if wc <= 2 else "s2" if wc <= 4 else "s3" if wc <= 10 else "s4"
    w_feats: List[int] = [fnv("L:" + lbin)]
    for wi, w in enumerate(words):
        w_feats.append(fnv("w:" + w))
        if wi + 1 < wc:
            w_feats.append(fnv("b:" + w + "_" + words[wi + 1]))

    padded = f"^{norm}$"
    pn = len(padded)
    per_k_cap = max(72, max_chars // 4)
    c_feats: List[int] = []
    for k in (3, 4, 5, 2):
        if pn >= k:
            limit = min(pn - k + 1, per_k_cap)
            for i in range(limit):
                c_feats.append(fnv(padded[i : i + k]))
    if not c_feats:
        c_feats.append(0)
    return (
        np.array(w_feats[:max_words], dtype=np.uint32),
        np.array(c_feats[:max_chars], dtype=np.uint32),
        wc,
    )


def _is_other_token(tok: str) -> bool:
    if is_non_linguistic_token(tok):
        return True
    return not _ALPHA_RE.search(tok)


def _clean_word(tok: str) -> str:
    return tok.lower().lstrip(_LEADING_TRIM).rstrip(_TRAILING_TRIM)


def _extract_word_ctx_hashes(tokens: List[str], idx: int) -> List[int]:
    fnv = _fnv1a_32
    raw = tokens[idx]
    w = _CLEAN_TOK_RE.sub("", _clean_word(raw))
    if not w:
        return [0]
    feats: List[int] = [fnv("W:" + w)]
    if "-" in raw:
        parts = raw.lower().split("-")
        if len(parts) >= 2 and parts[-1]:
            feats.append(fnv("HY:" + parts[-1]))
    padded = f"^{w}$"
    n = len(padded)
    for k in (2, 3, 4, 5):
        if n >= k:
            for i in range(n - k + 1):
                feats.append(fnv("C:" + padded[i : i + k]))
    lbin = "1" if len(w) <= 2 else "2" if len(w) <= 4 else "3" if len(w) <= 7 else "4"
    feats.append(fnv("LEN:" + lbin))

    if idx > 0:
        pw = _CLEAN_TOK_RE.sub("", _clean_word(tokens[idx - 1]))
        if pw and not _is_other_token(tokens[idx - 1]):
            feats.append(fnv("PW:" + pw))
            if len(pw) >= 2:
                feats.append(fnv("PSUF:" + pw[-2:]))
    else:
        feats.append(fnv("PW:<BOS>"))

    if idx + 1 < len(tokens):
        nw = _CLEAN_TOK_RE.sub("", _clean_word(tokens[idx + 1]))
        if nw and not _is_other_token(tokens[idx + 1]):
            feats.append(fnv("NW:" + nw))
            if len(nw) >= 2:
                feats.append(fnv("NSUF:" + nw[:2]))
    else:
        feats.append(fnv("NW:<EOS>"))
    return feats


def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / float(temp)
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = float(np.mean(x))
    var = float(np.mean((x - mu) ** 2))
    return (x - mu) / math.sqrt(var + eps) * w + b


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * (x ** 3))))


class Lipi:
    """Fast, offline, privacy-first language & code-mix detector for Indian languages."""

    def __init__(self, bundle_bytes: bytes) -> None:
        if not isinstance(bundle_bytes, (bytes, bytearray, memoryview)):
            raise TypeError("Lipi bundle_bytes must be bytes-like")
        if len(bundle_bytes) < 8 or bytes(bundle_bytes[:4]) != b"LIPI":
            raise ValueError("Invalid Lipi model bundle header (expected 'LIPI' magic bytes)")
        header_len = struct.unpack("<I", bundle_bytes[4:8])[0]
        if header_len == 0 or 8 + header_len > len(bundle_bytes):
            raise ValueError("Corrupted Lipi model bundle: invalid header length")
        try:
            header = json.loads(bytes(bundle_bytes[8 : 8 + header_len]).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupted Lipi model bundle header JSON: {exc}") from exc
        if "latin" not in header or "native" not in header or "tensors" not in header:
            raise ValueError("Corrupted Lipi model bundle: missing required metadata sections")
        payload = memoryview(bundle_bytes)[8 + header_len :]

        self.header = header
        self.bundle_format: str = header.get("format", "lipi-v1")
        self.version: str = header.get("version", "1.0.0")
        self.latin_meta = header["latin"]
        self.latin_labels: List[str] = self.latin_meta["labels"]
        self._en_idx: int = self.latin_labels.index("en") if "en" in self.latin_labels else -1
        self.native_meta: Dict[str, dict] = header["native"]
        tensors_meta = header["tensors"]

        def load_tensor(name: str, as_f32: bool = False) -> np.ndarray:
            t = tensors_meta.get(name)
            if t is None:
                raise ValueError(f"Corrupted Lipi model bundle: missing tensor metadata for '{name}'")
            off = int(t["offset"])
            length = int(t["length"])
            if off < 0 or length < 0 or off + length > len(payload):
                raise ValueError(f"Corrupted Lipi model bundle: truncated tensor payload for '{name}'")
            arr = np.frombuffer(
                payload[off : off + length],
                dtype=np.dtype(t["dtype"]),
            ).reshape(t["shape"])
            # Copy out of payload memoryview so the raw uncompressed buffer can be freed immediately.
            return np.array(arr, dtype=np.float32, copy=True) if as_f32 else np.array(arr, copy=True)

        if self.bundle_format == "lipi-next-v2":
            self._mlp_w_emb_q = load_tensor("latn.mlp.w_emb_q")
            self._mlp_w_emb_s = load_tensor("latn.mlp.w_emb_s", as_f32=True)
            self._mlp_c_emb_q = load_tensor("latn.mlp.c_emb_q")
            self._mlp_c_emb_s = load_tensor("latn.mlp.c_emb_s", as_f32=True)

            self._lin_idf = load_tensor("latn.lin.idf", as_f32=True)
            self._lin_coef_tq = np.ascontiguousarray(load_tensor("latn.lin.coef_q").T)
            self._lin_coef_s = load_tensor("latn.lin.coef_s", as_f32=True)
            self._lin_int = load_tensor("latn.lin.intercept", as_f32=True)

            sm = header["span"]
            self._has_span = True
            self._span_buckets = int(sm["buckets"])
            self._span_idf = load_tensor("span.idf", as_f32=True)
            sq = load_tensor("span.coef_q")
            self._span_coef = sq.astype(np.float32) * float(sm["coef_s"])
            self._span_int = float(sm["intercept"])
        else:
            self._mlp_emb_q = load_tensor("latn.mlp.emb_q")
            self._mlp_emb_s = load_tensor("latn.mlp.emb_s", as_f32=True)
            self._fnv_idf = load_tensor("latn.fnv.idf", as_f32=True)
            self._fnv_coef_tq = np.ascontiguousarray(load_tensor("latn.fnv.coef_q").T)
            self._fnv_coef_s = load_tensor("latn.fnv.coef_s", as_f32=True)
            self._fnv_int = load_tensor("latn.fnv.intercept", as_f32=True)
            self._has_span = False

        self._mlp_norm1_w = load_tensor("latn.mlp.norm1.weight", as_f32=True)
        self._mlp_norm1_b = load_tensor("latn.mlp.norm1.bias", as_f32=True)
        self._mlp_fc1_w_t = np.ascontiguousarray(load_tensor("latn.mlp.fc1.weight", as_f32=True).T)
        self._mlp_fc1_b = load_tensor("latn.mlp.fc1.bias", as_f32=True)
        self._mlp_norm2_w = load_tensor("latn.mlp.norm2.weight", as_f32=True)
        self._mlp_norm2_b = load_tensor("latn.mlp.norm2.bias", as_f32=True)
        self._mlp_head_w_t = np.ascontiguousarray(load_tensor("latn.mlp.head.weight", as_f32=True).T)
        self._mlp_head_b = load_tensor("latn.mlp.head.bias", as_f32=True)
        self._mlp_skip_w_t = np.ascontiguousarray(load_tensor("latn.mlp.skip.weight", as_f32=True).T)
        self._mlp_skip_b = load_tensor("latn.mlp.skip.bias", as_f32=True)

        self._native_models: Dict[str, dict] = {}
        for sc_name, meta in self.native_meta.items():
            nq = load_tensor(f"nat.{sc_name}.coef_q")
            ns = load_tensor(f"nat.{sc_name}.coef_s", as_f32=True)
            self._native_models[sc_name] = {
                "buckets": meta["buckets"],
                "labels": meta["labels"],
                "temp": meta["temp"],
                "idf": load_tensor(f"nat.{sc_name}.idf", as_f32=True),
                "coef_tq": np.ascontiguousarray(nq.T),
                "coef_s": ns,
                "intercept": load_tensor(f"nat.{sc_name}.intercept", as_f32=True),
            }

    @staticmethod
    def supported_languages() -> Dict[str, str]:
        """Return a mapping of the 23 supported ISO-style language codes to English names."""
        return {
            code: name
            for code, name in LANGUAGE_NAMES.items()
            if code not in ("unknown", "uncertain", "other")
        }

    @classmethod
    def load(cls, model_path: Optional[Union[str, Path]] = None) -> "Lipi":
        if model_path is not None:
            path = Path(model_path)
        elif DEFAULT_WEIGHTS_PATH.exists():
            path = DEFAULT_WEIGHTS_PATH
        elif _LEGACY_WEIGHTS_PATH.exists():
            path = _LEGACY_WEIGHTS_PATH
        else:
            path = DEFAULT_WEIGHTS_PATH

        if not path.exists():
            raise FileNotFoundError(
                f"Lipi weights not found at: {path}. Pass a valid .bin.gz weights path or omit model_path to load bundled weights."
            )
        if path.is_dir():
            raise ValueError(f"Expected a Lipi weights file, got directory: {path}")
        raw = path.read_bytes()
        if path.suffix == ".gz" or raw[:2] == b"\x1f\x8b":
            try:
                raw = gzip.decompress(raw)
            except (gzip.BadGzipFile, EOFError, OSError) as exc:
                raise ValueError(f"Failed to decompress Lipi weights at {path}: {exc}") from exc
        return cls(raw)

    def _score_latin(self, text: str) -> np.ndarray:
        if self.bundle_format != "lipi-next-v2":
            raw_hashes = _extract_v1_hashes(text, self.latin_meta.get("max_tokens", 520))
            b_mlp = self.latin_meta["mlp_buckets"]
            idx_m = raw_hashes % b_mlp
            pooled = (self._mlp_emb_q[idx_m].astype(np.float32) * self._mlp_emb_s[idx_m, None]).mean(axis=0)
            x = _layer_norm(pooled, self._mlp_norm1_w, self._mlp_norm1_b)
            h = _gelu(_layer_norm(x @ self._mlp_fc1_w_t + self._mlp_fc1_b, self._mlp_norm2_w, self._mlp_norm2_b))
            mlp_probs = _softmax(
                (h @ self._mlp_head_w_t + self._mlp_head_b) + (x @ self._mlp_skip_w_t + self._mlp_skip_b),
                self.latin_meta["mlp_temp"],
            )

            b_fnv = self.latin_meta["fnv_buckets"]
            uniq, cnt = np.unique(raw_hashes % b_fnv, return_counts=True)
            weights = (1.0 + np.log(cnt.astype(np.float32))) * self._fnv_idf[uniq]
            norm = float(np.linalg.norm(weights))
            if norm > 0.0:
                weights /= norm
            fnv_logits = (weights @ self._fnv_coef_tq[uniq].astype(np.float32)) * self._fnv_coef_s + self._fnv_int
            fnv_probs = _softmax(fnv_logits, self.latin_meta["fnv_temp"])
            w_mlp = self.latin_meta["w_mlp"]
            return w_mlp * mlp_probs + (1.0 - w_mlp) * fnv_probs

        wa, ca, wc = _extract_dual_hashes(
            text,
            self.latin_meta.get("max_words", 84),
            self.latin_meta.get("max_chars", 440),
        )
        wi = wa % self.latin_meta["w_buckets"]
        ci = ca % self.latin_meta["c_buckets"]
        w_pool = (self._mlp_w_emb_q[wi].astype(np.float32) * self._mlp_w_emb_s[wi, None]).mean(axis=0)
        c_pool = (self._mlp_c_emb_q[ci].astype(np.float32) * self._mlp_c_emb_s[ci, None]).mean(axis=0)
        pooled = np.concatenate([w_pool, c_pool])

        x = _layer_norm(pooled, self._mlp_norm1_w, self._mlp_norm1_b)
        h = _gelu(_layer_norm(x @ self._mlp_fc1_w_t + self._mlp_fc1_b, self._mlp_norm2_w, self._mlp_norm2_b))
        mlp_logits = (h @ self._mlp_head_w_t + self._mlp_head_b) + (x @ self._mlp_skip_w_t + self._mlp_skip_b)
        mlp_probs = _softmax(mlp_logits, self.latin_meta["mlp_temp"])

        b_lin = self.latin_meta["lin_buckets"]
        all_ids = np.concatenate([wa % b_lin, ca % b_lin])
        uniq, cnt = np.unique(all_ids, return_counts=True)
        weights = (1.0 + np.log(cnt.astype(np.float32))) * self._lin_idf[uniq]
        norm = float(np.linalg.norm(weights))
        if norm > 0.0:
            weights /= norm
        lin_logits = (weights @ self._lin_coef_tq[uniq].astype(np.float32)) * self._lin_coef_s + self._lin_int
        lin_probs = _softmax(lin_logits, self.latin_meta["lin_temp"])

        w_mlp = self.latin_meta["w_mlp_short"] if wc <= 4 else self.latin_meta["w_mlp_long"]
        return w_mlp * mlp_probs + (1.0 - w_mlp) * lin_probs

    def _score_native(self, text: str, script_family: str) -> Tuple[List[str], np.ndarray]:
        m = self._native_models[script_family]
        if self.bundle_format == "lipi-next-v2":
            wa, ca, _ = _extract_dual_hashes(text, 84, 440)
            all_ids = np.concatenate([wa % m["buckets"], ca % m["buckets"]])
        else:
            all_ids = _extract_v1_hashes(text, self.latin_meta.get("max_tokens", 520)) % m["buckets"]
        uniq, cnt = np.unique(all_ids, return_counts=True)
        weights = (1.0 + np.log(cnt.astype(np.float32))) * m["idf"][uniq]
        norm = float(np.linalg.norm(weights))
        if norm > 0.0:
            weights /= norm
        logits = (weights @ m["coef_tq"][uniq].astype(np.float32)) * m["coef_s"] + m["intercept"]
        return m["labels"], _softmax(logits, m["temp"])

    def score_span_tokens(self, tokens: List[str]) -> List[Optional[float]]:
        """Return P(indic | token, context) for each token, or None for non-alpha/symbol tokens."""
        if not self._has_span:
            return [None if _is_other_token(tk) else 0.5 for tk in tokens]
        probs: List[Optional[float]] = []
        b = self._span_buckets
        idf = self._span_idf
        coef = self._span_coef
        intercept = self._span_int
        for idx, tk in enumerate(tokens):
            if _is_other_token(tk):
                probs.append(None)
                continue
            hs = _extract_word_ctx_hashes(tokens, idx)
            c = Counter(h % b for h in hs)
            ks = np.fromiter(c.keys(), dtype=np.int32, count=len(c))
            ws = np.fromiter((1.0 + math.log(v) for v in c.values()), dtype=np.float32, count=len(c)) * idf[ks]
            nrm = float(np.linalg.norm(ws))
            if nrm > 0.0:
                ws /= nrm
            logit = float(np.dot(ws, coef[ks])) + intercept
            p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
            if "-" in tk and _HYPH_SUFFIX_RE.match(tk.lower().rstrip(".,!?;:")):
                p = max(p, 0.85)
            probs.append(p)
        return probs

    def _run_core(self, text: str, top_k: int, compute_segments: bool) -> Tuple[dict, List[LanguageSegment], List[str]]:
        if not isinstance(text, str):
            raise TypeError("Input text must be a string")
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer")

        norm = normalize_input(text)
        toks = norm.split() if norm else []
        if toks and ("@" in norm or "http" in norm.lower() or "www." in norm.lower()):
            scoring_base = " ".join(tk for tk in toks if not is_non_linguistic_token(tk))
        else:
            scoring_base = norm
        sc_info = profile_scripts(scoring_base)
        total_alpha = sc_info["total_alpha"]

        if not scoring_base or total_alpha == 0:
            segs: List[LanguageSegment] = []
            if compute_segments and toks:
                segs, _ = self._build_segments(norm, "unknown", False, token_probs=None)
            return (
                {
                    "language": "unknown",
                    "language_name": "Unknown",
                    "writing_style": "unknown",
                    "confidence": 0.0,
                    "code_mixed": False,
                    "is_uncertain": True,
                    "is_ambiguous": False,
                    "script": "Unknown",
                    "alternatives": [],
                },
                segs,
                [],
            )

        dom_script = sc_info["dominant_script"]
        is_mixed_script = sc_info["is_mixed_script"]
        scoring_text = scoring_base

        if dom_script == "Latin" and is_mixed_script:
            indic_counts = {k: v for k, v in sc_info["counts"].items() if k != "Latin"}
            if indic_counts:
                top_indic, top_indic_cnt = max(indic_counts.items(), key=lambda kv: kv[1])
                if top_indic_cnt >= 2 and (top_indic_cnt / total_alpha) >= 0.15:
                    dom_script = top_indic

        scoring_alpha = total_alpha
        if dom_script != "Latin" and is_mixed_script:
            kept_chars = [ch if (classify_char_script(ch) == dom_script or ch.isspace()) else " " for ch in scoring_base]
            filtered = " ".join("".join(kept_chars).split())
            if filtered:
                scoring_text = filtered
                scoring_alpha = count_script_alpha(filtered)

        # Fast path for unique Indic scripts
        if dom_script in UNIQUE_SCRIPT_LANG:
            lang = UNIQUE_SCRIPT_LANG[dom_script]
            conf = round(float(min(0.999, max(0.80, sc_info["dominant_ratio"]))), 4)
            alts = [PredictionAlternative(lang, LANGUAGE_NAMES[lang], conf)]
            style = "mixed" if is_mixed_script else "native"
            segs = []
            langs_det = [lang]
            if compute_segments:
                segs, langs_det = self._build_segments(norm, lang, is_mixed_script, token_probs=None)
            elif is_mixed_script and sc_info["counts"].get("Latin", 0) >= 2:
                langs_det = [lang, "en"]
            return (
                {
                    "language": lang,
                    "language_name": LANGUAGE_NAMES[lang],
                    "writing_style": style,
                    "confidence": conf,
                    "code_mixed": is_mixed_script,
                    "is_uncertain": scoring_alpha < 3,
                    "is_ambiguous": False,
                    "script": dom_script,
                    "alternatives": alts,
                },
                segs,
                langs_det,
            )

        tok_probs: Optional[List[Optional[float]]] = None
        cached_matrix_indic: Optional[str] = None

        if dom_script in self._native_models:
            cand_labels, probs = self._score_native(scoring_text, dom_script)
            base_style = "mixed" if is_mixed_script else "native"
            span_cm = False
        else:
            cand_labels = self.latin_labels
            probs_full = self._score_latin(scoring_text)
            base_style = "latin"
            span_cm = False
            probs = probs_full

            if self._has_span and len(toks) >= 2:
                en_prob_full = float(probs_full[self._en_idx]) if self._en_idx >= 0 else 0.0
                has_hyph_cand = any(
                    _HYPH_SUFFIX_RE.match(tk.lower().rstrip(".,!?;:")) for tk in toks if "-" in tk
                )
                if compute_segments or en_prob_full >= 0.05 or has_hyph_cand or detect_lexical_codemix(scoring_base, cand_labels[int(np.argmax(probs_full))], is_mixed_script):
                    tok_probs = self.score_span_tokens(toks)
                    ind_toks = []
                    lower_ind_toks = []
                    en_cnt = 0
                    has_hyph = False
                    max_p = 0.0
                    for tk, p in zip(toks, tok_probs):
                        if p is None:
                            continue
                        if p > max_p:
                            max_p = p
                        is_h = bool("-" in tk and _HYPH_SUFFIX_RE.match(tk.lower().rstrip(".,!?;:")))
                        if is_h:
                            has_hyph = True
                        alpha_ascii = _ASCII_NON_ALPHA_RE.sub("", tk)
                        is_title = len(alpha_ascii) >= 2 and alpha_ascii[0].isupper() and alpha_ascii[1:].islower()
                        if p >= 0.68:
                            ind_toks.append(tk)
                            if (not is_title and p >= 0.72) or is_h:
                                lower_ind_toks.append(tk)
                        elif p <= 0.35:
                            en_cnt += 1

                    strong_codemix = (len(lower_ind_toks) >= 2 and en_cnt >= 1) or (has_hyph and len(ind_toks) >= 1 and en_cnt >= 1)
                    single_strong = len(lower_ind_toks) == 1 and en_cnt >= 2 and max_p >= 0.92 and en_prob_full < 0.96
                    if strong_codemix or single_strong:
                        span_cm = True
                        p_ind = self._score_latin(" ".join(ind_toks))
                        if self._en_idx >= 0:
                            p_ind_no_en = p_ind.copy()
                            p_ind_no_en[self._en_idx] = 0.0
                            s_val = float(p_ind_no_en.sum())
                            if s_val > 0:
                                cached_matrix_indic = self.latin_labels[int(np.argmax(p_ind_no_en))]
                                p_ind_no_en /= s_val
                                w_ind = 0.72 if (len(lower_ind_toks) >= 2 or has_hyph or en_prob_full < 0.92) else 0.55
                                probs = (1.0 - w_ind) * probs_full + w_ind * p_ind_no_en

        order = np.argsort(-probs)
        top1_idx = int(order[0])
        top1_lang = cand_labels[top1_idx]
        top1_prob = float(probs[top1_idx])
        top2_lang = cand_labels[int(order[1])] if len(order) > 1 else top1_lang
        top2_prob = float(probs[int(order[1])]) if len(order) > 1 else 0.0

        min_alpha_req = 3 if dom_script in self._native_models else 4
        is_uncertain = (scoring_alpha < min_alpha_req) or (top1_prob < 0.45)
        margin = top1_prob - top2_prob
        is_ambiguous = (
            margin < 0.16
            or (frozenset((top1_lang, top2_lang)) in AMBIGUOUS_PAIRS and top1_prob < 0.72 and top2_prob >= 0.15)
        )

        lex_cm = detect_lexical_codemix(scoring_base, top1_lang, is_mixed_script)
        code_mixed = bool(is_mixed_script or span_cm or lex_cm)

        if base_style == "latin":
            if top1_lang == "en" and not code_mixed:
                writing_style = "english"
            elif is_mixed_script or (code_mixed and top1_lang == "en"):
                writing_style = "mixed"
            else:
                writing_style = "romanized"
        else:
            writing_style = base_style

        alts = [
            PredictionAlternative(
                language=cand_labels[int(i)],
                language_name=LANGUAGE_NAMES.get(cand_labels[int(i)], cand_labels[int(i)]),
                confidence=round(float(probs[int(i)]), 4),
            )
            for i in order[: max(1, top_k)]
        ]

        segs = []
        langs_det = [top1_lang]
        if compute_segments:
            if tok_probs is None and self._has_span:
                tok_probs = self.score_span_tokens(toks)
            segs, langs_det = self._build_segments(
                norm,
                top1_lang,
                code_mixed,
                token_probs=tok_probs,
                cached_matrix_indic=cached_matrix_indic,
            )
        elif code_mixed and top1_lang != "en":
            langs_det = [top1_lang, "en"]

        return (
            {
                "language": top1_lang,
                "language_name": LANGUAGE_NAMES.get(top1_lang, top1_lang),
                "writing_style": writing_style,
                "confidence": round(top1_prob, 4),
                "code_mixed": code_mixed,
                "is_uncertain": is_uncertain,
                "is_ambiguous": is_ambiguous,
                "script": dom_script,
                "alternatives": alts,
            },
            segs,
            langs_det,
        )

    def _build_segments(
        self,
        norm: str,
        primary_lang: str,
        code_mixed: bool,
        token_probs: Optional[List[Optional[float]]],
        cached_matrix_indic: Optional[str] = None,
    ) -> Tuple[List[LanguageSegment], List[str]]:
        toks = norm.split()
        if not toks:
            return [], []

        if token_probs is None and self._has_span:
            token_probs = self.score_span_tokens(toks)

        matrix_indic = cached_matrix_indic if cached_matrix_indic else primary_lang
        if primary_lang == "en" and not cached_matrix_indic and token_probs:
            ind_toks = [tk for tk, p in zip(toks, token_probs) if p is not None and p >= 0.62]
            if ind_toks:
                p_ind = self._score_latin(" ".join(ind_toks))
                if self._en_idx >= 0:
                    p_ind[self._en_idx] = 0.0
                matrix_indic = self.latin_labels[int(np.argmax(p_ind))]

        has_native_indic = any(
            profile_scripts(tk)["dominant_script"] not in ("Latin", "Unknown") for tk in toks
        )
        raw_tagged: List[Tuple[str, str, str, float, bool]] = []
        for idx, tk in enumerate(toks):
            sc = profile_scripts(tk)
            if sc["total_alpha"] == 0 or is_non_linguistic_token(tk):
                raw_tagged.append((tk, "other", "other", 1.0, False))
                continue

            dom = sc["dominant_script"]
            if dom != "Latin":
                if dom in UNIQUE_SCRIPT_LANG:
                    lg = UNIQUE_SCRIPT_LANG[dom]
                elif dom in self._native_models:
                    if primary_lang in self._native_models[dom]["labels"]:
                        lg = primary_lang
                    else:
                        nlbls, nprobs = self._score_native(tk, dom)
                        lg = nlbls[int(np.argmax(nprobs))]
                else:
                    lg = primary_lang
                raw_tagged.append((tk, lg, "native", 0.98, False))
                continue

            p_ind = token_probs[idx] if (token_probs and token_probs[idx] is not None) else 0.5
            alpha_len = sc["total_alpha"]
            if alpha_len < 2 or (0.40 <= p_ind <= 0.60) or (has_native_indic and alpha_len <= 2 and p_ind < 0.90):
                raw_tagged.append((tk, "uncertain", "uncertain", round(max(p_ind, 1.0 - p_ind), 4), True))
            elif p_ind > 0.60:
                lg = matrix_indic if matrix_indic != "en" else primary_lang
                raw_tagged.append((tk, lg, "romanized", round(p_ind, 4), False))
            else:
                raw_tagged.append((tk, "en", "english", round(1.0 - p_ind, 4), False))

        # Merge contiguous tokens with matching (language, writing_style), tracking exact mean confidence
        merged: List[Tuple[str, str, str, float, int, bool]] = []
        for tk, lg, st, conf, unc in raw_tagged:
            if merged and merged[-1][1] == lg and merged[-1][2] == st:
                prev_txt, _, _, c_sum, cnt, _ = merged[-1]
                merged[-1] = (f"{prev_txt} {tk}", lg, st, c_sum + conf, cnt + 1, unc)
            else:
                merged.append((tk, lg, st, conf, 1, unc))

        segments = [
            LanguageSegment(
                text=txt,
                language=lg,
                language_name=LANGUAGE_NAMES.get(lg, lg.title()),
                writing_style=st,
                confidence=round(c_sum / cnt, 4),
                is_uncertain=unc,
            )
            for txt, lg, st, c_sum, cnt, unc in merged
        ]

        lang_counts: Dict[str, int] = {}
        for seg in segments:
            if seg.language not in ("other", "uncertain", "unknown"):
                lang_counts[seg.language] = lang_counts.get(seg.language, 0) + len(seg.text.split())
        ordered = [k for k, _ in sorted(lang_counts.items(), key=lambda kv: -kv[1])]
        if primary_lang not in ("unknown", "uncertain") and primary_lang not in ordered:
            ordered.insert(0, primary_lang)
        elif primary_lang in ordered and ordered[0] != primary_lang:
            ordered.remove(primary_lang)
            ordered.insert(0, primary_lang)
        return segments, ordered

    def detect(self, text: str, top_k: int = 3) -> DetectionResult:
        """Detect the primary language, writing style, confidence, and ranked alternatives."""
        t0 = time.perf_counter()
        core, _, _ = self._run_core(text, top_k=top_k, compute_segments=False)
        return DetectionResult(**core, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3))

    def detect_detailed(self, text: str, top_k: int = 3) -> DetailedDetectionResult:
        """Detect language(s) along with word/span code-mixing segments."""
        t0 = time.perf_counter()
        core, segs, langs_det = self._run_core(text, top_k=top_k, compute_segments=True)
        return DetailedDetectionResult(
            primary_language=core["language"],
            language=core["language"],
            language_name=core["language_name"],
            writing_style=core["writing_style"],
            confidence=core["confidence"],
            is_code_mixed=core["code_mixed"],
            code_mixed=core["code_mixed"],
            is_uncertain=core["is_uncertain"],
            is_ambiguous=core["is_ambiguous"],
            script=core["script"],
            languages_detected=langs_det,
            segments=segs,
            alternatives=core["alternatives"],
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def detect_batch(self, texts: Sequence[str], top_k: int = 3) -> List[DetectionResult]:
        """Run `detect` over a sequence of strings."""
        if isinstance(texts, (str, bytes)):
            raise TypeError("detect_batch expects a sequence of strings, not a single string")
        return [self.detect(t, top_k=top_k) for t in texts]

    def detect_detailed_batch(self, texts: Sequence[str], top_k: int = 3) -> List[DetailedDetectionResult]:
        """Run `detect_detailed` over a sequence of strings."""
        if isinstance(texts, (str, bytes)):
            raise TypeError("detect_detailed_batch expects a sequence of strings, not a single string")
        return [self.detect_detailed(t, top_k=top_k) for t in texts]
