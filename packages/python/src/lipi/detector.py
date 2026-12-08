"""Core Lipi inference engine using quantized int8 FNV-1a models and NumPy."""

from __future__ import annotations

import gzip
import json
import math
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .languages import (
    AMBIGUOUS_PAIRS,
    LANGUAGE_NAMES,
    UNIQUE_SCRIPT_LANG,
    detect_lexical_codemix,
    normalize_input,
    profile_scripts,
)

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "lipi-v1.bin.gz"


@dataclass(frozen=True)
class PredictionAlternative:
    language: str
    language_name: str
    confidence: float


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
        d = asdict(self)
        return d


def _fnv1a_32(s: str) -> int:
    h = 2166136261
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def _extract_fnv_hashes(text: str, max_tokens: int = 520) -> np.ndarray:
    norm = " ".join(text.lower().split())
    if not norm:
        return np.array([0], dtype=np.uint32)
    feats: List[int] = []
    for w in norm.split()[:45]:
        if len(w) >= 2:
            feats.append(_fnv1a_32("w:" + w))
    padded = f"^{norm}$"
    n = len(padded)
    per_k_cap = max(80, (max_tokens - 45) // 4)
    for k in (3, 4, 5, 2):
        if n >= k:
            limit = min(n - k + 1, per_k_cap)
            for i in range(limit):
                feats.append(_fnv1a_32(padded[i : i + k]))
    if not feats:
        feats.append(0)
    return np.array(feats[:max_tokens], dtype=np.uint32)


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
    """Fast, offline, privacy-first language detector for Indian languages."""

    def __init__(self, bundle_bytes: bytes) -> None:
        if bundle_bytes[:4] != b"LIPI":
            raise ValueError("Invalid Lipi model bundle header")
        header_len = struct.unpack("<I", bundle_bytes[4:8])[0]
        header = json.loads(bundle_bytes[8 : 8 + header_len].decode("utf-8"))
        payload = memoryview(bundle_bytes)[8 + header_len :]

        self.header = header
        self.latin_meta = header["latin"]
        self.latin_labels: List[str] = self.latin_meta["labels"]
        self.native_meta: Dict[str, dict] = header["native"]
        tensors_meta = header["tensors"]

        def load_tensor(name: str, as_f32: bool = False) -> np.ndarray:
            t = tensors_meta[name]
            arr = np.frombuffer(
                payload[t["offset"] : t["offset"] + t["length"]],
                dtype=np.dtype(t["dtype"]),
            ).reshape(t["shape"])
            return arr.astype(np.float32) if as_f32 else arr

        # Dequantize compact int8 tables into fast float32 lookup arrays (~15-20 MB in RAM)
        emb_q = load_tensor("latn.mlp.emb_q")
        emb_s = load_tensor("latn.mlp.emb_s", as_f32=True)
        self._mlp_emb = emb_q.astype(np.float32) * emb_s[:, None]
        self._mlp_norm1_w = load_tensor("latn.mlp.norm1.weight", as_f32=True)
        self._mlp_norm1_b = load_tensor("latn.mlp.norm1.bias", as_f32=True)
        self._mlp_fc1_w_t = load_tensor("latn.mlp.fc1.weight", as_f32=True).T
        self._mlp_fc1_b = load_tensor("latn.mlp.fc1.bias", as_f32=True)
        self._mlp_norm2_w = load_tensor("latn.mlp.norm2.weight", as_f32=True)
        self._mlp_norm2_b = load_tensor("latn.mlp.norm2.bias", as_f32=True)
        self._mlp_head_w_t = load_tensor("latn.mlp.head.weight", as_f32=True).T
        self._mlp_head_b = load_tensor("latn.mlp.head.bias", as_f32=True)
        self._mlp_skip_w_t = load_tensor("latn.mlp.skip.weight", as_f32=True).T
        self._mlp_skip_b = load_tensor("latn.mlp.skip.bias", as_f32=True)

        self._fnv_idf = load_tensor("latn.fnv.idf", as_f32=True)
        fnv_q = load_tensor("latn.fnv.coef_q")
        fnv_s = load_tensor("latn.fnv.coef_s", as_f32=True)
        self._fnv_coef_t = (fnv_q.astype(np.float32) * fnv_s[:, None]).T  # (B, C)
        self._fnv_int = load_tensor("latn.fnv.intercept", as_f32=True)

        self._native_models: Dict[str, dict] = {}
        for sc_name, meta in self.native_meta.items():
            nq = load_tensor(f"nat.{sc_name}.coef_q")
            ns = load_tensor(f"nat.{sc_name}.coef_s", as_f32=True)
            self._native_models[sc_name] = {
                "buckets": meta["buckets"],
                "labels": meta["labels"],
                "temp": meta["temp"],
                "idf": load_tensor(f"nat.{sc_name}.idf", as_f32=True),
                "coef_t": (nq.astype(np.float32) * ns[:, None]).T,
                "intercept": load_tensor(f"nat.{sc_name}.intercept", as_f32=True),
            }

    @classmethod
    def load(cls, model_path: Optional[Union[str, Path]] = None) -> "Lipi":
        path = Path(model_path) if model_path is not None else DEFAULT_WEIGHTS_PATH
        if not path.exists():
            raise FileNotFoundError(f"Lipi weights not found at: {path}")
        raw = path.read_bytes()
        if path.suffix == ".gz" or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return cls(raw)

    def _score_latin(self, raw_hashes: np.ndarray) -> np.ndarray:
        b_mlp = self.latin_meta["mlp_buckets"]
        ids_mlp = raw_hashes % b_mlp
        pooled = self._mlp_emb[ids_mlp].mean(axis=0)
        x = _layer_norm(pooled, self._mlp_norm1_w, self._mlp_norm1_b)
        h = _gelu(_layer_norm(x @ self._mlp_fc1_w_t + self._mlp_fc1_b, self._mlp_norm2_w, self._mlp_norm2_b))
        mlp_logits = (h @ self._mlp_head_w_t + self._mlp_head_b) + (x @ self._mlp_skip_w_t + self._mlp_skip_b)
        mlp_probs = _softmax(mlp_logits, self.latin_meta["mlp_temp"])

        b_fnv = self.latin_meta["fnv_buckets"]
        ids_fnv = raw_hashes % b_fnv
        uniq, cnt = np.unique(ids_fnv, return_counts=True)
        weights = (1.0 + np.log(cnt.astype(np.float32))) * self._fnv_idf[uniq]
        norm = float(np.linalg.norm(weights))
        if norm > 0.0:
            weights /= norm
        fnv_logits = weights @ self._fnv_coef_t[uniq] + self._fnv_int
        fnv_probs = _softmax(fnv_logits, self.latin_meta["fnv_temp"])

        w_mlp = self.latin_meta["w_mlp"]
        return w_mlp * mlp_probs + (1.0 - w_mlp) * fnv_probs

    def _score_native(self, raw_hashes: np.ndarray, script_family: str) -> Tuple[List[str], np.ndarray]:
        m = self._native_models[script_family]
        uniq, cnt = np.unique(raw_hashes % m["buckets"], return_counts=True)
        weights = (1.0 + np.log(cnt.astype(np.float32))) * m["idf"][uniq]
        norm = float(np.linalg.norm(weights))
        if norm > 0.0:
            weights /= norm
        logits = weights @ m["coef_t"][uniq] + m["intercept"]
        probs = _softmax(logits, m["temp"])
        return m["labels"], probs

    def detect(self, text: str, top_k: int = 3) -> DetectionResult:
        t0 = time.perf_counter()
        if not isinstance(text, str):
            raise TypeError("Input text must be a string")

        norm = normalize_input(text)
        sc_info = profile_scripts(norm)
        total_alpha = sc_info["total_alpha"]

        if not norm or total_alpha == 0:
            return DetectionResult(
                language="unknown",
                language_name="Unknown",
                writing_style="unknown",
                confidence=0.0,
                code_mixed=False,
                is_uncertain=True,
                is_ambiguous=False,
                script="Unknown",
                alternatives=[],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        dom_script = sc_info["dominant_script"]
        is_mixed_script = sc_info["is_mixed_script"]

        # When Latin and an Indic script are mixed (e.g. "आज का meeting बहुत important है"),
        # prioritize the Indic script identity and feed only the Indic-script text to native specialists.
        scoring_text = norm
        if dom_script == "Latin" and is_mixed_script:
            indic_counts = {k: v for k, v in sc_info["counts"].items() if k != "Latin"}
            if indic_counts:
                top_indic, top_indic_cnt = max(indic_counts.items(), key=lambda kv: kv[1])
                if top_indic_cnt >= 3 and (top_indic_cnt / total_alpha) >= 0.15:
                    dom_script = top_indic

        if dom_script != "Latin" and is_mixed_script:
            from .languages import classify_char_script
            kept_chars = [ch if (classify_char_script(ch) == dom_script or ch.isspace()) else " " for ch in norm]
            filtered = " ".join("".join(kept_chars).split())
            if filtered:
                scoring_text = filtered

        if dom_script in UNIQUE_SCRIPT_LANG:
            lang = UNIQUE_SCRIPT_LANG[dom_script]
            conf = round(float(min(0.999, max(0.80, sc_info["dominant_ratio"]))), 4)
            alts = [PredictionAlternative(lang, LANGUAGE_NAMES[lang], conf)]
            style = "mixed" if is_mixed_script else "native"
            return DetectionResult(
                language=lang,
                language_name=LANGUAGE_NAMES[lang],
                writing_style=style,
                confidence=conf,
                code_mixed=is_mixed_script,
                is_uncertain=total_alpha < 3,
                is_ambiguous=False,
                script=dom_script,
                alternatives=alts,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        max_tokens = self.latin_meta.get("max_tokens", 220)
        raw_hashes = _extract_fnv_hashes(scoring_text, max_tokens)

        if dom_script in self._native_models:
            cand_labels, probs = self._score_native(raw_hashes, dom_script)
            base_style = "mixed" if is_mixed_script else "native"
        else:
            cand_labels = self.latin_labels
            probs = self._score_latin(raw_hashes)
            base_style = "latin"

        order = np.argsort(-probs)
        top1_idx = int(order[0])
        top1_lang = cand_labels[top1_idx]
        top1_prob = float(probs[top1_idx])
        top2_lang = cand_labels[int(order[1])] if len(order) > 1 else top1_lang
        top2_prob = float(probs[int(order[1])]) if len(order) > 1 else 0.0

        # Short-input uncertainty guard
        is_uncertain = total_alpha < 4 or top1_prob < 0.45
        margin = top1_prob - top2_prob
        is_ambiguous = (
            margin < 0.16
            or (frozenset((top1_lang, top2_lang)) in AMBIGUOUS_PAIRS and top1_prob < 0.72 and top2_prob >= 0.15)
        )

        if base_style == "latin":
            if top1_lang == "en":
                writing_style = "english"
            elif is_mixed_script:
                writing_style = "mixed"
            else:
                writing_style = "romanized"
        else:
            writing_style = base_style

        code_mixed = detect_lexical_codemix(norm, top1_lang, is_mixed_script)
        alts = [
            PredictionAlternative(
                language=cand_labels[int(i)],
                language_name=LANGUAGE_NAMES.get(cand_labels[int(i)], cand_labels[int(i)]),
                confidence=round(float(probs[int(i)]), 4),
            )
            for i in order[: max(1, top_k)]
        ]

        return DetectionResult(
            language=top1_lang,
            language_name=LANGUAGE_NAMES.get(top1_lang, top1_lang),
            writing_style=writing_style,
            confidence=round(top1_prob, 4),
            code_mixed=code_mixed,
            is_uncertain=is_uncertain,
            is_ambiguous=is_ambiguous,
            script=dom_script,
            alternatives=alts,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def detect_batch(self, texts: Sequence[str], top_k: int = 3) -> List[DetectionResult]:
        return [self.detect(t, top_k=top_k) for t in texts]
