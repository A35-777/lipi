"""Language metadata, Unicode script profiling, and lexical code-mixing signals for Lipi."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Optional, Set, Tuple

LANGUAGE_NAMES: Dict[str, str] = {
    "hi": "Hindi",
    "ta": "Tamil",
    "bn": "Bengali",
    "te": "Telugu",
    "mr": "Marathi",
    "gu": "Gujarati",
    "kn": "Kannada",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "ur": "Urdu",
    "sd": "Sindhi",
    "en": "English",
    "as": "Assamese",
    "ne": "Nepali",
    "or": "Odia",
    "sa": "Sanskrit",
    "mai": "Maithili",
    "kok": "Konkani",
    "ks": "Kashmiri",
    "brx": "Bodo",
    "mni": "Manipuri",
    "doi": "Dogri",
    "sat": "Santali",
    "unknown": "Unknown",
    "uncertain": "Uncertain",
    "other": "Other",
}

UNIQUE_SCRIPT_LANG: Dict[str, str] = {
    "Tamil": "ta",
    "Telugu": "te",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Gujarati": "gu",
    "Gurmukhi": "pa",
    "Oriya": "or",
    "Meitei": "mni",
    "Ol_Chiki": "sat",
}

AMBIGUOUS_PAIRS: Set[frozenset] = {
    frozenset(("hi", "ur")),
    frozenset(("hi", "mr")),
    frozenset(("pa", "sd")),
    frozenset(("bn", "as")),
    frozenset(("ta", "ml")),
    frozenset(("hi", "mai")),
    frozenset(("mr", "kok")),
}

_SCRIPT_RANGES: Tuple[Tuple[str, int, int], ...] = (
    ("Devanagari", 0x0900, 0x097F),
    ("Devanagari", 0xA8E0, 0xA8FF),
    ("Bengali", 0x0980, 0x09FF),
    ("Gurmukhi", 0x0A00, 0x0A7F),
    ("Gujarati", 0x0A80, 0x0AFF),
    ("Oriya", 0x0B00, 0x0B7F),
    ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Kannada", 0x0C80, 0x0CFF),
    ("Malayalam", 0x0D00, 0x0D7F),
    ("Arabic", 0x0600, 0x06FF),
    ("Arabic", 0x0750, 0x077F),
    ("Arabic", 0xFB50, 0xFDFF),
    ("Arabic", 0xFE70, 0xFEFF),
    ("Meitei", 0xABC0, 0xABFF),
    ("Meitei", 0xAAE0, 0xAAFF),
    ("Ol_Chiki", 0x1C50, 0x1C7F),
)

# High-frequency English markers (excluding tokens shared with common Indic words like 'me', 'to', 'in', 'is', 'no', 'so', 'he', 'be', 'or', 'do', 'an', 'am', 'ha', 'na', 'ka')
ENGLISH_MARKERS: Set[str] = {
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
    "birthday", "party", "weekend", "work", "time", "week", "month", "year",
}

_WS_RE = re.compile(r"\s+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_WORD_RE = re.compile(r"[a-z]+")


def normalize_input(text: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = _ZERO_WIDTH_RE.sub("", s)
    return _WS_RE.sub(" ", s).strip()


def classify_char_script(ch: str) -> Optional[str]:
    cp = ord(ch)
    if (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
        return "Latin"
    for name, lo, hi in _SCRIPT_RANGES:
        if lo <= cp <= hi:
            return name
    return None


def profile_scripts(text: str) -> dict:
    counts: Dict[str, int] = {}
    total_alpha = 0
    for ch in text:
        sc = classify_char_script(ch)
        if sc is not None:
            counts[sc] = counts.get(sc, 0) + 1
            total_alpha += 1

    if total_alpha == 0:
        return {
            "counts": {},
            "total_alpha": 0,
            "dominant_script": "Unknown",
            "dominant_ratio": 0.0,
            "is_mixed_script": False,
        }

    dom_script, dom_count = max(counts.items(), key=lambda kv: kv[1])
    sorted_vals = sorted(counts.values(), reverse=True)
    is_mixed = len(sorted_vals) > 1 and sorted_vals[1] >= 2 and (sorted_vals[1] / total_alpha) >= 0.10
    return {
        "counts": counts,
        "total_alpha": total_alpha,
        "dominant_script": dom_script,
        "dominant_ratio": dom_count / total_alpha,
        "is_mixed_script": is_mixed,
    }


def detect_lexical_codemix(text: str, predicted_lang: str, is_mixed_script: bool) -> bool:
    if is_mixed_script:
        return True
    if predicted_lang == "en":
        return False
    words = _WORD_RE.findall(text.lower())
    if len(words) < 4:
        return False
    en_hits = sum(1 for w in words if w in ENGLISH_MARKERS)
    return en_hits >= 2 and (en_hits / len(words)) >= 0.25
