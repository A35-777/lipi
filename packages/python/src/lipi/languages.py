"""Language metadata, Unicode script profiling, and lexical code-mixing signals for Lipi."""

from __future__ import annotations

from functools import lru_cache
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
    ("Devanagari", 0x1CD0, 0x1CFF),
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
    ("Arabic", 0x08A0, 0x08FF),
    ("Arabic", 0xFB50, 0xFDFF),
    ("Arabic", 0xFE70, 0xFEFF),
    ("Meitei", 0xABC0, 0xABFF),
    ("Meitei", 0xAAE0, 0xAAFF),
    ("Ol_Chiki", 0x1C50, 0x1C7F),
)

# Digits, punctuation, and symbols embedded inside Indic/Arabic Unicode blocks
# that are shared across scripts (e.g. U+0964 Danda) or non-alphabetic numerals.
_NON_ALPHA_SCRIPT_RANGES: Tuple[Tuple[int, int], ...] = (
    (0x060C, 0x060C),  # Arabic comma
    (0x061B, 0x061B),  # Arabic semicolon
    (0x061F, 0x061F),  # Arabic question mark
    (0x0660, 0x066D),  # Arabic-Indic digits & punctuation
    (0x06D4, 0x06D4),  # Arabic full stop
    (0x06F0, 0x06F9),  # Extended Arabic-Indic digits
    (0x0964, 0x0970),  # Danda, Double Danda, Devanagari digits 0-9, abbreviation sign
    (0x09E6, 0x09F1),  # Bengali digits 0-9 (09F2+ symbols below)
    (0x09F2, 0x09FA),  # Bengali currency/misc symbols
    (0x0A66, 0x0A6F),  # Gurmukhi digits
    (0x0AE6, 0x0AEF),  # Gujarati digits
    (0x0AF1, 0x0AF1),  # Gujarati Rupee sign
    (0x0B66, 0x0B70),  # Oriya digits & Isshar
    (0x0BE6, 0x0BFA),  # Tamil digits & symbols
    (0x0C66, 0x0C6F),  # Telugu digits
    (0x0C78, 0x0C7F),  # Telugu fractions
    (0x0CE6, 0x0CEF),  # Kannada digits
    (0x0D66, 0x0D79),  # Malayalam digits & date/fraction symbols
    (0xABEB, 0xABEB),  # Meitei Cheikhei punctuation
    (0xABF0, 0xABF9),  # Meitei digits
    (0x1C50, 0x1C59),  # Ol Chiki digits
    (0x1C7E, 0x1C7F),  # Ol Chiki punctuation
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
_INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad]")
_FULLWIDTH_ASCII_RE = re.compile(r"[\uff01-\uff5e]")
_WORD_RE = re.compile(r"[a-z]+")
_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")

_ASCII_SCRIPT: Tuple[Optional[str], ...] = tuple(
    "Latin" if ((65 <= i <= 90) or (97 <= i <= 122)) else None for i in range(128)
)


def _fold_fullwidth_ascii(m: re.Match) -> str:
    return chr(ord(m.group(0)) - 0xFEE0)


def normalize_input(text: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    if "\uff01" <= max(s) <= "\uffef":
        s = _FULLWIDTH_ASCII_RE.sub(_fold_fullwidth_ascii, s)
    s = _INVISIBLE_RE.sub("", s)
    return _WS_RE.sub(" ", s).strip()


def is_non_linguistic_token(tok: str) -> bool:
    """Return True for URLs, @mentions, bare emails, or empty strings."""
    t = tok.strip()
    if not t:
        return True
    low = t.lower()
    if t.startswith("@") or low.startswith(("http://", "https://", "www.")):
        return True
    if "@" in t and _EMAIL_RE.match(t):
        return True
    return False


@lru_cache(maxsize=4096)
def _classify_non_ascii_cp(cp: int) -> Optional[str]:
    if (0x00C0 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
        return "Latin"
    for lo, hi in _NON_ALPHA_SCRIPT_RANGES:
        if lo <= cp <= hi:
            return None
    for name, lo, hi in _SCRIPT_RANGES:
        if lo <= cp <= hi:
            return name
    return None


def classify_char_script(ch: str) -> Optional[str]:
    cp = ord(ch)
    if cp < 128:
        return _ASCII_SCRIPT[cp]
    return _classify_non_ascii_cp(cp)


def count_script_alpha(text: str) -> int:
    total = 0
    ascii_tbl = _ASCII_SCRIPT
    non_ascii = _classify_non_ascii_cp
    for ch in text:
        cp = ord(ch)
        if cp < 128:
            if ascii_tbl[cp] is not None:
                total += 1
        elif non_ascii(cp) is not None:
            total += 1
    return total


def profile_scripts(text: str) -> dict:
    counts: Dict[str, int] = {}
    total_alpha = 0
    ascii_tbl = _ASCII_SCRIPT
    non_ascii = _classify_non_ascii_cp
    for ch in text:
        cp = ord(ch)
        sc = ascii_tbl[cp] if cp < 128 else non_ascii(cp)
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

    dom_script = "Unknown"
    dom_count = 0
    for k, v in counts.items():
        if v > dom_count:
            dom_count = v
            dom_script = k
    if len(counts) > 1:
        sorted_vals = sorted(counts.values(), reverse=True)
        is_mixed = sorted_vals[1] >= 2 and (sorted_vals[1] / total_alpha) >= 0.10
    else:
        is_mixed = False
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
