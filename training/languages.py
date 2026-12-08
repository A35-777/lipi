"""Canonical language registry and Unicode script profiler for Lipi."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class LanguageInfo:
    code: str               # ISO 639-1 or 639-3 canonical code used by Lipi
    iso3: str               # ISO 639-3 code
    name: str               # English name
    native_name: str        # Endonym
    romanized_name: str     # Common name for romanized form (e.g. Hinglish)
    primary_script: str     # Primary native script family
    bhasha_name: Optional[str]
    indiccorp_file: Optional[str]
    aksharantar_code: Optional[str]
    glotcc_latn: Optional[str]
    indiclid_ftr: Optional[str]
    indiclid_ftn: Tuple[str, ...]
    tier: int               # 1 = primary romanized+native, 2 = extended, 3 = native-primary


LANGUAGES: Tuple[LanguageInfo, ...] = (
    # Tier 1: 11 Major Romanized + Native Indian Languages + English
    LanguageInfo("hi", "hin", "Hindi", "हिन्दी", "Hinglish", "Devanagari", "Hindi", "hi-1.txt", "hin", "hin-Latn", "hin_Latn", ("hin_Deva",), 1),
    LanguageInfo("ta", "tam", "Tamil", "தமிழ்", "Tanglish", "Tamil", "Tamil", "ta.txt", "tam", "tam-Latn", "tam_Latn", ("tam_Tamil",), 1),
    LanguageInfo("bn", "ben", "Bengali", "বাংলা", "Banglish", "Bengali", "Bangla", "bn.txt", "ben", "ben-Latn", "ben_Latn", ("ben_Beng",), 1),
    LanguageInfo("te", "tel", "Telugu", "తెలుగు", "Tenglish", "Telugu", "Telugu", "te.txt", "tel", "tel-Latn", "tel_Latn", ("tel_Telu",), 1),
    LanguageInfo("mr", "mar", "Marathi", "मराठी", "Marathinglish", "Devanagari", "Marathi", "mr.txt", "mar", "mar-Latn", "mar_Latn", ("mar_Deva",), 1),
    LanguageInfo("gu", "guj", "Gujarati", "ગુજરાતી", "Gujlish", "Gujarati", "Gujarati", "gu.txt", "guj", "guj-Latn", "guj_Latn", ("guj_Gujr",), 1),
    LanguageInfo("kn", "kan", "Kannada", "ಕನ್ನಡ", "Kanglish", "Kannada", "Kannada", "kn.txt", "kan", "kan-Latn", "kan_Latn", ("kan_Knda",), 1),
    LanguageInfo("ml", "mal", "Malayalam", "മലയാളം", "Manglish", "Malayalam", "Malayalam", "ml.txt", "mal", "mal-Latn", "mal_Latn", ("mal_Mlym",), 1),
    LanguageInfo("pa", "pan", "Punjabi", "ਪੰਜਾਬੀ", "Punglish", "Gurmukhi", "Punjabi", "pa.txt", "pan", "pan-Latn", "pan_Latn", ("pan_Guru",), 1),
    LanguageInfo("ur", "urd", "Urdu", "اردو", "Roman Urdu", "Arabic", "Urdu", "ur.txt", "urd", "urd-Latn", "urd_Latn", ("urd_Arab",), 1),
    LanguageInfo("sd", "snd", "Sindhi", "سنڌي", "Roman Sindhi", "Arabic", "Sindhi", "sd.txt", "sid", "snd-Latn", "snd_Latn", ("snd_Arab",), 1),
    LanguageInfo("en", "eng", "English", "English", "English", "Latin", None, "en.txt", None, None, "eng_Latn", ("eng_Latn",), 1),

    # Tier 2: Additional Scheduled Indian Languages with Native + Romanized Support
    LanguageInfo("as", "asm", "Assamese", "অসমীয়া", "Roman Assamese", "Bengali", "Assamese", "as.txt", "asm", "asm-Latn", "asm_Latn", ("asm_Beng",), 2),
    LanguageInfo("ne", "nep", "Nepali", "नेपाली", "Roman Nepali", "Devanagari", "Nepali", "ne.txt", "nep", None, "nep_Latn", ("nep_Deva",), 2),
    LanguageInfo("or", "ori", "Odia", "ଓଡ଼ିଆ", "Odia-English", "Oriya", "Oriya", "or.txt", "ori", None, "ori_Latn", ("ori_Orya",), 2),
    LanguageInfo("sa", "san", "Sanskrit", "संस्कृतम्", "Roman Sanskrit", "Devanagari", "Sanskrit", "sa.txt", "san", "san-Latn", "san_Latn", ("san_Deva",), 2),
    LanguageInfo("mai", "mai", "Maithili", "मैथिली", "Roman Maithili", "Devanagari", "Maithili", "mai.txt", "mai", None, "mai_Latn", ("mai_Deva",), 2),
    LanguageInfo("kok", "kok", "Konkani", "कोंकणी", "Roman Konkani", "Devanagari", "Konkani", "gom.txt", "kok", None, "kok_Latn", ("kok_Deva",), 2),
    LanguageInfo("ks", "kas", "Kashmiri", "کٲشُر", "Roman Kashmiri", "Arabic", "Kashmiri", "ks.txt", "kas", None, "kas_Latn", ("kas_Arab", "kas_Deva"), 2),
    LanguageInfo("brx", "brx", "Bodo", "बड़ो", "Roman Bodo", "Devanagari", "Bodo", "bd.txt", "brx", None, "brx_Latn", ("brx_Deva",), 2),
    LanguageInfo("mni", "mni", "Manipuri", "ꯃꯩꯇꯩꯂꯣꯟ", "Roman Manipuri", "Meitei", "Manipuri", "mni.txt", "mni", "mni-Latn", "mni_Latn", ("mni_Meti", "mni_Beng"), 2),

    # Tier 3: Native-Primary Scheduled Indian Languages (limited human romanized eval)
    LanguageInfo("doi", "doi", "Dogri", "डोगरी", "Roman Dogri", "Devanagari", "Dogri", "dg.txt", "doi", None, None, ("doi_Deva",), 3),
    LanguageInfo("sat", "sat", "Santali", "ᱥᱟᱱᱛᱟᱲᱤ", "Roman Santali", "Ol_Chiki", "Santali", "sat.txt", None, "sat-Latn", None, ("sat_Olch",), 3),
)

LANG_BY_CODE: Dict[str, LanguageInfo] = {l.code: l for l in LANGUAGES}
LANG_BY_ISO3: Dict[str, LanguageInfo] = {l.iso3: l for l in LANGUAGES}
LANG_BY_BHASHA: Dict[str, LanguageInfo] = {l.bhasha_name: l for l in LANGUAGES if l.bhasha_name}
ALL_CODES: List[str] = [l.code for l in LANGUAGES]
CORE_ROMANIZED_CODES: List[str] = [l.code for l in LANGUAGES if l.tier == 1]

# Script -> candidate languages (used for two-stage script routing)
SCRIPT_TO_LANGS: Dict[str, List[str]] = {
    "Latin": [l.code for l in LANGUAGES],
    "Devanagari": ["hi", "mr", "ne", "sa", "mai", "kok", "brx", "doi", "ks", "sd"],
    "Bengali": ["bn", "as", "mni"],
    "Arabic": ["ur", "sd", "ks"],
    "Tamil": ["ta"],
    "Telugu": ["te"],
    "Kannada": ["kn"],
    "Malayalam": ["ml"],
    "Gujarati": ["gu"],
    "Gurmukhi": ["pa"],
    "Oriya": ["or"],
    "Meitei": ["mni"],
    "Ol_Chiki": ["sat"],
}

# Unicode codepoint ranges for fast deterministic script detection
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


def classify_char_script(ch: str) -> Optional[str]:
    cp = ord(ch)
    if (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
        return "Latin"
    for name, lo, hi in _SCRIPT_RANGES:
        if lo <= cp <= hi:
            return name
    return None


def analyze_scripts(text: str) -> Dict[str, object]:
    """Return script counts, dominant script, and whether multiple scripts are mixed."""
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
            "has_indic_native": False,
            "has_latin": False,
            "is_mixed_script": False,
        }

    dominant_script, dominant_count = max(counts.items(), key=lambda kv: kv[1])
    dominant_ratio = dominant_count / total_alpha
    indic_scripts = {k: v for k, v in counts.items() if k != "Latin"}
    has_indic_native = sum(indic_scripts.values()) > 0
    has_latin = counts.get("Latin", 0) > 0
    # Mixed script if second script is >= 10% and >= 2 chars
    sorted_counts = sorted(counts.values(), reverse=True)
    is_mixed_script = len(sorted_counts) > 1 and sorted_counts[1] >= 2 and (sorted_counts[1] / total_alpha) >= 0.10

    return {
        "counts": counts,
        "total_alpha": total_alpha,
        "dominant_script": dominant_script,
        "dominant_ratio": dominant_ratio,
        "has_indic_native": has_indic_native,
        "has_latin": has_latin,
        "is_mixed_script": is_mixed_script,
    }


_WS_RE = re.compile(r"\s+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")


def normalize_text(text: str) -> str:
    """Apply Unicode NFC normalization and collapse control/whitespace safely."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _WS_RE.sub(" ", text).strip()
    return text
