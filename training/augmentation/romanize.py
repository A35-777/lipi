"""Lexicon-grounded, linguistically aware Romanization and augmentation engine for Lipi."""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.languages import LANG_BY_CODE, normalize_text

LEXICON_DIR = ROOT / "data" / "lexicons"

_SANSCRIPT_MAP = {
    "hi": sanscript.DEVANAGARI,
    "mr": sanscript.DEVANAGARI,
    "ne": sanscript.DEVANAGARI,
    "sa": sanscript.DEVANAGARI,
    "mai": sanscript.DEVANAGARI,
    "kok": sanscript.DEVANAGARI,
    "brx": sanscript.DEVANAGARI,
    "doi": sanscript.DEVANAGARI,
    "bn": sanscript.BENGALI,
    "as": sanscript.BENGALI,
    "gu": sanscript.GUJARATI,
    "pa": sanscript.GURMUKHI,
    "or": sanscript.ORIYA,
    "ta": sanscript.TAMIL,
    "te": sanscript.TELUGU,
    "kn": sanscript.KANNADA,
    "ml": sanscript.MALAYALAM,
}

# Schwa-deleting Indo-Aryan languages (in casual romanization, trailing 'a' after consonant is usually dropped)
_SCHWA_DROP_LANGS = {"hi", "mr", "gu", "pa", "bn", "as", "ne", "mai", "kok", "doi", "brx"}

# Simple Perso-Arabic -> Latin table for Urdu / Sindhi / Kashmiri OOV words
_ARABIC_MAP = {
    "ا": "a", "آ": "aa", "أ": "a", "إ": "i", "ب": "b", "پ": "p", "ت": "t",
    "ٹ": "t", "ث": "s", "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d",
    "ڈ": "d", "ذ": "z", "ر": "r", "ڑ": "r", "ز": "z", "ژ": "zh", "س": "s",
    "ش": "sh", "ص": "s", "ض": "z", "ط": "t", "ظ": "z", "ع": "a", "غ": "gh",
    "ف": "f", "ق": "q", "ک": "k", "ك": "k", "گ": "g", "ل": "l", "م": "m",
    "ن": "n", "ں": "n", "و": "o", "ہ": "h", "ھ": "h", "ۃ": "t", "ء": "",
    "ی": "i", "ي": "i", "ے": "e", "ئ": "i", "ؤ": "o",
    # Sindhi extras
    "ٻ": "b", "ڀ": "bh", "ٺ": "th", "ٽ": "t", "ٿ": "th", "ڄ": "j", "ڃ": "ny",
    "ڇ": "chh", "ڊ": "d", "ڌ": "dh", "ڏ": "d", "ڍ": "dh", "ڙ": "r", "ڦ": "ph",
    "ڪ": "k", "ڳ": "g", "ڱ": "ng", "ڻ": "n", "۽": "ain", "۾": "mein",
    # Kashmiri extras
    "ۆ": "o", "ۄ": "o", "ؠ": "y", "ێ": "e", "ژ": "ts",
    # Diacritics / vowels
    "َ": "a", "ِ": "i", "ُ": "u", "ً": "an", "ٍ": "in", "ٌ": "un", "ْ": "", "ّ": "",
}

_COMMON_EN_MIX = [
    "school", "office", "college", "meeting", "phone", "call", "message",
    "video", "movie", "time", "today", "tomorrow", "morning", "project",
    "problem", "internet", "online", "app", "status", "friend", "bro",
    "sir", "boss", "train", "bus", "ticket", "photo", "game", "exam",
]

# High-frequency function word overrides where mined transliterations can be noisy
_LEXICON_OVERRIDES: Dict[str, Dict[str, List[str]]] = {
    "hi": {
        "में": ["mein", "me"],
        "मैं": ["main", "mein"],
        "है": ["hai"],
        "हैं": ["hain"],
        "और": ["aur"],
        "नहीं": ["nahi", "nahin"],
        "बहुत": ["bahut"],
        "कल": ["kal"],
        "क्या": ["kya"],
        "को": ["ko"],
        "के": ["ke"],
        "की": ["ki"],
        "का": ["ka"],
        "से": ["se"],
        "पर": ["par"],
        "भी": ["bhi"],
        "था": ["tha"],
        "थी": ["thi"],
        "थे": ["the"],
        "एक": ["ek"],
        "यह": ["ye", "yeh"],
        "वह": ["wo", "woh"],
        "हो": ["ho"],
        "तो": ["to", "toh"],
        "ने": ["ne"],
        "कर": ["kar"],
        "रहा": ["raha"],
        "रही": ["rahi"],
        "रहे": ["rahe"],
        "तुम": ["tum"],
        "हम": ["hum"],
        "आप": ["aap"],
        "आया": ["aaya"],
        "मज़ा": ["maza"],
        "मजा": ["maza"],
    },
    "ur": {
        "کو": ["ko"],
        "کے": ["ke", "kay"],
        "کی": ["ki"],
        "کا": ["ka"],
        "میں": ["mein", "main"],
        "ہے": ["hai"],
        "ہیں": ["hain"],
        "اور": ["aur"],
        "نہیں": ["nahi", "nahin"],
        "کیا": ["kya"],
        "بہت": ["bohat", "bahut"],
        "سے": ["se"],
        "پر": ["par"],
        "بھی": ["bhi"],
        "تھا": ["tha"],
        "تھی": ["thi"],
        "تھے": ["the"],
        "ایک": ["ek"],
        "یہ": ["ye", "yeh"],
        "وہ": ["wo", "woh"],
        "ہو": ["ho"],
        "تو": ["to", "toh"],
        "اس": ["is", "us"],
        "نے": ["ne"],
        "کر": ["kar"],
        "رہا": ["raha"],
        "رہی": ["rahi"],
        "رہے": ["rahe"],
        "جا": ["ja"],
        "آ": ["aa"],
        "تم": ["tum"],
        "ہم": ["hum"],
        "آپ": ["aap"],
    },
    "mai": {
        "अछि": ["achhi", "achchi", "chhi"],
        "छी": ["chhi", "chi"],
        "छै": ["chhai", "che"],
        "छैक": ["chhaik", "chek"],
        "रहल": ["rahal"],
        "अहाँ": ["ahan", "ahaan"],
        "अहाँक": ["ahank", "ahaank"],
        "हम": ["ham"],
        "हमर": ["hamar"],
        "सभ": ["sabh", "sab"],
        "सब": ["sab"],
        "एहि": ["ehi"],
        "कएल": ["kail", "kael"],
        "भेल": ["bhel"],
        "गेल": ["gel"],
        "मे": ["me", "mein"],
        "सँ": ["sa", "san"],
        "केँ": ["ke", "ken"],
        "आ": ["aa", "a"],
    },
    "kok": {
        "हांव": ["hanv", "hav", "hanve"],
        "म्हजे": ["mhoje", "mhaje"],
        "म्हजो": ["mhojo", "mhajo"],
        "म्हजी": ["mhoji", "mhaji"],
        "आसा": ["asa", "aasa"],
        "आसात": ["asat", "aasat"],
        "आनी": ["ani", "aani"],
        "ना": ["na", "naa"],
        "जालो": ["zalo", "jalo"],
        "जाली": ["zali", "jali"],
        "जालें": ["zalem", "jale"],
        "करता": ["korta", "karta"],
        "करतात": ["kortat", "kartat"],
        "म्हूण": ["mhunn", "mhanun", "mhun"],
        "ताका": ["taka"],
        "तांचें": ["tanchem", "tanche"],
        "खातीर": ["khatir"],
        "पूण": ["punn", "pun"],
        "चड": ["chodd", "chad"],
        "बरें": ["borem", "bore"],
        "बरो": ["boro"],
        "आमचो": ["amcho"],
        "तुमचो": ["tumcho"],
    },
    "mr": {
        "आहे": ["ahe", "aahe"],
        "आहेत": ["ahet", "aahet"],
        "नाही": ["nahi", "naahi"],
        "म्हणून": ["mhanun"],
        "माझे": ["majhe", "maje"],
        "माझा": ["majha", "maja"],
        "तुम्ही": ["tumhi"],
        "आम्ही": ["amhi", "aamhi"],
        "झाले": ["jhale", "zale"],
        "केले": ["kele"],
        "आणि": ["ani", "aani"],
        "वर": ["var"],
        "मध्ये": ["madhe", "madhye"],
    },
}

_WORD_PUNCT_RE = re.compile(r"^([^\w\u0900-\u0DFF\u0600-\u06FF\u1C50-\u1C7F\uABC0-\uABFF]*)(.*?)([^\w\u0900-\u0DFF\u0600-\u06FF\u1C50-\u1C7F\uABC0-\uABFF]*)$")


def _itrans_to_casual(it: str, lang_code: str, rng: random.Random) -> str:
    """Convert scholarly ITRANS string to realistic casual Indian romanization."""
    s = it
    s = s.replace(".n", "n").replace(".m", "m").replace("M", "n")
    s = s.replace("N^", "n").replace("~n", "n").replace("JN", "gy" if lang_code == "hi" else "dn")
    s = s.replace("chh", "chh").replace("Ch", "chh")
    s = s.replace("shh", "sh").replace("Sh", "sh")
    s = s.replace("R^i", "ri").replace("R^I", "ri").replace("L^i", "li")
    s = s.replace("GY", "gy")
    s = s.replace("H", "h")
    s = s.replace("^", "").replace("~", "").replace(".", "")
    # Lowercase and normalize doubled vowels randomly
    s = s.lower()
    if rng.random() < 0.70:
        s = s.replace("aa", "a")
    if rng.random() < 0.50:
        s = s.replace("ii", "i").replace("uu", "u")
    if rng.random() < 0.35:
        s = s.replace("ee", "i")
    if rng.random() < 0.35:
        s = s.replace("oo", "u")

    # Schwa deletion for Indo-Aryan words longer than 3 chars ending in consonant+'a'
    if lang_code in _SCHWA_DROP_LANGS and len(s) >= 4 and s.endswith("a") and s[-2] not in "aeiou":
        if rng.random() < 0.88:
            s = s[:-1]

    # Bengali 'a' rounding -> 'o' tendency, 'v'->'bh'/'b'
    if lang_code in ("bn", "as") and rng.random() < 0.55:
        s = s.replace("v", "bh")
        s = re.sub(r"([bcdfghjklmnpqrstvwxyz])a([bcdfghjklmnpqrstvwxyz])", r"\1o\2", s, count=1)

    # Assamese 'sh'/'s' -> 'x' / 's'
    if lang_code == "as" and rng.random() < 0.45:
        s = s.replace("sh", "x")

    # Tamil specific colloquial spellings
    if lang_code == "ta":
        if rng.random() < 0.5:
            s = s.replace("zh", "l")
        if rng.random() < 0.4:
            s = s.replace("th", "d")

    # Punjabi/Hindi v<->w, ph<->f
    if lang_code in ("hi", "pa", "ur", "mr") and rng.random() < 0.3:
        s = s.replace("v", "w").replace("ph", "f")

    return s


def _romanize_arabic_word(word: str, rng: random.Random) -> str:
    out = []
    for ch in word:
        if ch in _ARABIC_MAP:
            out.append(_ARABIC_MAP[ch])
        elif ch.isascii():
            out.append(ch)
    res = "".join(out)
    if len(res) > 2 and rng.random() < 0.5:
        res = res.replace("aa", "a")
    return res


class Romanizer:
    """Fast lexicon + phonetic rule romanizer supporting all Lipi Indic languages."""

    def __init__(self, load_lexicons: bool = True) -> None:
        self.lexicons: Dict[str, Dict[str, List[str]]] = {}
        if load_lexicons:
            self._load_all_lexicons()

    def _load_all_lexicons(self) -> None:
        for path in LEXICON_DIR.glob("*.json"):
            code = path.stem
            try:
                with open(path, encoding="utf-8") as f:
                    self.lexicons[code] = json.load(f)
            except Exception:
                continue

    def romanize_word(self, word: str, lang_code: str, rng: random.Random) -> str:
        m = _WORD_PUNCT_RE.match(word)
        if not m:
            return word
        pre, core, post = m.groups()
        if not core or core.isascii():
            return word

        overrides = _LEXICON_OVERRIDES.get(lang_code)
        if overrides and core in overrides:
            return f"{pre}{rng.choice(overrides[core])}{post}"

        lex = self.lexicons.get(lang_code)
        if lex and core in lex:
            # Prefer index 0 (human-validated valid/test) 75% of the time
            opts = lex[core]
            rom = opts[0] if (len(opts) == 1 or rng.random() < 0.75) else rng.choice(opts)
            return f"{pre}{rom}{post}"

        script = _SANSCRIPT_MAP.get(lang_code)
        if script is not None:
            try:
                it = transliterate(core, script, sanscript.ITRANS)
                rom = _itrans_to_casual(it, lang_code, rng)
                if rom:
                    return f"{pre}{rom}{post}"
            except Exception:
                pass

        if lang_code in ("ur", "sd", "ks"):
            rom = _romanize_arabic_word(core, rng)
            if rom:
                return f"{pre}{rom}{post}"

        # Fallback: try Devanagari/Bengali general transliteration if mixed
        return word

    def romanize_sentence(
        self,
        text: str,
        lang_code: str,
        rng: random.Random,
        informal_prob: float = 0.35,
        codemix_prob: float = 0.15,
    ) -> Tuple[str, bool]:
        """Romanize a native-script sentence with realistic spelling & optional code-mixing."""
        words = text.split()
        out_words: List[str] = []
        for w in words:
            rw = self.romanize_word(w, lang_code, rng)
            if rw:
                out_words.append(rw)

        rom = " ".join(out_words)
        # Filter out if substantial non-ASCII remains (failed transliteration)
        ascii_chars = sum(1 for c in rom if c.isascii() and c.isalpha())
        non_ascii_alpha = sum(1 for c in rom if not c.isascii() and c.isalpha())
        if ascii_chars < 3 or non_ascii_alpha > max(2, int(0.15 * max(1, ascii_chars))):
            return "", False

        # Informal chat variations
        if rng.random() < informal_prob:
            rom = self._apply_informal_noise(rom, rng)

        is_codemix = False
        if rng.random() < codemix_prob:
            parts = rom.split()
            if len(parts) >= 4:
                pos = rng.randint(1, len(parts) - 2)
                en_word = rng.choice(_COMMON_EN_MIX)
                if rng.random() < 0.5:
                    parts[pos] = en_word
                else:
                    parts.insert(pos, en_word)
                rom = " ".join(parts)
                is_codemix = True

        return normalize_text(rom), is_codemix

    @staticmethod
    def _apply_informal_noise(text: str, rng: random.Random) -> str:
        s = text.lower()
        # Occasional texting abbreviations / vowel variations
        swaps = [
            (r"\bnahi\b", "nhi"),
            (r"\bbahut\b", "bht"),
            (r"\bmein\b", "me"),
            (r"\bkya\b", "kyaa"),
            (r"\bhai\b", "h"),
            (r"\bmujhe\b", "mjhe"),
            (r"\btum\b", "tm"),
            (r"\bachha\b", "acha"),
            (r"\bnalla\b", "nala"),
            (r"\bromba\b", "rmba"),
        ]
        for pat, rep in swaps:
            if rng.random() < 0.25:
                s = re.sub(pat, rep, s)
        # Drop trailing period casually
        if s.endswith(".") and rng.random() < 0.7:
            s = s[:-1]
        # Occasional repeated final vowel for emphasis
        if rng.random() < 0.15:
            words = s.split()
            if words:
                idx = rng.randrange(len(words))
                w = words[idx]
                if len(w) >= 3 and w[-1] in "aeiou":
                    words[idx] = w + w[-1] * rng.randint(1, 2)
                s = " ".join(words)
        return s
