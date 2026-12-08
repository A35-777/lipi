"""Comprehensive unit & integration tests for the Lipi Python SDK."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PKG_SRC = Path(__file__).resolve().parents[2] / "packages" / "python" / "src"
sys.path.insert(0, str(PKG_SRC))

from lipi import Lipi


@pytest.fixture(scope="module")
def detector() -> Lipi:
    weights = Path(__file__).resolve().parents[2] / "model" / "weights" / "lipi-v1.bin.gz"
    return Lipi.load(weights)


@pytest.mark.parametrize(
    "text,expected_lang,expected_style",
    [
        ("kal tum kya kar rahe ho?", "hi", "romanized"),
        ("bhai aaj office nahi jaunga", "hi", "romanized"),
        ("naan school ku poren", "ta", "romanized"),
        ("ami aaj college jabo na", "bn", "romanized"),
        ("nenu repu office ki veltunnanu", "te", "romanized"),
        ("nanu namma oorige hoguttiddene", "kn", "romanized"),
        ("njan innu office-il ninnu late aayi", "ml", "romanized"),
        ("me aaj gharun kaam karnar aahe", "mr", "romanized"),
        ("hello how are you doing today", "en", "english"),
        ("मैं आज स्कूल जा रहा हूँ", "hi", "native"),
        ("தமிழ் ஒரு செம்மொழி ஆகும்", "ta", "native"),
        ("আমি বাংলায় কথা বলি", "bn", "native"),
        ("తెలుగు భాష చాలా మధురమైనది", "te", "native"),
        ("महाराष्ट्रातील सांस्कृतिक परंपरा समृद्ध आहेत.", "mr", "native"),
        ("ગુજરાતી ભાષા ખૂબ જ સુંદર છે", "gu", "native"),
        ("ಕನ್ನಡ ನನ್ನ ಮಾತೃಭಾಷೆ", "kn", "native"),
        ("മലയാളം എന്റെ മാതൃഭാഷയാണ്", "ml", "native"),
        ("ਪੰਜਾਬੀ ਮੇਰੀ ਮਾਂ ਬੋਲੀ ਹੈ", "pa", "native"),
        ("یہ کتاب بہت اچھی ہے", "ur", "native"),
        ("سنڌي هڪ قديم ٻولي آهي", "sd", "native"),
        ("ଓଡ଼ିଆ ଏକ ଶାସ୍ତ୍ରୀୟ ଭାଷା", "or", "native"),
    ],
)
def test_supported_languages(detector: Lipi, text: str, expected_lang: str, expected_style: str) -> None:
    res = detector.detect(text)
    assert res.language == expected_lang, f"Failed on {text!r}: got {res}"
    assert res.writing_style == expected_style
    assert 0.0 <= res.confidence <= 1.0
    assert len(res.alternatives) >= 1


def test_hindustani_and_close_pairs(detector: Lipi) -> None:
    hindustani = detector.detect("kal school mein bahut maza aaya")
    assert hindustani.language in ("hi", "ur")
    assert hindustani.writing_style == "romanized"
    assert hindustani.code_mixed is False

    mr_short = detector.detect("मी आज शाळेत गेलो होतो")
    alt_langs = {a.language for a in mr_short.alternatives}
    assert "mr" in alt_langs
    assert mr_short.is_ambiguous is True


def test_edge_cases(detector: Lipi) -> None:
    empty = detector.detect("")
    assert empty.language == "unknown"
    assert empty.is_uncertain is True
    assert empty.confidence == 0.0

    nums = detector.detect("123456 !!! ??? 😀")
    assert nums.language == "unknown"
    assert nums.is_uncertain is True

    short = detector.detect("hi")
    assert short.is_uncertain is True

    long_txt = ("kal tum kya kar rahe ho? " * 30).strip()
    long_res = detector.detect(long_txt)
    assert long_res.language == "hi"
    assert long_res.latency_ms >= 0.0


def test_codemix_and_mixed_script(detector: Lipi) -> None:
    mixed_script = detector.detect("आज का meeting बहुत important है")
    assert mixed_script.language == "hi"
    assert mixed_script.code_mixed is True
    assert mixed_script.writing_style == "mixed"

    cm_roman = detector.detect("kal morning meeting cancel ho gaya because of internet problem")
    assert cm_roman.code_mixed is True

    # Single naturalized loanword should not force code_mixed=True
    clean_hinglish = detector.detect("kal school mein bahut maza aaya")
    assert clean_hinglish.code_mixed is False


def test_batch_and_normalization(detector: Lipi) -> None:
    # Zero-width characters and extra spaces
    res = detector.detect("  kal\u200b   tum   kya   kar   rahe   ho?  ")
    assert res.language == "hi"

    batch = detector.detect_batch(["naan school ku poren", "hello world today"])
    assert len(batch) == 2
    assert batch[0].language == "ta"
    assert batch[1].language == "en"
