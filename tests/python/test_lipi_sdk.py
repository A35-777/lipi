"""Comprehensive unit & integration tests for the Lipi Next (v2.0.0) Python SDK."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PKG_SRC = Path(__file__).resolve().parents[2] / "packages" / "python" / "src"
sys.path.insert(0, str(PKG_SRC))

from lipi import LANGUAGE_NAMES, DetailedDetectionResult, DetectionResult, LanguageSegment, Lipi


@pytest.fixture(scope="module")
def detector() -> Lipi:
    weights = Path(__file__).resolve().parents[2] / "model" / "next" / "weights" / "lipi-next-v2.bin.gz"
    return Lipi.load(weights)


@pytest.fixture(scope="module")
def detector_v1() -> Lipi:
    weights = Path(__file__).resolve().parents[2] / "model" / "v1.0.0" / "weights" / "lipi-v1.bin.gz"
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
        ("me aaj gharun kaam karnar aahe", "hi", "romanized") if False else ("mi udya gharun kaam karnar aahe", "mr", "romanized"),
        ("Hanv dispott’to batmi-potr vachunk khub passand kortam", "kok", "romanized"),
        ("ham ja rahal chhi aa ahan katay chhi", "mai", "romanized"),
        ("Please send the quarterly report before 5 PM.", "en", "english"),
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
        ("हम जा रहल छी आ अहाँ कतय छी", "mai", "native"),
        ("हांव सकाळीं वेळार उठून आमी देवाक अर्गां दितांव", "kok", "native"),
    ],
)
def test_supported_languages(detector: Lipi, text: str, expected_lang: str, expected_style: str) -> None:
    res = detector.detect(text)
    assert isinstance(res, DetectionResult)
    assert res.language == expected_lang, f"Failed on {text!r}: got {res}"
    assert res.writing_style == expected_style
    assert 0.0 <= res.confidence <= 1.0
    assert len(res.alternatives) >= 1


def test_detailed_codemix_and_spans(detector: Lipi) -> None:
    # Word-level Hindi + English spans
    d1 = detector.detect_detailed("yaar that meeting was so boring")
    assert isinstance(d1, DetailedDetectionResult)
    assert d1.is_code_mixed is True
    assert "en" in d1.languages_detected
    assert "hi" in d1.languages_detected
    assert len(d1.segments) >= 2
    assert any(isinstance(s, LanguageSegment) and s.language == "hi" for s in d1.segments)
    assert any(isinstance(s, LanguageSegment) and s.language == "en" for s in d1.segments)
    d1_dict = d1.to_dict()
    assert d1_dict["primary_language"] == d1.primary_language
    assert isinstance(d1_dict["segments"], list)

    # Dakshina Bengali + English matrix sentence
    d2 = detector.detect_detailed("Engine-ta 2 parts-e divided, depending on kothay combustion hoy.")
    assert d2.primary_language == "bn"
    assert d2.is_code_mixed is True
    assert set(["bn", "en"]).issubset(set(d2.languages_detected))

    # Mixed native Devanagari + English script
    d3 = detector.detect_detailed("आज का meeting बहुत important है")
    assert d3.primary_language == "hi"
    assert d3.is_code_mixed is True
    assert d3.writing_style == "mixed"
    assert set(["hi", "en"]).issubset(set(d3.languages_detected))
    assert any(s.language == "hi" and s.writing_style == "native" and "आज" in s.text for s in d3.segments)
    assert any(s.language == "en" and s.text == "meeting" for s in d3.segments)
    assert not any(s.language == "other" and "आज" in s.text for s in d3.segments)


def test_short_inputs_and_uncertainty(detector: Lipi) -> None:
    assert detector.detect("kya?").language == "hi"
    short_single = detector.detect("hi")
    assert short_single.is_uncertain is True

    empty = detector.detect("")
    assert empty.language == "unknown"
    assert empty.is_uncertain is True
    assert empty.confidence == 0.0
    assert detector.detect_detailed("").segments == []

    nums = detector.detect("123456 !!! ??? 😀")
    assert nums.language == "unknown"
    assert nums.is_uncertain is True

    mr_short = detector.detect("मी आज शाळेत गेलो होतो")
    assert "mr" in {a.language for a in mr_short.alternatives}

    hi_mr_overlap = detector.detect("me aaj gharun kaam karnar aahe")
    assert hi_mr_overlap.is_ambiguous is True
    assert {"hi", "mr"}.issubset({a.language for a in hi_mr_overlap.alternatives})


def test_batch_and_v1_backward_compat(detector: Lipi, detector_v1: Lipi) -> None:
    batch = detector.detect_batch(["naan school ku poren", "hello how are you doing today"])
    assert len(batch) == 2
    assert batch[0].language == "ta"
    assert batch[1].language == "en"

    det_batch = detector.detect_detailed_batch(["kal tum kya kar rahe ho?", "yaar that meeting was so boring"])
    assert len(det_batch) == 2
    assert det_batch[1].is_code_mixed is True

    # Verify v2 SDK can still load legacy lipi-v1.bin.gz cleanly
    legacy_res = detector_v1.detect("naan school ku poren")
    assert legacy_res.language == "ta"
    assert detector_v1.bundle_format == "lipi-v1"


def test_default_load_error_handling_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from lipi.cli import main as cli_main

    default_det = Lipi.load()
    assert default_det.bundle_format == "lipi-next-v2"
    assert default_det.detect("naan school ku poren").language == "ta"

    with pytest.raises(FileNotFoundError):
        Lipi.load(tmp_path / "missing.bin.gz")

    with pytest.raises(ValueError):
        Lipi.load(tmp_path)

    bad_bundle = tmp_path / "bad.bin.gz"
    bad_bundle.write_bytes(b"NOT_LIPI")
    with pytest.raises(ValueError):
        Lipi.load(bad_bundle)

    with pytest.raises(ValueError):
        Lipi(b"LIPI\x05\x00\x00\x00{bad}")

    with pytest.raises(TypeError):
        default_det.detect(123)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        default_det.detect_batch("not a list")  # type: ignore[arg-type]

    assert cli_main(["--detailed", "--json", "yaar that meeting was so boring"]) == 0
    out = capsys.readouterr().out.strip()
    assert '"primary_language": "hi"' in out
    assert cli_main(["--weights", str(tmp_path / "missing.bin.gz"), "hello"]) == 2


def test_detailed_batch_json_and_ai_docs_parity(detector: Lipi) -> None:
    root = Path(__file__).resolve().parents[2]
    assert (root / "llms.txt").read_bytes() == (root / "website" / "llms.txt").read_bytes()
    assert (root / "llms-full.txt").read_bytes() == (root / "website" / "llms-full.txt").read_bytes()
    for doc_name in [
        "docs/api_reference.md",
        "docs/ai_integration.md",
        "docs/ai_integration_guide.md",
        "docs/python_integration.md",
        "docs/javascript_integration.md",
        "docs/use_cases.md",
        "docs/using_lipi_with_ai_coding_assistants.md",
    ]:
        assert (root / doc_name).exists(), f"Missing doc: {doc_name}"

    with pytest.raises(TypeError):
        detector.detect_detailed_batch("not a list")  # type: ignore[arg-type]

    batch = detector.detect_detailed_batch(
        ["आज का meeting बहुत important है", "Please send the quarterly report before 5 PM."]
    )
    assert len(batch) == 2
    payload = batch[0].to_dict()
    assert payload["primary_language"] == "hi"
    assert payload["writing_style"] == "mixed"
    assert any(s["language"] == "hi" and s["writing_style"] == "native" for s in payload["segments"])
    assert batch[1].language == "en"


def test_unicode_danda_numerals_fullwidth_and_invisible(detector: Lipi) -> None:
    for txt, exp_lang, exp_script in [
        ("আমি বাংলায় কথা বলি। তুমি কেমন আছো।", "bn", "Bengali"),
        ("ਪੰਜਾਬੀ ਮੇਰੀ ਮਾਂ ਬੋਲੀ ਹੈ। ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ।", "pa", "Gurmukhi"),
        ("தமிழ் ஒரு செம்மொழி ஆகும்। வணக்கம்।", "ta", "Tamil"),
        ("ଓଡ଼ିଆ ଏକ ଶାସ୍ତ୍ରୀୟ ଭାଷା। ନମସ୍କାର।", "or", "Oriya"),
        ("मैं आज घर जा रहा हूँ॥", "hi", "Devanagari"),
    ]:
        res = detector.detect(txt)
        assert res.language == exp_lang
        assert res.script == exp_script
        assert res.writing_style == "native"
        assert res.code_mixed is False

    indic_digits = detector.detect("१२३४५ ६७८९०")
    assert indic_digits.language == "unknown"
    assert indic_digits.is_uncertain is True

    fullwidth_en = detector.detect("ｐｌｅａｓｅ　ｓｅｎｄ　ｔｈｅ　ｒｅｐｏｒｔ")
    assert fullwidth_en.language == "en"
    assert fullwidth_en.writing_style == "english"

    invisible_hi = detector.detect("kal\u200e\u200ftum\u2060 kya\ufeff kar\u00ad rahe ho?")
    assert invisible_hi.language == "hi"
    assert invisible_hi.writing_style == "romanized"

    nfc = detector.detect("na\u00efve cafe yaar kal chalte hain")
    nfd = detector.detect("nai\u0308ve cafe yaar kal chalte hain")
    assert nfc.language == nfd.language == "hi"


def test_non_linguistic_urls_mentions_and_emails(detector: Lipi) -> None:
    for pure_other in [
        "https://lipi-7h0.pages.dev/",
        "@arjun_99",
        "dev@example.org",
    ]:
        res = detector.detect_detailed(pure_other)
        assert res.language == "unknown"
        assert res.is_uncertain is True
        assert res.segments and all(s.language == "other" for s in res.segments)

    with_url_hi = detector.detect_detailed(
        "@rohan_99 https://docs.example.org/v2/install?token=abc123def456 kal tum kya kar rahe ho?"
    )
    assert with_url_hi.language == "hi"
    assert with_url_hi.code_mixed is False
    assert any(s.language == "other" and "@rohan_99" in s.text for s in with_url_hi.segments)
    assert any(s.language == "hi" and "kal tum kya" in s.text for s in with_url_hi.segments)


def test_mixed_script_edge_cases_and_api_polish(detector: Lipi) -> None:
    d_hi_short = detector.detect_detailed("meeting है")
    assert d_hi_short.writing_style == "mixed"
    assert d_hi_short.is_code_mixed is True
    assert d_hi_short.is_uncertain is True
    assert any(s.language == "en" and s.text == "meeting" for s in d_hi_short.segments)

    d_ta_short = detector.detect_detailed("hi தமிழ்")
    assert d_ta_short.language == "ta"
    assert d_ta_short.writing_style == "mixed"
    assert d_ta_short.is_code_mixed is True
    assert not any(s.language == "ta" and "hi" in s.text for s in d_ta_short.segments)

    supported = Lipi.supported_languages()
    assert len(supported) == 23
    assert "hi" in supported and "ta" in supported and "en" in supported
    assert "unknown" not in supported and "uncertain" not in supported and "other" not in supported
    assert LANGUAGE_NAMES["hi"] == "Hindi"

    with pytest.raises(TypeError):
        detector.detect("hello", top_k=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        detector.detect("hello", top_k="3")  # type: ignore[arg-type]

    clamped = detector.detect("please send the report", top_k=0)
    assert len(clamped.alternatives) == 1

    # Hardening: truncated tensor bounds, invalid batch element, and long input
    import json, struct

    bad_hdr = json.dumps({
        "format": "lipi-next-v2",
        "latin": {"labels": ["hi", "en"]},
        "native": {},
        "tensors": {"latn.mlp.w_emb_q": {"dtype": "int8", "shape": [2, 2], "offset": 0, "length": 999}},
    }).encode("utf-8")
    with pytest.raises(ValueError, match="truncated tensor payload"):
        Lipi(b"LIPI" + struct.pack("<I", len(bad_hdr)) + bad_hdr + b"\x00")

    with pytest.raises(TypeError):
        detector.detect_batch(["kal tum kya kar rahe ho?", 42])  # type: ignore[list-item]

    long_res = detector.detect(("kal tum kya kar rahe ho? " * 250).strip())
    assert long_res.language == "hi"
    assert long_res.writing_style == "romanized"
