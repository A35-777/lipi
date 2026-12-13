"""Multilingual content & support-ticket routing example for Lipi (`lipi-lid`).

Useful when dispatching incoming Indian-language messages to the right LLM prompt,
TTS voice, translation engine, or human support queue with abstention guards.

Installation:
    pip install lipi-lid

Run:
    python examples/python_content_routing.py
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict

REPO_SRC = Path(__file__).resolve().parents[1] / "packages" / "python" / "src"
if REPO_SRC.exists():
    sys.path.insert(0, str(REPO_SRC))

from lipi import Lipi

QUEUE_MAP = {
    "en": "support-en",
    "hi": "support-hi",
    "ta": "support-ta",
    "bn": "support-bn",
    "te": "support-te",
    "mr": "support-mr",
}


def route_content(detector: Lipi, text: str) -> Dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        return {"action": "reject", "reason": "empty_or_non_string"}

    res = detector.detect(text, top_k=3)
    if res.is_uncertain:
        return {
            "action": "fallback_default_locale",
            "reason": "low_confidence_short_input",
            "detected": res.language,
            "confidence": res.confidence,
        }

    queue = QUEUE_MAP.get(res.language, f"support-{res.language}")
    route: Dict[str, Any] = {
        "action": "route",
        "queue": queue,
        "language": res.language,
        "writing_style": res.writing_style,
        "confidence": res.confidence,
        "needs_ambiguity_review": res.is_ambiguous,
    }
    if res.is_ambiguous:
        route["candidate_languages"] = [a.language for a in res.alternatives[:2]]
    if res.code_mixed:
        cm = detector.detect_detailed(text)
        route["languages_detected"] = cm.languages_detected
        route["segments"] = [(s.text, s.language) for s in cm.segments]
    return route


if __name__ == "__main__":
    detector = Lipi.load()
    samples = [
        "bhai mera refund abhi tak nahi aaya",
        "yaar that meeting was so boring",
        "आज का meeting बहुत important है",
        "naan school ku poren",
        "Please reset my billing invoice.",
        "hi",
        "",
    ]
    for sample in samples:
        print(repr(sample), "=>", route_content(detector, sample))
