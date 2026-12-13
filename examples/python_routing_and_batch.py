"""Practical example: LLM/chatbot routing and uncertain-input gating with Lipi."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_SRC = Path(__file__).resolve().parents[1] / "packages" / "python" / "src"
if REPO_SRC.exists():
    sys.path.insert(0, str(REPO_SRC))

from lipi import Lipi


def route_support_message(detector: Lipi, text: str) -> dict:
    """Route incoming multilingual messages while guarding short/ambiguous inputs."""
    res = detector.detect(text, top_k=3)

    if res.is_uncertain:
        return {
            "action": "ask_clarification_or_fallback",
            "reason": "input too short or low confidence",
            "top_candidates": [(a.language, a.confidence) for a in res.alternatives],
        }

    if res.is_ambiguous:
        return {
            "action": "route_with_secondary_candidate",
            "primary": res.language,
            "candidates": [(a.language, a.confidence) for a in res.alternatives[:2]],
            "writing_style": res.writing_style,
        }

    return {
        "action": "route_direct",
        "language": res.language,
        "writing_style": res.writing_style,
        "code_mixed": res.code_mixed,
        "confidence": res.confidence,
    }


def main() -> None:
    detector = Lipi.load()

    inbox = [
        "bhai mera order abhi tak deliver nahi hua",
        "Please send the invoice for last month.",
        "me aaj gharun kaam karnar aahe",
        "ok",
        "ami aaj college jabo na",
    ]

    # Single-message routing decisions
    for msg in inbox:
        print(f"{msg!r}\n  -> {route_support_message(detector, msg)}")

    # High-throughput batch classification
    batch = detector.detect_batch(inbox)
    confident = [(msg, r.language, r.confidence) for msg, r in zip(inbox, batch) if not r.is_uncertain]
    print(f"\nConfident batch items: {len(confident)}/{len(inbox)}")


if __name__ == "__main__":
    main()
