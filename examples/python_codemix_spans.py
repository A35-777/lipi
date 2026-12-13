"""Practical example: word-span code-mixing analysis with Lipi Next (v2.0.0)."""

from __future__ import annotations

from pathlib import Path
import sys

# Allows running directly from a cloned repo without `pip install -e ./packages/python`
REPO_SRC = Path(__file__).resolve().parents[1] / "packages" / "python" / "src"
if REPO_SRC.exists():
    sys.path.insert(0, str(REPO_SRC))

from lipi import Lipi


def main() -> None:
    detector = Lipi.load()

    samples = [
        "yaar that meeting was so boring",
        "Engine-ta 2 parts-e divided, depending on kothay combustion hoy.",
        "आज का meeting बहुत important है",
        "naan office ku late ah varen, traffic romba jaasti irukku",
    ]

    for text in samples:
        res = detector.detect_detailed(text, top_k=3)
        print(f"Input: {text}")
        print(
            f"  Primary: {res.language_name} ({res.language}) | "
            f"style={res.writing_style} | code_mixed={res.is_code_mixed} | "
            f"languages={res.languages_detected} | conf={res.confidence:.2%}"
        )
        print("  Spans:", [(seg.text, seg.language, seg.writing_style) for seg in res.segments])
        print()


if __name__ == "__main__":
    main()
