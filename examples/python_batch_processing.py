"""Offline batch text-processing example for Lipi (`lipi-lid`).

Useful for tagging support logs, social corpora, dataset rows, or user reviews
in bulk on CPU with a single pre-loaded model instance.

Installation:
    pip install lipi-lid

Run:
    python examples/python_batch_processing.py
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
import time
from typing import Dict, List

REPO_SRC = Path(__file__).resolve().parents[1] / "packages" / "python" / "src"
if REPO_SRC.exists():
    sys.path.insert(0, str(REPO_SRC))

from lipi import Lipi


def process_records(detector: Lipi, records: List[str]) -> Dict[str, object]:
    """Validate records, classify in batch, and extract spans for code-mixed rows."""
    valid_texts: List[str] = []
    skipped = 0
    for item in records:
        if isinstance(item, str) and item.strip():
            valid_texts.append(item)
        else:
            skipped += 1

    t0 = time.perf_counter()
    batch_results = detector.detect_batch(valid_texts, top_k=3)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    counts = Counter()
    detailed_rows = []
    for text, res in zip(valid_texts, batch_results):
        counts[res.language if not res.is_uncertain else "uncertain"] += 1
        row = {
            "text": text,
            "language": res.language,
            "writing_style": res.writing_style,
            "confidence": res.confidence,
            "is_uncertain": res.is_uncertain,
            "code_mixed": res.code_mixed,
        }
        if res.code_mixed:
            det = detector.detect_detailed(text)
            row["segments"] = [(s.text, s.language) for s in det.segments]
        detailed_rows.append(row)

    return {
        "processed": len(valid_texts),
        "skipped_invalid": skipped,
        "batch_ms": round(elapsed_ms, 2),
        "language_counts": dict(counts),
        "rows": detailed_rows,
    }


if __name__ == "__main__":
    detector = Lipi.load()
    sample_corpus = [
        "kal school mein bahut maza aaya",
        "naan school ku poren",
        "ami aaj college jabo na",
        "தமிழ் ஒரு செம்மொழி ஆகும்",
        "yaar that meeting was so boring",
        "आज का meeting बहुत important है",
        "Please send the quarterly report before 5 PM.",
        "ok",
        "",
    ]
    report = process_records(detector, sample_corpus)
    print("Summary:", {k: v for k, v in report.items() if k != "rows"})
    for row in report["rows"]:
        print(" ->", row)
