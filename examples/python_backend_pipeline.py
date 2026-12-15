"""Language-aware backend pipeline example for Lipi (`lipi-lid`).

Demonstrates a complete offline ETL/moderation pipeline that validates incoming
multilingual records, batch-classifies texts, extracts code-mixed spans, and
routes each record to downstream queues with explicit uncertainty/ambiguity handling.

Installation:
    pip install lipi-lid

Run:
    python examples/python_backend_pipeline.py
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, Iterable, List

REPO_SRC = Path(__file__).resolve().parents[1] / "packages" / "python" / "src"
if REPO_SRC.exists():
    sys.path.insert(0, str(REPO_SRC))

from lipi import Lipi  # noqa: E402


@dataclass(frozen=True)
class PipelineRecord:
    record_id: str
    text: str
    channel: str


@dataclass(frozen=True)
class ProcessedRecord:
    record_id: str
    queue: str
    primary_language: str
    writing_style: str
    code_mixed: bool
    confidence: float
    spans: List[tuple]


def run_pipeline(detector: Lipi, records: Iterable[PipelineRecord]) -> Dict[str, object]:
    """Process records in a single batch and route them to downstream queues."""
    valid_records: List[PipelineRecord] = []
    rejected: List[str] = []

    for rec in records:
        if not isinstance(rec.text, str) or not rec.text.strip():
            rejected.append(rec.record_id)
            continue
        valid_records.append(rec)

    detections = detector.detect_detailed_batch([r.text for r in valid_records], top_k=3)
    processed: List[ProcessedRecord] = []
    queue_counts: Counter = Counter()

    for rec, det in zip(valid_records, detections):
        if det.is_uncertain:
            queue = "triage_manual_or_fallback"
        elif det.is_code_mixed:
            queue = f"codemix_{det.primary_language}_en"
        elif det.is_ambiguous:
            alt_codes = "_".join(a.language for a in det.alternatives[:2])
            queue = f"disambiguate_{alt_codes}"
        else:
            queue = f"lang_{det.primary_language}_{det.writing_style}"

        queue_counts[queue] += 1
        processed.append(
            ProcessedRecord(
                record_id=rec.record_id,
                queue=queue,
                primary_language=det.primary_language,
                writing_style=det.writing_style,
                code_mixed=det.is_code_mixed,
                confidence=det.confidence,
                spans=[(s.text, s.language, s.writing_style) for s in det.segments],
            )
        )

    return {
        "total_input": len(valid_records) + len(rejected),
        "processed_count": len(processed),
        "rejected_ids": rejected,
        "queue_counts": dict(queue_counts),
        "records": processed,
    }


def main() -> None:
    detector = Lipi.load()
    sample_records = [
        PipelineRecord("rec-1", "bhai aaj server deploy kar diya kya?", "support"),
        PipelineRecord("rec-2", "आज का meeting बहुत important है", "chat"),
        PipelineRecord("rec-3", "naan school ku poren", "sms"),
        PipelineRecord("rec-4", "Please share the Q4 invoice PDF.", "email"),
        PipelineRecord("rec-5", "१२३४५", "ocr"),
        PipelineRecord("rec-6", "   ", "sms"),
    ]

    summary = run_pipeline(detector, sample_records)
    print(f"Supported languages loaded: {len(Lipi.supported_languages())}")
    print(f"Processed: {summary['processed_count']} / {summary['total_input']} | Rejected: {summary['rejected_ids']}")
    print("Queue counts:", summary["queue_counts"])
    for item in summary["records"]:
        print(
            f"  {item.record_id} -> {item.queue} "
            f"(lang={item.primary_language}, style={item.writing_style}, conf={item.confidence:.4f}, spans={item.spans})"
        )


if __name__ == "__main__":
    main()
