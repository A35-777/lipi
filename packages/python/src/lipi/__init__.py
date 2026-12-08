"""Lipi: Tiny, fast, privacy-first language identification for romanized and native Indian languages."""

from .detector import (
    DetailedDetectionResult,
    DetectionResult,
    LanguageSegment,
    Lipi,
    PredictionAlternative,
)

__version__ = "2.0.0"
__all__ = [
    "Lipi",
    "DetectionResult",
    "DetailedDetectionResult",
    "LanguageSegment",
    "PredictionAlternative",
    "__version__",
]
