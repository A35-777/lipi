"""Lipi: Tiny, fast, privacy-first language identification for romanized and native Indian languages."""

from .detector import (
    DetailedDetectionResult,
    DetectionResult,
    LanguageSegment,
    Lipi,
    PredictionAlternative,
)
from .languages import LANGUAGE_NAMES

__version__ = "2.0.2"
__all__ = [
    "Lipi",
    "DetectionResult",
    "DetailedDetectionResult",
    "LanguageSegment",
    "PredictionAlternative",
    "LANGUAGE_NAMES",
    "__version__",
]
