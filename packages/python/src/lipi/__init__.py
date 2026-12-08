"""Lipi: Tiny, fast, privacy-first language identification for romanized and native Indian languages."""

from .detector import DetectionResult, Lipi, PredictionAlternative

__version__ = "1.0.0"
__all__ = ["Lipi", "DetectionResult", "PredictionAlternative", "__version__"]
