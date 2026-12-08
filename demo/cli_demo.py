"""Interactive and batch CLI demo for Lipi Next (v2.0.0)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages" / "python" / "src"))

from lipi import Lipi


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    next_weights = repo_root / "model" / "next" / "weights" / "lipi-next-v2.bin.gz"
    detector = Lipi.load(next_weights if next_weights.exists() else None)

    examples = [
        "kal school mein bahut maza aaya",
        "naan school ku poren",
        "kal tum kya kar rahe ho?",
        "yaar that meeting was so boring",
        "ami aaj college jabo na",
        "nenu repu office ki veltunnanu",
        "Hanv dispott'to batmi-potr vachunk khub passand kortam",
        "ham ja rahal chhi aa ahan katay chhi",
        "मैं आज स्कूल जा रहा हूँ",
        "தமிழ் ஒரு செம்மொழி ஆகும்",
        "आज का meeting बहुत important है",
    ]
    for text in examples:
        res = detector.detect_detailed(text)
        print(f"{text!r}\n  -> {json.dumps(res.to_dict(), ensure_ascii=False)}")


if __name__ == "__main__":
    main()
