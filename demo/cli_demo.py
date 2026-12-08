"""Interactive and batch CLI demo for Lipi."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages" / "python" / "src"))

from lipi import Lipi


def main() -> None:
    weights = Path(__file__).resolve().parents[1] / "model" / "weights" / "lipi-v1.bin.gz"
    detector = Lipi.load(weights)

    examples = [
        "kal school mein bahut maza aaya",
        "naan school ku poren",
        "kal tum kya kar rahe ho?",
        "ami aaj college jabo na",
        "nenu repu office ki veltunnanu",
        "मैं आज स्कूल जा रहा हूँ",
        "தமிழ் ஒரு செம்மொழி ஆகும்",
        "आज का meeting बहुत important है",
    ]
    for text in examples:
        res = detector.detect(text)
        print(f"{text!r}\n  -> {json.dumps(res.to_dict(), ensure_ascii=False)}")


if __name__ == "__main__":
    main()
