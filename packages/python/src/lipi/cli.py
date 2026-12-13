"""Lightweight command-line interface for Lipi (`lipi-lid`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import Lipi, __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lipi",
        description="Offline language identification and code-mixing span detection for Indian languages + English.",
    )
    parser.add_argument(
        "text",
        nargs="*",
        help="Input text to classify. If omitted, reads lines from stdin.",
    )
    parser.add_argument(
        "-d",
        "--detailed",
        action="store_true",
        help="Run detect_detailed() and return word/span code-mixing segments.",
    )
    parser.add_argument(
        "-j",
        "--json",
        action="store_true",
        help="Output JSON instead of a human-readable summary.",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=3,
        help="Number of ranked alternatives to include (default: 3).",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Optional path to a custom .bin.gz weights bundle (e.g. lipi-v1.bin.gz).",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"lipi-lid {__version__}",
    )
    return parser


def _format_human(result: dict, detailed: bool) -> str:
    flags = []
    if result.get("code_mixed") or result.get("is_code_mixed"):
        flags.append("code-mixed")
    if result.get("is_uncertain"):
        flags.append("uncertain")
    elif result.get("is_ambiguous"):
        flags.append("ambiguous")
    flag_str = f" [{', '.join(flags)}]" if flags else ""
    line = (
        f"{result['language']} ({result['language_name']}) | "
        f"style={result['writing_style']} | conf={result['confidence']:.2%}{flag_str} | "
        f"{result['latency_ms']:.2f} ms"
    )
    if detailed and result.get("segments"):
        segs = " ".join(f"[{s['text']}|{s['language']}]" for s in result["segments"])
        line = f"{line}\n  segments: {segs}"
    return line


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.text:
        inputs = [" ".join(args.text)]
    elif not sys.stdin.isatty():
        inputs = [ln.rstrip("\r\n") for ln in sys.stdin if ln.strip()]
    else:
        parser.print_help()
        return 2

    if not inputs:
        parser.print_help()
        return 2

    try:
        detector = Lipi.load(args.weights)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for item in inputs:
        res = (
            detector.detect_detailed(item, top_k=args.top_k)
            if args.detailed
            else detector.detect(item, top_k=args.top_k)
        )
        payload = res.to_dict()
        if args.json:
            print(json.dumps(payload, ensure_ascii=False))
        else:
            print(_format_human(payload, detailed=args.detailed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
