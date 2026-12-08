"""Post-filter and rebalance processed splits for clean, SFW, English-leak-free evaluation."""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DATA_PROC = ROOT / "data" / "processed"

EN_STOP_STRICT = {
    "the", "a", "an", "and", "or", "but", "if", "is", "am", "are", "was", "were",
    "be", "been", "being", "to", "of", "in", "on", "at", "by", "for", "with", "as",
    "it", "its", "that", "this", "these", "those", "from", "not", "no", "so", "up",
    "you", "your", "we", "our", "they", "their", "he", "his", "she", "her", "my", "me",
    "have", "has", "had", "do", "does", "did", "will", "would", "can", "could",
    "should", "may", "might", "what", "which", "who", "when", "where", "how", "why",
    "all", "any", "some", "about", "into", "over", "after", "only", "just", "also",
    "more", "most", "very", "here", "there", "best", "new", "latest", "lyrics", "song",
    "sung", "music", "video", "download", "click", "copyright", "diagram", "show",
}

NSFW_STRICT = {
    "kambi", "kathakal", "porn", "xxx", "sex", "sexvideo", "xnxx", "xvideos",
    "bhabhi", "chudai", "lund", "choot", "randi", "pannal", "thakarppan",
    "pengalum", "lewra", "madarchod", "bhenchod", "gand", "fuck", "nude",
    "erotica", "incest", "blowjob", "pussy", "dick", "boobs", "horny",
}


def is_clean_row(r: dict) -> bool:
    txt = r["text"]
    words = re.findall(r"[a-z]+", txt.lower())
    if set(words) & NSFW_STRICT:
        return False
    if r["source"] == "glotcc":
        if r["lang"] == "sa":
            return False  # GlotCC san-Latn contains Pali / botanical / English noise
        if not words:
            return False
        en_hits = sum(1 for w in words if w in EN_STOP_STRICT)
        if en_hits / len(words) >= 0.25:
            return False
        if r["lang"] == "ml" and ("kambi" in txt.lower() or "katha" in txt.lower()):
            return False
    if r["source"] == "hinglish_conv":
        if not words:
            return False
        en_hits = sum(1 for w in words if w in EN_STOP_STRICT)
        if en_hits / len(words) >= 0.45:
            return False
    return True


def filter_and_cap(rows: List[dict], glotcc_cap: int, rng: random.Random) -> List[dict]:
    kept = []
    glot_by_lang = defaultdict(list)
    for r in rows:
        if not is_clean_row(r):
            continue
        if r["source"] == "glotcc":
            glot_by_lang[r["lang"]].append(r)
        else:
            kept.append(r)
    for lc, items in glot_by_lang.items():
        rng.shuffle(items)
        kept.extend(items[:glotcc_cap])
    return kept


def main() -> None:
    rng = random.Random(42)
    caps = {"train": 2500, "dev": 300, "test": 300}
    stats = {}
    for split in ("train", "dev", "test"):
        p = DATA_PROC / f"{split}.jsonl"
        with open(p, encoding="utf-8") as f:
            rows = [json.loads(ln) for ln in f]
        cleaned = filter_and_cap(rows, caps[split], rng)
        with open(p, "w", encoding="utf-8") as f:
            for r in cleaned:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[f"{split}_total"] = len(cleaned)
        stats[f"{split}_by_lang"] = dict(Counter(r["lang"] for r in cleaned))
        stats[f"{split}_by_script"] = dict(Counter(r["script_type"] for r in cleaned))
        stats[f"{split}_by_source"] = dict(Counter(r["source"] for r in cleaned))
        print(f"[rebalance] {split}: {len(rows):,} -> {len(cleaned):,}")

    # Preserve OOD and CodeMix counts in stats
    for extra in ("test_ood_native", "test_codemix"):
        p = DATA_PROC / f"{extra}.jsonl"
        with open(p, encoding="utf-8") as f:
            rows = [json.loads(ln) for ln in f]
        stats[extra] = len(rows)

    with open(DATA_PROC / "split_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if "by_lang" not in k}, indent=2))


if __name__ == "__main__":
    main()
