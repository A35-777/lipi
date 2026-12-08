"""Fix noisy Urdu synthetic romanizations and enrich colloquial short forms in train.jsonl."""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.augmentation.romanize import Romanizer
from training.languages import normalize_text
from training.preprocessing.clean_and_split import is_clean_text, text_fingerprint

DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"


def tamil_colloquial_variant(s: str, rng: random.Random) -> str:
    # Spoken Tanglish often drops intervocalic -g- in present tense and detaches/shortens -ukku -> ku
    s = re.sub(r"giren\b", "ren", s)
    s = re.sub(r"giraen\b", "ren", s)
    s = re.sub(r"giraan\b", "raan", s)
    s = re.sub(r"giraal\b", "raal", s)
    s = re.sub(r"giraar\b", "raar", s)
    s = re.sub(r"ukku\b", " ku" if rng.random() < 0.6 else "ku", s)
    s = re.sub(r"ikku\b", " ku" if rng.random() < 0.5 else "ku", s)
    return normalize_text(s)


def main() -> None:
    rng = random.Random(101)
    # Collect protected dev+test fingerprints
    protected = set()
    for sp in ("dev.jsonl", "test.jsonl"):
        with open(DATA_PROC / sp, encoding="utf-8") as f:
            for ln in f:
                protected.add(text_fingerprint(json.loads(ln)["text"]))

    romanizer = Romanizer(load_lexicons=True)

    # Read existing train.jsonl, dropping old ur/hi synth_* and doi/sat romanized
    kept = []
    ta_synth = []
    with open(DATA_PROC / "train.jsonl", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            if r["lang"] in ("ur", "hi") and r["source"] in ("synth_aksharantar", "synth_short"):
                continue
            if r["lang"] in ("doi", "sat") and r["script_type"] == "romanized":
                continue
            kept.append(r)
            if r["lang"] == "ta" and r["source"] == "synth_aksharantar" and len(ta_synth) < 2500:
                ta_synth.append(r["text"])

    print(f"[fix_roman_train] Kept {len(kept):,} clean train rows", flush=True)

    # Re-generate clean Urdu and Hindi synthetic romanized from IndicCorpV2
    for target_lang in ("ur", "hi"):
        p_txt = DATA_RAW / "indiccorp" / f"{target_lang}.txt"
        with open(p_txt, encoding="utf-8") as f:
            src_lines = [normalize_text(x) for x in f if is_clean_text(normalize_text(x), min_len=12, max_len=350)]
        rng.shuffle(src_lines)
        added = 0
        for idx, ln in enumerate(src_lines[:7500]):
            if added >= 6000:
                break
            if text_fingerprint(ln) in protected:
                continue
            rom, cm = romanizer.romanize_sentence(ln, target_lang, rng, informal_prob=0.35, codemix_prob=0.10)
            if rom and is_clean_text(rom, min_len=6, max_len=350) and text_fingerprint(rom) not in protected:
                kept.append({"text": rom, "lang": target_lang, "script_type": "romanized", "source": "synth_aksharantar", "code_mixed": cm})
                added += 1
                words = rom.split()
                if len(words) >= 5 and idx % 2 == 0:
                    k = rng.randint(2, min(6, len(words)))
                    st = rng.randint(0, len(words) - k)
                    snip = " ".join(words[st : st + k])
                    if is_clean_text(snip, min_len=6) and text_fingerprint(snip) not in protected:
                        kept.append({"text": snip, "lang": target_lang, "script_type": "romanized", "source": "synth_short", "code_mixed": cm})
        print(f"[fix_roman_train] Regenerated {target_lang}={added:,}", flush=True)

    # Add colloquial Tamil variants (detaching -ku, spoken -ren/-raan)
    added_ta = 0
    for txt in ta_synth:
        col = tamil_colloquial_variant(txt, rng)
        if col != txt and is_clean_text(col, min_len=6) and text_fingerprint(col) not in protected:
            kept.append({"text": col, "lang": "ta", "script_type": "romanized", "source": "synth_colloquial", "code_mixed": False})
            words = col.split()
            if len(words) >= 4:
                k = rng.randint(2, min(5, len(words)))
                st = rng.randint(0, len(words) - k)
                snip = " ".join(words[st : st + k])
                if is_clean_text(snip, min_len=6) and text_fingerprint(snip) not in protected:
                    kept.append({"text": snip, "lang": "ta", "script_type": "romanized", "source": "synth_colloquial_short", "code_mixed": False})
            added_ta += 1

    with open(DATA_PROC / "train.jsonl", "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[fix_roman_train] Added ta_colloquial={added_ta:,}. New train={len(kept):,}", flush=True)


if __name__ == "__main__":
    main()
