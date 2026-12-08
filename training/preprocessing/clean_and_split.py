"""Clean, deduplicate, and create leak-free train/dev/test splits for Lipi."""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.augmentation.romanize import Romanizer
from training.languages import (
    ALL_CODES,
    LANG_BY_BHASHA,
    LANG_BY_CODE,
    analyze_scripts,
    normalize_text,
)

DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
DATA_PROC.mkdir(parents=True, exist_ok=True)

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_NON_WORD_SPAM_RE = re.compile(r"(.)\1{5,}")
_NSFW_TERMS = {
    "kambi", "kathakal", "porn", "xxx", "sexvideo", "xnxx", "xvideos",
    "bhabhi", "chudai", "lund", "choot", "randi",
}

# English function words to detect English-contaminated *-Latn documents in web crawls
_EN_FUNCTION_WORDS = {
    "the", "and", "that", "have", "for", "not", "with", "you", "this", "but",
    "his", "from", "they", "say", "her", "she", "will", "one", "all", "would",
    "there", "their", "what", "about", "which", "when", "make", "can", "like",
    "just", "know", "take", "into", "year", "your", "some", "could", "them",
    "other", "than", "then", "now", "look", "only", "come", "its", "over",
    "also", "after", "use", "two", "how", "our", "work", "first", "well",
    "because", "any", "these", "give", "most", "was", "were", "are", "been",
    "being", "has", "had", "did", "does",
}


def text_fingerprint(text: str) -> str:
    norm = re.sub(r"[\W_]+", " ", text.lower()).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def is_clean_text(text: str, min_len: int = 4, max_len: int = 400) -> bool:
    if not text:
        return False
    if len(text) < min_len or len(text) > max_len:
        return False
    if _URL_RE.search(text) or _HTML_RE.search(text):
        return False
    if _NON_WORD_SPAM_RE.search(text):
        return False
    # Reject lines with too many digits or symbols
    alpha = sum(1 for c in text if c.isalpha())
    if alpha < 3 or alpha / len(text) < 0.45:
        return False
    low_words = set(re.findall(r"[a-z]+", text.lower()))
    if low_words & _NSFW_TERMS:
        return False
    return True


def is_clean_romanized_web(text: str, lang_code: str) -> bool:
    if not is_clean_text(text, min_len=12, max_len=350):
        return False
    sc = analyze_scripts(text)
    if sc["dominant_script"] != "Latin" or sc["dominant_ratio"] < 0.85:
        return False
    words = re.findall(r"[a-z]+", text.lower())
    if len(words) < 3:
        return False
    # SEO spam check: too many commas or repeated tokens
    if text.count(",") > max(6, len(words) * 0.45):
        return False
    if len(set(words)) / len(words) < 0.45 and len(words) >= 6:
        return False
    # Reject pure English contamination in non-English *-Latn
    if lang_code != "en":
        en_hits = sum(1 for w in words if w in _EN_FUNCTION_WORDS)
        if en_hits / len(words) >= 0.35:
            return False
    return True


def load_bhasha_records() -> List[dict]:
    path = DATA_RAW / "bhasha" / "bhasha-abhijnaanam.zip"
    with zipfile.ZipFile(path) as z:
        with z.open("bhasha-abhijnaanam.json") as f:
            raw = json.load(f)["data"]

    # Group by normalized native sentence so identical native sentences never cross splits
    groups: Dict[str, List[dict]] = defaultdict(list)
    for row in raw:
        lang_info = LANG_BY_BHASHA.get(row.get("language", ""))
        if not lang_info:
            continue
        nat = normalize_text(row.get("native sentence") or "")
        rom = normalize_text(row.get("romanized sentence") or "")
        key = text_fingerprint(nat) if nat else text_fingerprint(rom)
        groups[key].append({
            "lang": lang_info.code,
            "source": row.get("source", "Bhasha"),
            "nat": nat,
            "rom": rom,
            "group_key": key,
        })
    return [recs[0] for recs in groups.values()]


def main() -> None:
    rng = random.Random(42)
    bhasha_records = load_bhasha_records()
    print(f"[split] Deduplicated Bhasha-Abhijnaanam sentence records: {len(bhasha_records):,}")

    # Stratified split by (lang, source, has_rom) at the record level (70% train / 15% dev / 15% test)
    buckets: Dict[Tuple[str, str, bool], List[dict]] = defaultdict(list)
    for rec in bhasha_records:
        buckets[(rec["lang"], rec["source"], bool(rec["rom"]))].append(rec)

    bhasha_splits: Dict[str, List[dict]] = {"train": [], "dev": [], "test": []}
    for _, recs in sorted(buckets.items()):
        rng.shuffle(recs)
        n = len(recs)
        n_test = max(1, int(round(0.15 * n))) if n >= 5 else (1 if n >= 3 else 0)
        n_dev = max(1, int(round(0.15 * n))) if n >= 5 else (1 if n >= 4 else 0)
        test_part = recs[:n_test]
        dev_part = recs[n_test : n_test + n_dev]
        train_part = recs[n_test + n_dev :]
        bhasha_splits["test"].extend(test_part)
        bhasha_splits["dev"].extend(dev_part)
        bhasha_splits["train"].extend(train_part)

    # Track ALL dev+test text fingerprints so ZERO auxiliary/synthetic sources can leak them
    protected_fps: Set[str] = set()
    for split_name in ("dev", "test"):
        for rec in bhasha_splits[split_name]:
            if rec["nat"]:
                protected_fps.add(text_fingerprint(rec["nat"]))
            if rec["rom"]:
                protected_fps.add(text_fingerprint(rec["rom"]))

    train_rows: List[dict] = []
    dev_rows: List[dict] = []
    test_rows: List[dict] = []
    seen_all_fps: Set[str] = set()

    def emit_row(target: List[dict], text: str, lang: str, script_type: str, source: str, code_mixed: bool = False, check_protected: bool = True) -> bool:
        fp = text_fingerprint(text)
        if fp in seen_all_fps:
            return False
        if check_protected and fp in protected_fps:
            return False
        seen_all_fps.add(fp)
        target.append({
            "text": text,
            "lang": lang,
            "script_type": script_type,  # "romanized", "native", "english"
            "source": source,
            "code_mixed": code_mixed,
        })
        return True

    # 1. Emit Bhasha dev and test first (priority for protected eval integrity)
    for split_name, target in [("test", test_rows), ("dev", dev_rows)]:
        for rec in bhasha_splits[split_name]:
            if rec["nat"] and is_clean_text(rec["nat"], min_len=3):
                emit_row(target, rec["nat"], rec["lang"], "native", f"bhasha_{rec['source']}", check_protected=False)
            if rec["rom"] and is_clean_text(rec["rom"], min_len=3):
                emit_row(target, rec["rom"], rec["lang"], "romanized", f"bhasha_{rec['source']}", check_protected=False)

    # 2. Emit Bhasha train
    for rec in bhasha_splits["train"]:
        if rec["nat"] and is_clean_text(rec["nat"], min_len=3):
            emit_row(train_rows, rec["nat"], rec["lang"], "native", f"bhasha_{rec['source']}")
        if rec["rom"] and is_clean_text(rec["rom"], min_len=3):
            emit_row(train_rows, rec["rom"], rec["lang"], "romanized", f"bhasha_{rec['source']}")

    # 3. GlotCC-V1 cleaned web romanized (split 70/15/15 by doc, then sentence-chunked)
    glotcc_dir = DATA_RAW / "glotcc"
    glotcc_counts = Counter()
    for path in sorted(glotcc_dir.glob("*_latn.jsonl")):
        docs = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                if obj["prob"] < 0.72 or obj["script_pct"] < 0.85:
                    continue
                if "short_line" in obj.get("warnings", []):
                    pass
                # Segment doc into lines/sentences
                for seg in re.split(r"[\n\r]+|(?<=[.!?])\s+", obj["content"]):
                    seg = normalize_text(seg)
                    if is_clean_romanized_web(seg, obj["lang"]):
                        docs.append((seg, obj["lang"]))
        rng.shuffle(docs)
        n = len(docs)
        if n == 0:
            continue
        n_test = int(0.15 * n) if n >= 20 else 0
        n_dev = int(0.15 * n) if n >= 20 else 0
        for seg, lc in docs[:n_test]:
            if emit_row(test_rows, seg, lc, "romanized", "glotcc"):
                glotcc_counts[f"{lc}_test"] += 1
        for seg, lc in docs[n_test : n_test + n_dev]:
            if emit_row(dev_rows, seg, lc, "romanized", "glotcc"):
                glotcc_counts[f"{lc}_dev"] += 1
        for seg, lc in docs[n_test + n_dev :]:
            if emit_row(train_rows, seg, lc, "romanized", "glotcc"):
                glotcc_counts[f"{lc}_train"] += 1
    print(f"[split] GlotCC-V1 clean romanized segments: {dict(glotcc_counts)}")

    # 4. Auxiliary conversational Hinglish (findnitai/english-to-hinglish) -> 80/10/10
    hing_path = DATA_RAW / "hinglish_conv.jsonl"
    if hing_path.exists():
        hing_items = []
        with open(hing_path, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                txt = obj["hi_ng"]
                if is_clean_text(txt, min_len=6, max_len=250):
                    sc = analyze_scripts(txt)
                    if sc["dominant_script"] == "Latin":
                        hing_items.append(txt)
        rng.shuffle(hing_items)
        # Cap at 6,000 train, 500 dev, 500 test so Hindi doesn't overwhelm other classes
        hing_items = hing_items[:7000]
        for txt in hing_items[:500]:
            emit_row(test_rows, txt, "hi", "romanized", "hinglish_conv")
        for txt in hing_items[500:1000]:
            emit_row(dev_rows, txt, "hi", "romanized", "hinglish_conv")
        for txt in hing_items[1000:]:
            emit_row(train_rows, txt, "hi", "romanized", "hinglish_conv")

    # 5. Auxiliary Telugu Romanized CulturaX -> cap 6,000 train / 500 dev / 500 test
    te_path = DATA_RAW / "telugu_rom_culturax.txt"
    if te_path.exists():
        te_items = []
        with open(te_path, encoding="utf-8") as f:
            for line in f:
                txt = normalize_text(line)
                if is_clean_romanized_web(txt, "te"):
                    te_items.append(txt)
                if len(te_items) >= 7000:
                    break
        rng.shuffle(te_items)
        for txt in te_items[:500]:
            emit_row(test_rows, txt, "te", "romanized", "culturax_te_rom")
        for txt in te_items[500:1000]:
            emit_row(dev_rows, txt, "te", "romanized", "culturax_te_rom")
        for txt in te_items[1000:]:
            emit_row(train_rows, txt, "te", "romanized", "culturax_te_rom")

    # 6. IndicCorpV2 native + English + realistic synthetic romanization + short snippets
    print("[split] Processing IndicCorpV2 + synthetic romanization...")
    romanizer = Romanizer(load_lexicons=True)
    indic_dir = DATA_RAW / "indiccorp"
    ood_native_test: List[dict] = []

    for txt_file in sorted(indic_dir.glob("*.txt")):
        code = txt_file.stem
        with open(txt_file, encoding="utf-8") as f:
            lines = [normalize_text(ln) for ln in f if is_clean_text(normalize_text(ln), min_len=12, max_len=350)]
        # Filter out lines matching any protected Bhasha dev/test sentence
        lines = [ln for ln in lines if text_fingerprint(ln) not in protected_fps]
        rng.shuffle(lines)

        if code == "en":
            # English: 1500 test, 1500 dev, up to 22000 train (including short 2-6 word snippets!)
            for ln in lines[:1500]:
                emit_row(test_rows, ln, "en", "english", "indiccorp_en")
            for ln in lines[1500:3000]:
                emit_row(dev_rows, ln, "en", "english", "indiccorp_en")
            for idx, ln in enumerate(lines[3000:23000]):
                emit_row(train_rows, ln, "en", "english", "indiccorp_en")
                # Also emit short 2-6 word English phrases so short English isn't confused with Hinglish
                if idx % 3 == 0:
                    words = ln.split()
                    if len(words) >= 5:
                        k = rng.randint(2, min(6, len(words)))
                        start = rng.randint(0, len(words) - k)
                        snip = " ".join(words[start : start + k])
                        if is_clean_text(snip, min_len=6):
                            emit_row(train_rows, snip, "en", "english", "indiccorp_en_short")
            continue

        # Indic native languages: hold out 400 for OOD native test + 400 for dev, rest for train + synthetic rom
        for ln in lines[:400]:
            emit_row(ood_native_test, ln, code, "native", "indiccorp_ood")
        for ln in lines[400:800]:
            emit_row(dev_rows, ln, code, "native", "indiccorp_dev")

        # Up to 6,000 native + up to 5,500 synthetic romanized (+ short conversational windows!)
        train_pool = lines[800:7500]
        synth_count = 0
        for idx, ln in enumerate(train_pool):
            if idx < 5000:
                emit_row(train_rows, ln, code, "native", "indiccorp_train")
            if code != "sat" and synth_count < 6000:
                rom, cm = romanizer.romanize_sentence(ln, code, rng, informal_prob=0.40, codemix_prob=0.14)
                if rom and is_clean_text(rom, min_len=6, max_len=350):
                    if emit_row(train_rows, rom, code, "romanized", "synth_aksharantar", code_mixed=cm):
                        synth_count += 1
                    # Extract short 2-6 word conversational snippet for robustness on short chats!
                    words = rom.split()
                    if len(words) >= 5 and idx % 2 == 0:
                        k = rng.randint(2, min(6, len(words)))
                        start = rng.randint(0, len(words) - k)
                        snip = " ".join(words[start : start + k])
                        if is_clean_text(snip, min_len=6):
                            emit_row(train_rows, snip, code, "romanized", "synth_short", code_mixed=cm)

    # 7. Filtered Dakshina Natural CodeMixed -> held-out Code-Mixed Test ONLY (deduplicated against train+dev!)
    cm_test_rows: List[dict] = []
    train_dev_fps = {text_fingerprint(r["text"]) for r in train_rows} | {text_fingerprint(r["text"]) for r in dev_rows}
    cm_dir = DATA_RAW / "codemix"
    for path in sorted(cm_dir.glob("*.jsonl")):
        lc = path.stem
        with open(path, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                nat = normalize_text(obj.get("native", ""))
                cm_rom = normalize_text(obj.get("CM_roman", ""))
                # Ensure underlying Dakshina sentence wasn't in our train or dev splits!
                if nat and text_fingerprint(nat) in train_dev_fps:
                    continue
                if cm_rom and text_fingerprint(cm_rom) not in train_dev_fps and is_clean_text(cm_rom, min_len=8):
                    cm_test_rows.append({
                        "text": cm_rom,
                        "lang": lc,
                        "script_type": "romanized",
                        "source": "dakshina_codemix",
                        "code_mixed": True,
                    })

    # Write processed JSONL splits
    def write_jsonl(name: str, rows: List[dict]) -> None:
        p = DATA_PROC / f"{name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[split] Wrote {name}.jsonl: {len(rows):,} rows")

    write_jsonl("train", train_rows)
    write_jsonl("dev", dev_rows)
    write_jsonl("test", test_rows)
    write_jsonl("test_ood_native", ood_native_test)
    write_jsonl("test_codemix", cm_test_rows)

    # Summary stats
    summary = {
        "train_total": len(train_rows),
        "dev_total": len(dev_rows),
        "test_total": len(test_rows),
        "test_ood_native": len(ood_native_test),
        "test_codemix": len(cm_test_rows),
        "train_by_lang": dict(Counter(r["lang"] for r in train_rows)),
        "train_by_script": dict(Counter(r["script_type"] for r in train_rows)),
        "test_by_lang": dict(Counter(r["lang"] for r in test_rows)),
        "test_by_script": dict(Counter(r["script_type"] for r in test_rows)),
    }
    with open(DATA_PROC / "split_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("[split] Done! Stats saved to data/processed/split_stats.json")


if __name__ == "__main__":
    main()
