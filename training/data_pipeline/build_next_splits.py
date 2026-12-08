"""Build clean, leak-free Lipi Next training, dev, Strict OOD, Short-Text, and Span datasets.

Preserves data/processed/* (Lipi v1.0.0) untouched and creates data/next/*.
"""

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
from training.languages import LANG_BY_BHASHA, LANG_BY_CODE, analyze_scripts, normalize_text
from training.preprocessing.clean_and_split import is_clean_text, is_clean_romanized_web, text_fingerprint

DATA_RAW = ROOT / "data" / "raw"
DATA_RAW_NEXT = ROOT / "data" / "raw_next"
DATA_PROC = ROOT / "data" / "processed"
DATA_NEXT = ROOT / "data" / "next"
DATA_NEXT.mkdir(parents=True, exist_ok=True)

EN_FUNCTION_STRICT = {
    "the", "a", "an", "and", "or", "but", "if", "is", "am", "are", "was", "were",
    "be", "been", "being", "to", "of", "in", "on", "at", "by", "for", "with", "as",
    "it", "its", "that", "this", "these", "those", "from", "not", "no", "so", "up",
    "you", "your", "we", "our", "they", "their", "he", "his", "she", "her",
    "have", "has", "had", "do", "does", "did", "will", "would", "can", "could",
    "should", "may", "might", "what", "which", "who", "when", "where", "how", "why",
    "into", "over", "after", "only", "also", "more", "most", "very", "there", "because",
    "due", "during", "such", "many", "several", "around", "however", "another",
}

NSFW_STRICT = {
    "kambi", "kathakal", "porn", "xxx", "sex", "sexvideo", "xnxx", "xvideos",
    "bhabhi", "chudai", "lund", "choot", "randi", "pannal", "thakarppan",
    "pengalum", "lewra", "madarchod", "bhenchod", "gand", "fuck", "nude",
    "erotica", "incest", "blowjob", "pussy", "dick", "boobs", "horny",
}


def load_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def is_english_contaminated(text: str, thresh: float = 0.22) -> bool:
    words = re.findall(r"[a-z]+", text.lower())
    if len(words) < 4:
        return False
    hits = sum(1 for w in words if w in EN_FUNCTION_STRICT)
    return (hits / len(words)) >= thresh


def is_clean_sfw(text: str) -> bool:
    words = set(re.findall(r"[a-z]+", text.lower()))
    return not bool(words & NSFW_STRICT)


def build_codemix_span_splits(rng: random.Random) -> Tuple[List[dict], List[dict], List[dict], Set[str]]:
    """Split human-annotated CodeMixBench spans 50% train / 20% dev / 30% test by unique tweet text."""
    raw = load_jsonl(DATA_RAW_NEXT / "codemix_bench_spans.jsonl")
    by_pair: Dict[str, List[dict]] = defaultdict(list)
    seen = set()
    for r in raw:
        fp = text_fingerprint(r["text"])
        if fp in seen:
            continue
        seen.add(fp)
        by_pair[r["pair"]].append(r)

    tr, dv, te = [], [], []
    protected_cm_fps: Set[str] = set()
    for pair, items in sorted(by_pair.items()):
        rng.shuffle(items)
        n = len(items)
        n_te = int(0.30 * n)
        n_dv = int(0.20 * n)
        te_part = items[:n_te]
        dv_part = items[n_te : n_te + n_dv]
        tr_part = items[n_te + n_dv :]
        te.extend(te_part)
        dv.extend(dv_part)
        tr.extend(tr_part)
        for item in te_part + dv_part:
            protected_cm_fps.add(text_fingerprint(item["text"]))

    print(f"[next-splits] CodeMixBench span splits -> train={len(tr)}, dev={len(dv)}, test={len(te)}")
    return tr, dv, te, protected_cm_fps


def build_strict_ood_and_protected(
    rng: random.Random,
    cm_span_test: List[dict],
) -> Tuple[List[dict], List[dict], Set[str]]:
    """Build Strict Zero-Exposure OOD Benchmark and Dedicated Short-Text Benchmark."""
    v1_train_fps = {text_fingerprint(r["text"]) for r in load_jsonl(DATA_PROC / "train.jsonl")}
    v1_dev_fps = {text_fingerprint(r["text"]) for r in load_jsonl(DATA_PROC / "dev.jsonl")}
    v1_test_rows = load_jsonl(DATA_PROC / "test.jsonl")
    v1_test_fps = {text_fingerprint(r["text"]) for r in v1_test_rows}
    v1_cm_fps = {text_fingerprint(r["text"]) for r in load_jsonl(DATA_PROC / "test_codemix.jsonl")}

    strict_ood: List[dict] = []
    short_test: List[dict] = []
    seen_ood: Set[str] = set()
    seen_short: Set[str] = set()

    def add_ood(text: str, lang: str, script_type: str, source: str) -> bool:
        t = normalize_text(text)
        if not t or not is_clean_sfw(t):
            return False
        fp = text_fingerprint(t)
        if fp in seen_ood:
            return False
        seen_ood.add(fp)
        strict_ood.append({"text": t, "lang": lang, "script_type": script_type, "source": source})
        return True

    def add_short(text: str, lang: str, script_type: str, source: str) -> bool:
        t = normalize_text(text)
        wc = len(t.split())
        if wc < 1 or wc > 4 or not is_clean_sfw(t):
            return False
        sc = analyze_scripts(t)
        if sc["total_alpha"] < 2:
            return False
        fp = text_fingerprint(t)
        if fp in seen_short:
            return False
        seen_short.add(fp)
        short_test.append({"text": t, "lang": lang, "script_type": script_type, "source": source})
        return True

    # 1. Konkani OOD (konkani/konkani-bench MIT - 0% in train_next!)
    for r in load_jsonl(DATA_RAW_NEXT / "ood_konkani_bench.jsonl"):
        if r.get("roman"):
            add_ood(r["roman"], "kok", "romanized", "ood_konkani_bench")
        if r.get("devanagari"):
            add_ood(r["devanagari"], "kok", "native", "ood_konkani_bench_native")

    # 2. Banglish & English OOD (Ayon128 test.csv MIT & sifat-febo banglish_bench Apache-2.0 - 0% in train_next!)
    ayon_rows = load_jsonl(DATA_RAW_NEXT / "ood_ayon_banglish_en.jsonl")
    rng.shuffle(ayon_rows)
    bn_c, en_c = 0, 0
    for r in ayon_rows:
        bn_t = r["bn"]
        if bn_c < 450 and is_clean_text(bn_t, 8, 280) and not is_english_contaminated(bn_t, 0.45):
            if add_ood(bn_t, "bn", "romanized", "ood_ayon_banglish"):
                bn_c += 1
        en_t = r["en"]
        if en_c < 450 and is_clean_text(en_t, 8, 280):
            if add_ood(en_t, "en", "english", "ood_ayon_english"):
                en_c += 1
            if 1 <= len(en_t.split()) <= 4:
                add_short(en_t, "en", "english", "ood_ayon_en_short")

    for r in load_jsonl(DATA_RAW_NEXT / "ood_banglish_bench.jsonl"):
        t = r["text"]
        if is_clean_text(t, 4, 240):
            add_ood(t, "bn", "romanized", "ood_banglish_bench")
            if 1 <= len(t.split()) <= 4:
                add_short(t, "bn", "romanized", "ood_banglish_bench_short")

    # 3. Roman Urdu OOD (zaltahir/roman-urdu-parl-clean validation Apache-2.0 - 0% in train_next!)
    ur_lines = [l.strip() for l in open(DATA_RAW_NEXT / "ood_roman_urdu_parl.txt", encoding="utf-8") if l.strip()]
    rng.shuffle(ur_lines)
    ur_c = 0
    for t in ur_lines:
        if is_clean_text(t, 6, 260) and not is_english_contaminated(t, 0.30):
            if ur_c < 450 and add_ood(t, "ur", "romanized", "ood_roman_urdu_parl"):
                ur_c += 1
            if 1 <= len(t.split()) <= 4:
                add_short(t, "ur", "romanized", "ood_roman_urdu_short")

    # 4. Tanglish OOD (vishnu-n/TanglishSTS CC-BY-4.0 - 0% in train_next!)
    ta_lines = [l.strip() for l in open(DATA_RAW_NEXT / "ood_tanglish_sts.txt", encoding="utf-8") if l.strip()]
    rng.shuffle(ta_lines)
    for t in ta_lines[:500]:
        if is_clean_text(t, 6, 260) and not is_english_contaminated(t, 0.45):
            add_ood(t, "ta", "romanized", "ood_tanglish_sts")

    # Tanglish short test tail (offset >= 80,000, strictly excluded from train_next!)
    for t in open(DATA_RAW_NEXT / "tanglish_short_test.txt", encoding="utf-8"):
        t = normalize_text(t)
        if t and not is_english_contaminated(t, 0.35):
            add_short(t, "ta", "romanized", "ood_tanglish_short")

    # 5. Telugu OOD (Telugu-LLM-Labs GPTeacher romanized MIT - 0% in train_next!)
    for t in open(DATA_RAW_NEXT / "ood_telugu_gpteacher.txt", encoding="utf-8"):
        t = normalize_text(t)
        if is_clean_text(t, 8, 260):
            add_ood(t, "te", "romanized", "ood_telugu_gpteacher")

    # 6. Hindi, Marathi, Nepali OOD from held-out CodeMixBench test tweets where target language >= 60% of alpha tokens
    cm_counts = Counter()
    for r in cm_span_test:
        tgt = r["matrix"]
        toks, tags = r["tokens"], r["tags"]
        alpha_tags = [tg for tk, tg in zip(toks, tags) if any(c.isalpha() for c in tk) and not tk.startswith("@") and not tk.startswith("http")]
        if not alpha_tags:
            continue
        tgt_ratio = sum(1 for tg in alpha_tags if tg == tgt) / len(alpha_tags)
        clean_toks = [tk for tk in toks if not tk.startswith("@") and not tk.startswith("http")]
        clean_txt = normalize_text(" ".join(clean_toks))
        if tgt_ratio >= 0.60 and is_clean_text(clean_txt, 8, 250) and cm_counts[tgt] < 300:
            if add_ood(clean_txt, tgt, "romanized", f"ood_codemixbench_{tgt}"):
                cm_counts[tgt] += 1

    # Additional clean Hinglish OOD from far tail (>35,000 offset) of Hinglish-Everyday-Conversations (1-8 words)
    hing_tail = [normalize_text(x) for x in open(DATA_RAW_NEXT / "hinglish_chat_short_test.txt", encoding="utf-8") if x.strip()]
    rng.shuffle(hing_tail)
    hi_short_c = 0
    for t in hing_tail:
        if not is_english_contaminated(t, 0.45):
            if hi_short_c < 300:
                if add_short(t, "hi", "romanized", "ood_hinglish_chat_short"):
                    hi_short_c += 1
                    if len(t.split()) >= 3:
                        add_ood(t, "hi", "romanized", "ood_hinglish_chat")

    # 7. Native Maithili OOD from held-out tail [55000:57000] of Maithili_Sentiment_8K (Apache-2.0)
    mai_sent = load_jsonl(DATA_RAW_NEXT / "mai_sentiment_8k.jsonl")
    for r in mai_sent[55000:56500]:
        add_ood(r["text"], "mai", "native", "ood_mai_sentiment_native")

    # 8. Add held-out short messages from original v1 test.jsonl (zero leakage into train_next!)
    for r in v1_test_rows:
        if 1 <= len(r["text"].split()) <= 4:
            if r["lang"] == "mai" and r["script_type"] == "romanized" and is_english_contaminated(r["text"], 0.20):
                continue
            add_short(r["text"], r["lang"], r["script_type"], f"v1_test_{r['source']}")

    # Collect protected fingerprints so ZERO train_next examples ever match OOD or Short or v1 test/dev!
    protected: Set[str] = set()
    for rows in (strict_ood, short_test, v1_test_rows):
        for r in rows:
            protected.add(text_fingerprint(r["text"]))
    for r in load_jsonl(DATA_PROC / "dev.jsonl"):
        protected.add(text_fingerprint(r["text"]))
    for r in load_jsonl(DATA_PROC / "test_ood_native.jsonl"):
        protected.add(text_fingerprint(r["text"]))
    for r in load_jsonl(DATA_PROC / "test_codemix.jsonl"):
        protected.add(text_fingerprint(r["text"]))

    print(f"[next-splits] strict_ood={len(strict_ood):,} | short_test={len(short_test):,} | protected_fps={len(protected):,}")
    return strict_ood, short_test, protected


def main() -> None:
    rng = random.Random(2026)
    cm_tr, cm_dv, cm_te, cm_protected = build_codemix_span_splits(rng)
    strict_ood, short_test, protected = build_strict_ood_and_protected(rng, cm_te)
    protected |= cm_protected

    # Also protect underlying native/roman Bhasha dev+test sentences
    z = zipfile.ZipFile(DATA_RAW / "bhasha" / "bhasha-abhijnaanam.zip")
    bhasha_raw = json.load(z.open("bhasha-abhijnaanam.json"))["data"]
    bhasha_nat_to_rom = {}
    for row in bhasha_raw:
        nat = normalize_text(row.get("native sentence") or "")
        rom = normalize_text(row.get("romanized sentence") or "")
        if nat and rom:
            fp_n = text_fingerprint(nat)
            fp_r = text_fingerprint(rom)
            if fp_n in protected or fp_r in protected:
                protected.add(fp_n)
                protected.add(fp_r)

    # Also protect Ayon128 test.csv English & Banglish strings
    for r in load_jsonl(DATA_RAW_NEXT / "ood_ayon_banglish_en.jsonl"):
        protected.add(text_fingerprint(r["bn"]))
        protected.add(text_fingerprint(r["en"]))

    # Also build CLEAN Bhasha test split (v1 test.jsonl with confirmed English-labeled Maithili rows removed for honest diagnostic)
    v1_test_rows = load_jsonl(DATA_PROC / "test.jsonl")
    clean_bhasha_test = []
    mai_dropped = 0
    for r in v1_test_rows:
        if r["lang"] == "mai" and r["script_type"] == "romanized" and is_english_contaminated(r["text"], 0.20):
            mai_dropped += 1
            continue
        clean_bhasha_test.append(r)
    print(f"[next-splits] test_bhasha_clean: {len(clean_bhasha_test):,} (dropped {mai_dropped} English-corrupted mai rows)")

    # Build CLEAN train_next.jsonl and dev_next.jsonl
    v1_train = load_jsonl(DATA_PROC / "train.jsonl")
    v1_dev = load_jsonl(DATA_PROC / "dev.jsonl")

    train_next: List[dict] = []
    dev_next: List[dict] = []
    seen_train_dev: Set[str] = set()

    def add_split_row(target: List[dict], text: str, lang: str, script_type: str, source: str, code_mixed: bool = False) -> bool:
        t = normalize_text(text)
        if not t or not is_clean_sfw(t):
            return False
        fp = text_fingerprint(t)
        if fp in protected or fp in seen_train_dev:
            return False
        seen_train_dev.add(fp)
        target.append({
            "text": t,
            "lang": lang,
            "script_type": script_type,
            "source": source,
            "code_mixed": code_mixed,
        })
        return True

    # Copy clean v1_dev (filtering corrupted mai & contaminated indiccorp kok if any)
    for r in v1_dev:
        if r["lang"] == "mai" and r["script_type"] == "romanized" and is_english_contaminated(r["text"], 0.20):
            continue
        if r["lang"] == "kok" and r["source"] == "indiccorp_dev":
            continue
        t = normalize_text(r["text"])
        fp = text_fingerprint(t)
        if fp not in seen_train_dev:
            seen_train_dev.add(fp)
            dev_next.append({**r, "text": t})

    # Copy clean v1_train EXCLUDING:
    # 1. ALL indiccorp_train / synth_aksharantar / synth_short for kok (Marathi-contaminated!)
    # 2. Old mai synth_* (which had Wiki metadata & weak translit) and English-corrupted Bhasha mai
    dropped_counts = Counter()
    for r in v1_train:
        if r["lang"] == "kok" and r["source"] != "bhasha_Manually-Collected":
            dropped_counts["kok_marathi_contam"] += 1
            continue
        if r["lang"] == "mai" and r["script_type"] == "romanized":
            if is_english_contaminated(r["text"], 0.20):
                dropped_counts["mai_en_corrupt"] += 1
                continue
            if r["source"] in ("synth_aksharantar", "synth_short"):
                dropped_counts["mai_old_synth"] += 1
                continue
        if r["lang"] == "mai" and r["source"] == "indiccorp_train":
            if "वार्ता | योगदान" in r["text"] or "अछि १४:" in r["text"]:
                dropped_counts["mai_wiki_meta"] += 1
                continue
        add_split_row(train_next, r["text"], r["lang"], r["script_type"], r["source"], bool(r.get("code_mixed", False)))

    print(f"[next-splits] Carried clean train rows={len(train_next):,} | dropped noisy={dict(dropped_counts)}")

    romanizer = Romanizer(load_lexicons=True)

    # Add CLEAN Konkani native + synthetic Romi/casual Romanized + short snippets (from omdeep22 MIT Konkani books)
    kok_lines = [l.strip() for l in open(DATA_RAW_NEXT / "kok_books_devanagari.txt", encoding="utf-8") if l.strip()]
    rng.shuffle(kok_lines)
    # Reserve first 400 clean Konkani Devanagari lines for dev_next
    for ln in kok_lines[:400]:
        add_split_row(dev_next, ln, "kok", "native", "kok_books_dev")
    kok_nat_c, kok_rom_c = 0, 0
    for idx, ln in enumerate(kok_lines[400:]):
        if kok_nat_c < 6000 and add_split_row(train_next, ln, "kok", "native", "kok_books_mit"):
            kok_nat_c += 1
        if kok_rom_c < 7500:
            rom, cm = romanizer.romanize_sentence(ln, "kok", rng, informal_prob=0.35, codemix_prob=0.10)
            if rom and is_clean_text(rom, 6, 320):
                if add_split_row(train_next, rom, "kok", "romanized", "synth_kok_books", cm):
                    kok_rom_c += 1
                    ws = rom.split()
                    if len(ws) >= 4 and idx % 2 == 0:
                        k = rng.randint(1, min(4, len(ws)))
                        st = rng.randint(0, len(ws) - k)
                        snip = " ".join(ws[st : st + k])
                        if len(snip) >= 3:
                            add_split_row(train_next, snip, "kok", "romanized", "synth_kok_short", cm)

    # Add CLEAN Maithili native + synthetic Romanized + short snippets (Maithili_Sentiment_8K Apache-2.0 [0:20000] + mai_instruct MIT)
    mai_sent = [r["text"] for r in load_jsonl(DATA_RAW_NEXT / "mai_sentiment_8k.jsonl")[:25000]]
    mai_inst = [l.strip() for l in open(DATA_RAW_NEXT / "mai_instruct_native.txt", encoding="utf-8") if l.strip()]
    mai_clean_pool = mai_inst + mai_sent
    rng.shuffle(mai_clean_pool)
    for ln in mai_clean_pool[:400]:
        rom_d, _ = romanizer.romanize_sentence(ln, "mai", rng, informal_prob=0.30, codemix_prob=0.05)
        if rom_d and is_clean_text(rom_d, 6, 260):
            add_split_row(dev_next, rom_d, "mai", "romanized", "mai_clean_dev")
    mai_nat_c, mai_rom_c = 0, 0
    for idx, ln in enumerate(mai_clean_pool[400:]):
        if mai_nat_c < 6000 and add_split_row(train_next, ln, "mai", "native", "mai_clean_mit_apache"):
            mai_nat_c += 1
        if mai_rom_c < 9000:
            rom, cm = romanizer.romanize_sentence(ln, "mai", rng, informal_prob=0.35, codemix_prob=0.10)
            if rom and is_clean_text(rom, 6, 320):
                if add_split_row(train_next, rom, "mai", "romanized", "synth_mai_clean", cm):
                    mai_rom_c += 1
                    ws = rom.split()
                    if len(ws) >= 4 and idx % 2 == 0:
                        k = rng.randint(1, min(4, len(ws)))
                        st = rng.randint(0, len(ws) - k)
                        snip = " ".join(ws[st : st + k])
                        if len(snip) >= 3:
                            add_split_row(train_next, snip, "mai", "romanized", "synth_mai_short", cm)

    print(f"[next-splits] Added clean kok(nat={kok_nat_c}, rom={kok_rom_c}) & mai(nat={mai_nat_c}, rom={mai_rom_c})")

    # Add real natural Hinglish chat, Tanglish social, and Banglish chat/pairs -> train_next
    for fn, lang, src_name, cap in [
        ("hinglish_chat_train.txt", "hi", "hinglish_chat_mit", 9000),
        ("tanglish_train.txt", "ta", "tanglish_corpus_ccby", 9000),
        ("banglish_train.txt", "bn", "banglish_pairs_mit_ccby", 9500),
    ]:
        lines = [normalize_text(x) for x in open(DATA_RAW_NEXT / fn, encoding="utf-8") if x.strip()]
        rng.shuffle(lines)
        added = 0
        for t in lines[:cap]:
            if not is_english_contaminated(t, 0.45):
                cm = is_english_contaminated(t, 0.15)
                if add_split_row(train_next, t, lang, "romanized", src_name, code_mixed=cm):
                    added += 1
        print(f"[next-splits] Added {src_name} ({lang}): {added:,}")

    # Enrich conversational & office English from cached permissive MIT/Apache-2.0 datasets (never Ayon128 test!)
    en_conv_added = 0
    try:
        import os, csv as _csv
        os.environ.setdefault("HF_HOME", r"D:\DevCache\hf")
        from huggingface_hub import hf_hub_download
        p_hing = hf_hub_download("findnitai/english-to-hinglish", "hinglish_upload_v1.json", repo_type="dataset")
        with open(p_hing, encoding="utf-8") as f:
            for idx, ln in enumerate(f):
                if idx < 10000:
                    continue  # leave initial block cleanly untouched
                if en_conv_added >= 5500:
                    break
                try:
                    en_t = normalize_text(json.loads(ln).get("translation", {}).get("en", ""))
                except Exception:
                    continue
                if 6 <= len(en_t) <= 220 and analyze_scripts(en_t)["dominant_script"] == "Latin":
                    if add_split_row(train_next, en_t, "en", "english", "conv_en_apache"):
                        en_conv_added += 1
        p_ayon_tr = hf_hub_download("Ayon128/Banglish-English", "train.csv", repo_type="dataset")
        with open(p_ayon_tr, encoding="utf-8", errors="replace") as f:
            for row in _csv.DictReader(f):
                if en_conv_added >= 8500:
                    break
                en_t = normalize_text(row.get("English", ""))
                if 6 <= len(en_t) <= 240 and analyze_scripts(en_t)["dominant_script"] == "Latin":
                    if add_split_row(train_next, en_t, "en", "english", "conv_en_mit"):
                        en_conv_added += 1
    except Exception as e:
        print(f"[next-splits] conv_en skip: {e}")
    print(f"[next-splits] Added conversational English: {en_conv_added:,}")

    # Enrich 1-4 word short snippets across ALL remaining Tier-1 & Tier-2 Romanized languages + English
    by_lang_rom = defaultdict(list)
    for r in train_next:
        if r["script_type"] in ("romanized", "english") and len(r["text"].split()) >= 5:
            by_lang_rom[r["lang"]].append(r["text"])
    short_added = Counter()
    for lc, texts in by_lang_rom.items():
        rng.shuffle(texts)
        target_cap = 1800 if lc in ("hi", "ta", "bn", "te", "mr", "ur", "en") else 900
        for txt in texts:
            if short_added[lc] >= target_cap:
                break
            ws = txt.split()
            k = rng.randint(1, min(4, len(ws)))
            st = rng.randint(0, len(ws) - k)
            snip = " ".join(ws[st : st + k])
            if len(snip) >= 3 and sum(c.isalpha() for c in snip) >= 3:
                sc_type = "english" if lc == "en" else "romanized"
                if add_split_row(train_next, snip, lc, sc_type, "short_window_aug"):
                    short_added[lc] += 1

    # Add realistic Indic+English synthetic sentence-level code-mixed training sentences across Tier-1 languages (avoiding en takeover!)
    en_clauses = [r["text"] for r in train_next if r["lang"] == "en" and 2 <= len(r["text"].split()) <= 5]
    cm_aug_added = Counter()
    if en_clauses:
        for lc in ("bn", "hi", "kn", "ml", "mr", "gu", "pa", "ta", "te", "ur", "ne"):
            pool = [r["text"] for r in train_next if r["lang"] == lc and r["script_type"] == "romanized" and 4 <= len(r["text"].split()) <= 14]
            rng.shuffle(pool)
            for txt in pool[:1400]:
                en_snip = rng.choice(en_clauses)
                ws = txt.split()
                mode = rng.random()
                if mode < 0.35:
                    mixed = f"{en_snip} {txt}"
                elif mode < 0.70:
                    mixed = f"{txt} {en_snip}"
                else:
                    mid = len(ws) // 2
                    mixed = " ".join(ws[:mid] + en_snip.split()[:3] + ws[mid:])
                if add_split_row(train_next, mixed, lc, "romanized", "synth_codemix_matrix", code_mixed=True):
                    cm_aug_added[lc] += 1
                    # Also emit word-span labels into cm_tr for multi-language coverage!
                    toks, tags = [], []
                    if mode < 0.35:
                        for w in en_snip.split():
                            toks.append(w); tags.append("en")
                        for w in ws:
                            toks.append(w); tags.append(lc)
                    elif mode < 0.70:
                        for w in ws:
                            toks.append(w); tags.append(lc)
                        for w in en_snip.split():
                            toks.append(w); tags.append("en")
                    else:
                        for w in ws[:mid]:
                            toks.append(w); tags.append(lc)
                        for w in en_snip.split()[:3]:
                            toks.append(w); tags.append("en")
                        for w in ws[mid:]:
                            toks.append(w); tags.append(lc)
                    cm_tr.append({"pair": f"{lc}-en", "matrix": lc, "tokens": toks, "tags": tags, "text": normalize_text(mixed), "source": "synth_codemix_span"})
    print(f"[next-splits] CodeMix matrix aug added: {sum(cm_aug_added.values()):,}")

    # Write all outputs cleanly under data/next/
    def write_jsonl(name: str, rows: List[dict]) -> None:
        p = DATA_NEXT / name
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[next-splits] Wrote {p.name}: {len(rows):,} rows")

    write_jsonl("train_next.jsonl", train_next)
    write_jsonl("dev_next.jsonl", dev_next)
    write_jsonl("test_bhasha_clean.jsonl", clean_bhasha_test)
    write_jsonl("test_strict_ood.jsonl", strict_ood)
    write_jsonl("test_short_messages.jsonl", short_test)
    write_jsonl("cm_span_train.jsonl", cm_tr)
    write_jsonl("cm_span_dev.jsonl", cm_dv)
    write_jsonl("cm_span_test.jsonl", cm_te)

    # Verify ZERO fingerprint leakage between train_next and ALL test sets!
    tr_fps = {text_fingerprint(r["text"]) for r in train_next}
    leak_report = {}
    for name, rows in [
        ("v1_test", v1_test_rows),
        ("test_strict_ood", strict_ood),
        ("test_short_messages", short_test),
        ("v1_codemix", load_jsonl(DATA_PROC / "test_codemix.jsonl")),
        ("cm_span_test", cm_te),
    ]:
        ov = sum(1 for r in rows if text_fingerprint(r["text"]) in tr_fps)
        leak_report[name] = ov
    print("[next-splits] LEAKAGE CHECK (must all be 0):", leak_report)
    assert all(v == 0 for v in leak_report.values()), f"Leakage detected: {leak_report}"

    stats = {
        "train_next": len(train_next),
        "dev_next": len(dev_next),
        "test_bhasha_clean": len(clean_bhasha_test),
        "test_strict_ood": len(strict_ood),
        "test_short_messages": len(short_test),
        "cm_span_train": len(cm_tr),
        "cm_span_dev": len(cm_dv),
        "cm_span_test": len(cm_te),
        "strict_ood_by_lang": dict(Counter(r["lang"] for r in strict_ood)),
        "short_test_by_lang": dict(Counter(r["lang"] for r in short_test)),
        "leak_report": leak_report,
    }
    (DATA_NEXT / "next_split_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
