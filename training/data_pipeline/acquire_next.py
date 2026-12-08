"""Acquire clean, permissive additional corpora & OOD evaluation datasets for Lipi Next.

All datasets strictly verified permissive (CC0-1.0, MIT, Apache-2.0, CC-BY-4.0) and cached under D:\\DevCache\\hf and D:\\lipi\\data\\raw_next\\.
"""

from __future__ import annotations

import ast
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("HF_HOME", r"D:\DevCache\hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import httpx
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.languages import analyze_scripts, normalize_text

OUT_DIR = ROOT / "data" / "raw_next"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def stream_hf_lines(url: str, max_lines: int) -> List[str]:
    lines: List[str] = []
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        for ln in r.iter_lines():
            if ln:
                lines.append(ln)
                if len(lines) >= max_lines:
                    break
    return lines


def acquire_konkani() -> None:
    # 1. Clean Devanagari Konkani books (MIT) -> Training only
    kok_train_out = OUT_DIR / "kok_books_devanagari.txt"
    if not kok_train_out.exists():
        url = "https://huggingface.co/datasets/omdeep22/Konkani_books_corpus-v2/resolve/main/konkani_book_corpus.txt"
        raw_lines = stream_hf_lines(url, max_lines=35000)
        mr_bad = {"आहे", "आहेत", "नाही", "झाली", "झाले", "केले", "केली", "म्हणून", "माहितीसाठी", "त्यामुळे", "यांनी", "केलेल्या", "असलेल्या"}
        kept = []
        seen = set()
        for ln in raw_lines:
            t = normalize_text(ln)
            if t.startswith("--- SOURCE:") or len(t) < 15 or len(t) > 320:
                continue
            sc = analyze_scripts(t)
            if sc["dominant_script"] != "Devanagari" or sc["dominant_ratio"] < 0.85:
                continue
            ws = set(t.split())
            # Reject if line looks Marathi
            if ws & mr_bad:
                continue
            if t not in seen:
                seen.add(t)
                kept.append(t)
                if len(kept) >= 12000:
                    break
        kok_train_out.write_text("\n".join(kept) + "\n", encoding="utf-8")
        print(f"[next-data] kok_books_devanagari: {len(kept):,} lines")

    # 2. konkani/konkani-bench (MIT) -> STRICT OOD TEST ONLY (never in train)
    kok_ood_out = OUT_DIR / "ood_konkani_bench.jsonl"
    if not kok_ood_out.exists():
        p = hf_hub_download("konkani/konkani-bench", "benchmark.jsonl", repo_type="dataset")
        rows = []
        with open(p, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    obj = json.loads(ln)
                    rows.append({
                        "roman": normalize_text(obj.get("roman", "")),
                        "devanagari": normalize_text(obj.get("devanagri", obj.get("devanagari", ""))),
                    })
        with open(kok_ood_out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[next-data] ood_konkani_bench: {len(rows):,} pairs")


def acquire_maithili() -> None:
    # 1. Bansal123/maithili-instruction-tuning (MIT) -> clean conversational Maithili Devanagari
    mai_inst_out = OUT_DIR / "mai_instruct_native.txt"
    if not mai_inst_out.exists():
        from huggingface_hub import HfApi
        api = HfApi()
        info = api.dataset_info("Bansal123/maithili-instruction-tuning")
        jsonl_files = [s.rfilename for s in (info.siblings or []) if s.rfilename.endswith(".jsonl")]
        lines = []
        seen = set()
        for fn in jsonl_files[:35]:
            p = hf_hub_download("Bansal123/maithili-instruction-tuning", fn, repo_type="dataset")
            with open(p, encoding="utf-8", errors="replace") as f:
                for raw in f:
                    if not raw.strip():
                        continue
                    try:
                        obj = json.loads(raw)
                    except Exception:
                        continue
                    txt = obj.get("text", "")
                    # Extract model response only (user side often has Hindi!)
                    if "<start_of_turn>model\n" in txt:
                        resp = txt.split("<start_of_turn>model\n", 1)[1].split("<end_of_turn>", 1)[0]
                    else:
                        resp = obj.get("output", obj.get("maithili", ""))
                    resp = normalize_text(resp)
                    # Split into clean sentences and drop meta-commentary starting with "मैथिलीमे '"
                    for seg in re.split(r"[।\n]+", resp):
                        seg = normalize_text(seg)
                        if len(seg) < 8 or len(seg) > 250 or "मैथिलीमे '" in seg or "मैथिली में '" in seg:
                            continue
                        sc = analyze_scripts(seg)
                        if sc["dominant_script"] == "Devanagari" and sc["dominant_ratio"] >= 0.85 and seg not in seen:
                            seen.add(seg)
                            lines.append(seg)
        mai_inst_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[next-data] mai_instruct_native: {len(lines):,} lines")

    # 2. abhiprd2000/Maithili_Sentiment_8K (Apache-2.0) -> clean Devanagari sentences (80% train / 20% OOD native test)
    mai_sent_out = OUT_DIR / "mai_sentiment_8k.jsonl"
    if not mai_sent_out.exists():
        p = hf_hub_download("abhiprd2000/Maithili_Sentiment_8K", "data.csv", repo_type="dataset")
        seen = set()
        kept = []
        with open(p, encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                t = normalize_text(row.get("text", ""))
                if 10 <= len(t) <= 300 and t not in seen:
                    sc = analyze_scripts(t)
                    if sc["dominant_script"] == "Devanagari" and sc["dominant_ratio"] >= 0.85:
                        seen.add(t)
                        kept.append({"text": t, "en": normalize_text(row.get("english_translation", ""))})
        with open(mai_sent_out, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[next-data] mai_sentiment_8k: {len(kept):,} clean sentences")


def acquire_conversational_and_ood() -> None:
    # 1. Hinglish Everyday Conversations (MIT) -> first 10k for train, offset 40k..45k for short-text OOD test
    hing_tr = OUT_DIR / "hinglish_chat_train.txt"
    hing_te = OUT_DIR / "hinglish_chat_short_test.txt"
    if not hing_tr.exists():
        url = "https://huggingface.co/datasets/Abhishekcr448/Hinglish-Everyday-Conversations-1M/resolve/main/hinglish_conversations.csv"
        raw = stream_hf_lines(url, max_lines=50000)
        reader = csv.reader(raw[1:])
        rows = []
        seen = set()
        for cols in reader:
            for col in cols[:2]:
                t = normalize_text(col)
                if 3 <= len(t) <= 220 and t.lower() not in seen:
                    sc = analyze_scripts(t)
                    if sc["dominant_script"] == "Latin" and sc["total_alpha"] >= 3:
                        seen.add(t.lower())
                        rows.append(t)
        hing_tr.write_text("\n".join(rows[:10000]) + "\n", encoding="utf-8")
        # Far-offset tail strictly reserved for test (disjoint by index AND exact dedup in split builder)
        tail = [r for r in rows[35000:] if 1 <= len(r.split()) <= 5][:1500]
        hing_te.write_text("\n".join(tail) + "\n", encoding="utf-8")
        print(f"[next-data] hinglish_chat: train={min(10000, len(rows)):,}, short_test={len(tail):,}")

    # 2. vishnu-n/Tanglish-Corpus-185k (CC-BY-4.0) -> 10k train, far tail for test
    ta_tr = OUT_DIR / "tanglish_train.txt"
    ta_te = OUT_DIR / "tanglish_short_test.txt"
    if not ta_tr.exists():
        p = hf_hub_download("vishnu-n/Tanglish-Corpus-185k", "tanglish_corpus.jsonl", repo_type="dataset")
        rows = []
        seen = set()
        with open(p, encoding="utf-8", errors="replace") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                t = normalize_text(obj.get("text", ""))
                if 6 <= len(t) <= 260 and t.lower() not in seen:
                    sc = analyze_scripts(t)
                    if sc["dominant_script"] == "Latin" and sc["dominant_ratio"] >= 0.90:
                        seen.add(t.lower())
                        rows.append(t)
        ta_tr.write_text("\n".join(rows[:10000]) + "\n", encoding="utf-8")
        short_tail = [r for r in rows[80000:] if 2 <= len(r.split()) <= 6][:1200]
        ta_te.write_text("\n".join(short_tail) + "\n", encoding="utf-8")
        print(f"[next-data] tanglish_corpus: train={min(10000, len(rows)):,}, short_test={len(short_tail):,}")

    # 3. Banglish training (istiaqfuad CC-BY-4.0 streamed + Ayon128 MIT train.csv)
    bn_tr = OUT_DIR / "banglish_train.txt"
    if not bn_tr.exists():
        kept = []
        seen = set()
        u_ist = "https://huggingface.co/datasets/istiaqfuad/bangla-english-banglish-pairs/resolve/main/banglish_pairs_filtered.jsonl"
        for ln in stream_hf_lines(u_ist, max_lines=10000):
            try:
                obj = json.loads(ln)
                t = normalize_text(obj.get("positive", ""))
                if 4 <= len(t) <= 220 and t.lower() not in seen:
                    seen.add(t.lower())
                    kept.append(t)
            except Exception:
                continue
        p_ayon_tr = hf_hub_download("Ayon128/Banglish-English", "train.csv", repo_type="dataset")
        with open(p_ayon_tr, encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                t = normalize_text(row.get("Banglish", ""))
                if 4 <= len(t) <= 260 and t.lower() not in seen:
                    seen.add(t.lower())
                    kept.append(t)
        bn_tr.write_text("\n".join(kept) + "\n", encoding="utf-8")
        print(f"[next-data] banglish_train: {len(kept):,} lines")

    # 4. STRICT OOD EXTERNAL TEST SOURCES (0% used in training!)
    # 4a. Ayon128 test.csv (MIT) -> Banglish OOD + English OOD
    ood_ayon = OUT_DIR / "ood_ayon_banglish_en.jsonl"
    if not ood_ayon.exists():
        p = hf_hub_download("Ayon128/Banglish-English", "test.csv", repo_type="dataset")
        rows = []
        with open(p, encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for r in reader:
                bn_t = normalize_text(r.get("Banglish", ""))
                en_t = normalize_text(r.get("English", ""))
                if bn_t and en_t:
                    rows.append({"bn": bn_t, "en": en_t})
        with open(ood_ayon, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[next-data] ood_ayon_banglish_en: {len(rows):,} pairs")

    # 4b. sifat-febo/banglish_bench (Apache-2.0) -> Casual Short Banglish OOD
    ood_bb = OUT_DIR / "ood_banglish_bench.jsonl"
    if not ood_bb.exists():
        p1 = hf_hub_download("sifat-febo/banglish_bench", "banglishbench.jsonl", repo_type="dataset")
        p2 = hf_hub_download("sifat-febo/banglish_bench", "data/casual.json", repo_type="dataset")
        rows = []
        seen = set()
        with open(p1, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    obj = json.loads(ln)
                    t = normalize_text(obj.get("prompt", ""))
                    if t and t.lower() not in seen:
                        seen.add(t.lower())
                        rows.append({"text": t, "category": obj.get("category", "bench")})
        for obj in json.loads(Path(p2).read_text(encoding="utf-8")):
            t = normalize_text(obj.get("prompt", ""))
            if t and t.lower() not in seen:
                seen.add(t.lower())
                rows.append({"text": t, "category": "casual"})
        with open(ood_bb, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[next-data] ood_banglish_bench: {len(rows):,} items")

    # 4c. zaltahir/roman-urdu-parl-clean/validation.jsonl (Apache-2.0) -> Roman Urdu OOD
    ood_ur = OUT_DIR / "ood_roman_urdu_parl.txt"
    if not ood_ur.exists():
        p = hf_hub_download("zaltahir/roman-urdu-parl-clean", "validation.jsonl", repo_type="dataset")
        rows = []
        with open(p, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    t = normalize_text(json.loads(ln).get("roman", ""))
                    if len(t) >= 6:
                        rows.append(t)
        ood_ur.write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"[next-data] ood_roman_urdu_parl: {len(rows):,} lines")

    # 4d. vishnu-n/TanglishSTS (CC-BY-4.0) -> Tanglish OOD
    ood_ta = OUT_DIR / "ood_tanglish_sts.txt"
    if not ood_ta.exists():
        p = hf_hub_download("vishnu-n/TanglishSTS", "tanglish_sts.jsonl", repo_type="dataset")
        rows = []
        seen = set()
        with open(p, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    obj = json.loads(ln)
                    for k in ("sentence1", "sentence2"):
                        t = normalize_text(obj.get(k, ""))
                        if t and t.lower() not in seen:
                            seen.add(t.lower())
                            rows.append(t)
        ood_ta.write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"[next-data] ood_tanglish_sts: {len(rows):,} lines")

    # 4e. Telugu GPTeacher Romanized (MIT) -> Telugu OOD (stream first 1,000 rows only)
    ood_te = OUT_DIR / "ood_telugu_gpteacher.txt"
    if not ood_te.exists():
        url = "https://huggingface.co/datasets/Telugu-LLM-Labs/telugu_teknium_GPTeacher_general_instruct_filtered_romanized/resolve/main/gpteacher_cleaned_filtered_telugu_romanized.csv"
        raw = stream_hf_lines(url, max_lines=1500)
        reader = csv.DictReader(raw)
        rows = []
        seen = set()
        for row in reader:
            t = normalize_text(row.get("telugu_transliterated_instruction", ""))
            if 10 <= len(t) <= 260 and t.lower() not in seen:
                sc = analyze_scripts(t)
                if sc["dominant_script"] == "Latin":
                    seen.add(t.lower())
                    rows.append(t)
                    if len(rows) >= 600:
                        break
        ood_te.write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"[next-data] ood_telugu_gpteacher: {len(rows):,} lines")

    # 4f. sk-community/romanized_hindi (MIT, crowd_transliterations.csv) -> Hindi OOD
    ood_hi = OUT_DIR / "ood_hindi_crowd.txt"
    if not ood_hi.exists():
        p = hf_hub_download("sk-community/romanized_hindi", "others/crowd_transliterations.csv", repo_type="dataset")
        rows = []
        with open(p, encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            hdr = next(reader, None)
            for cols in reader:
                if len(cols) >= 2:
                    t = normalize_text(cols[-1])
                    if len(t) >= 8:
                        rows.append(t)
        ood_hi.write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"[next-data] ood_hindi_crowd: {len(rows):,} lines (header={hdr})")

    # 4g. dipeshch71/nepaliflow (MIT) -> Nepali OOD (prompt/completion pairs)
    ood_ne = OUT_DIR / "ood_nepali_flow.txt"
    if not ood_ne.exists():
        p = hf_hub_download("dipeshch71/nepaliflow-romanized-nepali-to-devanagari-dataset", "nepaliflow_instruction_v1.csv", repo_type="dataset")
        rows = []
        seen = set()
        with open(p, encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for r in reader:
                pr = r.get("prompt", "")
                if "\n\n" in pr:
                    cand = normalize_text(pr.split("\n\n", 1)[1])
                elif ":" in pr:
                    cand = normalize_text(pr.split(":", 1)[1])
                else:
                    cand = ""
                if 10 <= len(cand) <= 220 and cand.lower() not in seen:
                    sc = analyze_scripts(cand)
                    if sc["dominant_script"] == "Latin" and len(cand.split()) >= 3:
                        seen.add(cand.lower())
                        rows.append(cand)
                        if len(rows) >= 600:
                            break
        ood_ne.write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"[next-data] ood_nepali_flow: {len(rows):,} lines")


def acquire_codemix_bench() -> None:
    # CodeMixBench/CodeMixBench (Apache-2.0) -> Token/Span LID for hi-en, mr-en, ne-en + mmlu_tameng / mmlu_beneng
    cm_out = OUT_DIR / "codemix_bench_spans.jsonl"
    if cm_out.exists():
        return
    rows = []
    # 1. lid_hineng.csv
    p_hi = hf_hub_download("CodeMixBench/CodeMixBench", "lid/lid_hineng.csv", repo_type="dataset")
    with open(p_hi, encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            toks = ast.literal_eval(r["tokens"])
            ans = ast.literal_eval(r["answer"])
            if len(toks) == len(ans) and len(toks) >= 2:
                mapped = ["hi" if a == "lang2" else "en" if a == "lang1" else "mixed" if a == "mixed" else "other" for a in ans]
                rows.append({"pair": "hi-en", "matrix": "hi", "tokens": toks, "tags": mapped, "text": normalize_text(r["sentence"]), "source": "codemixbench_hineng"})

    # 2. lid_mareng.csv
    p_mr = hf_hub_download("CodeMixBench/CodeMixBench", "lid/lid_mareng.csv", repo_type="dataset")
    with open(p_mr, encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            toks = ast.literal_eval(r["tokens"])
            ans = ast.literal_eval(r["answer"])
            if len(toks) == len(ans) and len(toks) >= 2:
                mapped = ["mr" if a == "MAR" else "en" if a == "ENG" else "other" for a in ans]
                rows.append({"pair": "mr-en", "matrix": "mr", "tokens": toks, "tags": mapped, "text": normalize_text(r["sentence"]), "source": "codemixbench_mareng"})

    # 3. lid_nepeng.csv
    p_ne = hf_hub_download("CodeMixBench/CodeMixBench", "lid/lid_nepeng.csv", repo_type="dataset")
    with open(p_ne, encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            toks = ast.literal_eval(r["tokens"])
            ans = ast.literal_eval(r["answer"])
            if len(toks) == len(ans) and len(toks) >= 2:
                mapped = ["ne" if a == "lang2" else "en" if a == "lang1" else "mixed" if a == "mixed" else "other" for a in ans]
                rows.append({"pair": "ne-en", "matrix": "ne", "tokens": toks, "tags": mapped, "text": normalize_text(r["sentence"]), "source": "codemixbench_nepeng"})

    with open(cm_out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[next-data] codemix_bench_spans: {len(rows):,} annotated sentences")


def main() -> None:
    acquire_konkani()
    acquire_maithili()
    acquire_conversational_and_ood()
    acquire_codemix_bench()
    print("[next-data] Acquisition complete!")


if __name__ == "__main__":
    main()
