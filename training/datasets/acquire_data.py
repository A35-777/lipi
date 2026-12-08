"""Acquire verified-license datasets for Lipi and stage compact extracts on D:."""

from __future__ import annotations

import csv
import json
import os
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("HF_HOME", r"D:\DevCache\hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import httpx
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training.languages import LANGUAGES, normalize_text

DATA_RAW = ROOT / "data" / "raw"
LEXICON_DIR = ROOT / "data" / "lexicons"
DATA_RAW.mkdir(parents=True, exist_ok=True)
LEXICON_DIR.mkdir(parents=True, exist_ok=True)


def acquire_bhasha() -> Path:
    out = DATA_RAW / "bhasha" / "bhasha-abhijnaanam.zip"
    if out.exists() and out.stat().st_size > 1_000_000:
        print(f"[bhasha] Already present: {out} ({out.stat().st_size:,} bytes)")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    url = "https://huggingface.co/datasets/ai4bharat/Bhasha-Abhijnaanam/resolve/main/bhasha-abhijnaanam.zip"
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
    print(f"[bhasha] Downloaded: {out}")
    return out


def acquire_indiccorp(max_indic: int = 12000, max_en: int = 45000) -> None:
    out_dir = DATA_RAW / "indiccorp"
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang in LANGUAGES:
        if not lang.indiccorp_file:
            continue
        out_path = out_dir / f"{lang.code}.txt"
        limit = max_en if lang.code == "en" else max_indic
        if out_path.exists() and out_path.stat().st_size > 10_000:
            with open(out_path, encoding="utf-8") as f:
                existing = sum(1 for _ in f)
            if existing >= min(limit, 1000):
                print(f"[indiccorp] {lang.code}: already has {existing} lines")
                continue

        url = f"https://huggingface.co/datasets/ai4bharat/IndicCorpV2/resolve/main/data/{lang.indiccorp_file}"
        lines: List[str] = []
        seen = set()
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
                r.raise_for_status()
                for raw_line in r.iter_lines():
                    line = normalize_text(raw_line)
                    if len(line) < 15 or len(line) > 400:
                        continue
                    if "http://" in line or "https://" in line:
                        continue
                    if line in seen:
                        continue
                    seen.add(line)
                    lines.append(line)
                    if len(lines) >= limit:
                        break
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            print(f"[indiccorp] {lang.code}: streamed {len(lines)} lines -> {out_path.name}")
        except Exception as e:
            print(f"[indiccorp] {lang.code} ERROR: {e}")


def acquire_glotcc() -> None:
    out_dir = DATA_RAW / "glotcc"
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang in LANGUAGES:
        if not lang.glotcc_latn:
            continue
        out_path = out_dir / f"{lang.code}_latn.jsonl"
        if out_path.exists() and out_path.stat().st_size > 500:
            print(f"[glotcc] {lang.code}: already extracted")
            continue
        fn = f"v1.0/{lang.glotcc_latn}/{lang.glotcc_latn}_0.parquet"
        try:
            p = hf_hub_download("cis-lmu/GlotCC-V1", fn, repo_type="dataset")
            table = pq.read_table(
                p,
                columns=["content", "identification-prob", "script-percentage", "quality-warnings"],
            )
            rows = table.to_pylist()
            kept = 0
            with open(out_path, "w", encoding="utf-8") as f:
                for row in rows:
                    prob = row.get("identification-prob") or 0.0
                    spct = row.get("script-percentage") or 0.0
                    content = (row.get("content") or "").strip()
                    if not content:
                        continue
                    rec = {
                        "lang": lang.code,
                        "prob": float(prob),
                        "script_pct": float(spct),
                        "warnings": row.get("quality-warnings") or [],
                        "content": content,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept += 1
            print(f"[glotcc] {lang.code}: saved {kept} docs -> {out_path.name}")
        except Exception as e:
            print(f"[glotcc] {lang.code} ERROR: {e}")


def build_aksharantar_lexicons(max_entries: int = 45000) -> None:
    """Build compact native->romanized word dictionaries from Aksharantar."""
    for lang in LANGUAGES:
        if not lang.aksharantar_code:
            continue
        out_path = LEXICON_DIR / f"{lang.code}.json"
        if out_path.exists() and out_path.stat().st_size > 1000:
            print(f"[aksharantar] {lang.code}: lexicon already built")
            continue
        zip_name = f"{lang.aksharantar_code}.zip"
        try:
            p = hf_hub_download("ai4bharat/Aksharantar", zip_name, repo_type="dataset")
            lex: Dict[str, List[str]] = defaultdict(list)
            lex_seen: Dict[str, set] = defaultdict(set)

            with zipfile.ZipFile(p) as z:
                names = [i.filename for i in z.infolist()]
                # Prioritize valid/test/manual (human-curated high quality), then train
                ordered = sorted(names, key=lambda n: (0 if "valid" in n else 1 if "test" in n else 2))
                for fn in ordered:
                    with z.open(fn) as f:
                        for raw_line in f:
                            try:
                                obj = json.loads(raw_line)
                            except Exception:
                                continue
                            nat = normalize_text(obj.get("native word", ""))
                            rom = normalize_text(obj.get("english word", "")).lower()
                            if not nat or not rom or len(rom) > 35:
                                continue
                            if not all("a" <= c <= "z" or c in "'-" for c in rom):
                                continue
                            if rom not in lex_seen[nat] and len(lex[nat]) < 4:
                                if nat in lex or len(lex) < max_entries:
                                    lex[nat].append(rom)
                                    lex_seen[nat].add(rom)
                            if len(lex) >= max_entries and "train" in fn:
                                break
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(dict(lex), f, ensure_ascii=False)
            print(f"[aksharantar] {lang.code}: {len(lex):,} native words -> {out_path.name}")
        except Exception as e:
            print(f"[aksharantar] {lang.code} ERROR: {e}")


def acquire_auxiliary() -> None:
    # 1. Conversational Hinglish (Apache-2.0)
    hing_out = DATA_RAW / "hinglish_conv.jsonl"
    if not hing_out.exists():
        p = hf_hub_download("findnitai/english-to-hinglish", "hinglish_upload_v1.json", repo_type="dataset")
        kept = 0
        with open(p, encoding="utf-8") as fin, open(hing_out, "w", encoding="utf-8") as fout:
            for line in fin:
                try:
                    obj = json.loads(line)
                    tr = obj.get("translation", {})
                    hi_ng = normalize_text(tr.get("hi_ng", ""))
                    en = normalize_text(tr.get("en", ""))
                    if hi_ng and len(hi_ng) >= 8:
                        fout.write(json.dumps({"hi_ng": hi_ng, "en": en}, ensure_ascii=False) + "\n")
                        kept += 1
                except Exception:
                    continue
        print(f"[aux] hinglish_conv: {kept:,} rows")

    # 2. Filtered Dakshina Natural CodeMixed (MIT)
    cm_dir = DATA_RAW / "codemix"
    cm_dir.mkdir(parents=True, exist_ok=True)
    for c in ["bn", "hi", "kn", "mr", "ta", "te"]:
        out = cm_dir / f"{c}.jsonl"
        if out.exists():
            continue
        p = hf_hub_download(
            "user-anto/Filtered_Dakshina_Natural_CodeMixed",
            f"data/{c}-00000-of-00001.parquet",
            repo_type="dataset",
        )
        rows = pq.read_table(p).to_pylist()
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[aux] codemix {c}: {len(rows)} rows")

    # 3. Telugu Romanized CulturaX (MIT) — extract up to 25,000 clean rows
    te_out = DATA_RAW / "telugu_rom_culturax.txt"
    if not te_out.exists():
        p = hf_hub_download(
            "Telugu-LLM-Labs/uonlp_culturaX_telugu_romanized_100k",
            "uonlp_culturaX_telugu_romanized_100k.csv",
            repo_type="dataset",
        )
        kept = []
        seen = set()
        with open(p, encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rom = normalize_text(row.get("text_romanized_azure", ""))
                if 15 <= len(rom) <= 350 and rom not in seen:
                    seen.add(rom)
                    kept.append(rom)
                    if len(kept) >= 25000:
                        break
        with open(te_out, "w", encoding="utf-8") as f:
            f.write("\n".join(kept) + "\n")
        print(f"[aux] telugu_rom_culturax: {len(kept):,} rows")


def main() -> None:
    acquire_bhasha()
    acquire_glotcc()
    acquire_indiccorp()
    build_aksharantar_lexicons()
    acquire_auxiliary()
    print("[acquire_data] All dataset acquisition tasks complete!")


if __name__ == "__main__":
    main()
