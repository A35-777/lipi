"""Generate Product Hunt thumbnail (240x240) and 4 gallery images (1270x760) from verified benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "launch_assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def load_fonts():
    try:
        return {
            "h1": ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 52),
            "h2": ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 34),
            "body": ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 26),
            "small": ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 20),
            "mono": ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 22),
            "logo": ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 92),
        }
    except Exception:
        d = ImageFont.load_default()
        return {k: d for k in ("h1", "h2", "body", "small", "mono", "logo")}


def make_thumbnail(fonts) -> None:
    img = Image.new("RGB", (240, 240), "#0B0D12")
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([16, 16, 224, 224], radius=44, fill="#F97316")
    draw.text((62, 58), "Li", fill="#FFFFFF", font=fonts["logo"])
    img.save(ASSETS / "thumbnail_240x240.png", "PNG")


def base_slide(title: str, subtitle: str, fonts):
    img = Image.new("RGB", (1270, 760), "#0B0D12")
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([48, 44, 108, 104], radius=14, fill="#F97316")
    draw.text((62, 54), "Li", fill="#FFFFFF", font=fonts["h2"])
    draw.text((128, 54), "Lipi v1.0.0  ·  Open-Source Romanized Indic LID", fill="#9AA4B5", font=fonts["body"])
    draw.text((48, 134), title, fill="#FFFFFF", font=fonts["h1"])
    draw.text((48, 202), subtitle, fill="#9AA4B5", font=fonts["body"])
    return img, draw


def main() -> None:
    res_path = ROOT / "benchmarks" / "results.json"
    if not res_path.exists():
        raise FileNotFoundError("Run scripts/reproduce_benchmark.py before generating launch assets.")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    subs = res["lipi_subsets"]
    lat = res["latency"]
    comp = res.get("competitors", {})
    fonts = load_fonts()

    make_thumbnail(fonts)

    # Gallery 1: Hero & Real-World Romanized Examples
    img1, d1 = base_slide(
        "Understand India's Languages in Any Script",
        "Hinglish, Tanglish, Banglish, Tenglish, Roman Urdu & 22+ Indian languages — 100% offline.",
        fonts,
    )
    examples = [
        ('"kal school mein bahut maza aaya"', "Hindi (hi) · Romanized", "#F97316"),
        ('"naan school ku poren"', "Tamil (ta) · Romanized", "#6366F1"),
        ('"ami aaj college jabo na"', "Bengali (bn) · Romanized", "#22C55E"),
        ('"आज का meeting बहुत important है"', "Hindi (hi) · Mixed Script · Code-Mixed", "#EAB308"),
    ]
    y = 280
    for inp, out, col in examples:
        d1.rounded_rectangle([48, y, 1222, y + 92], radius=14, fill="#161B27", outline="#262D3D", width=2)
        d1.text((76, y + 28), inp, fill="#F3F5F8", font=fonts["mono"])
        d1.rounded_rectangle([760, y + 20, 1196, y + 72], radius=10, fill="#0E1118", outline=col, width=2)
        d1.text((780, y + 32), out, fill=col, font=fonts["small"])
        y += 110
    img1.save(ASSETS / "gallery_1_hero.png", "PNG")

    # Gallery 2: Measured Benchmarks & Size Comparison
    img2, d2 = base_slide(
        "Accuracy Without Gigantic Models",
        "Evaluated on leak-free held-out splits vs IndicLID, GlotLID & fastText.",
        fonts,
    )
    kpis = [
        (f"{subs['romanized_plus_en']['core12_accuracy']*100:.2f}%", "Core-12 Romanized + En Acc"),
        (f"{subs['native_bhasha']['accuracy']*100:.2f}%", "Native Script Acc"),
        (f"{lat['weights_compressed_mb']} MB", "Compressed Bundle (int8+gz)"),
        (f"{lat['single_avg_ms']:.2f} ms", "Single-Sentence CPU Latency"),
    ]
    x = 48
    for val, lbl in kpis:
        d2.rounded_rectangle([x, 270, x + 276, 405], radius=14, fill="#161B27", outline="#262D3D", width=2)
        d2.text((x + 22, 294), val, fill="#F97316", font=fonts["h1"])
        d2.text((x + 22, 360), lbl, fill="#9AA4B5", font=fonts["small"])
        x += 296

    # Bar comparison for model sizes & romanized accuracy
    d2.rounded_rectangle([48, 435, 1222, 705], radius=14, fill="#161B27", outline="#262D3D", width=2)
    d2.text((76, 456), "Reproduced Test Comparison (Romanized + English)", fill="#FFFFFF", font=fonts["h2"])
    comp_rows = [
        ("Lipi v1.0.0 (Ours)", lat["weights_compressed_mb"], subs["romanized_plus_en"]["core12_accuracy"], "#F97316"),
    ]
    if "fastText_baseline_latn" in comp:
        ft = comp["fastText_baseline_latn"]
        comp_rows.append(("fastText Baseline", ft["model_size_mb"], ft["test_romanized_all"]["core12_accuracy"], "#6366F1"))
    if "IndicLID_FTR" in comp:
        ftr = comp["IndicLID_FTR"]
        comp_rows.append(("IndicLID-FTR", ftr["model_size_mb"], ftr["test_romanized_all"]["core12_accuracy"], "#64748B"))
    if "GlotLID_v4_small" in comp:
        gl = comp["GlotLID_v4_small"]
        comp_rows.append(("GlotLID v4 small", gl["model_size_mb"], gl["test_romanized_all"]["core12_accuracy"], "#64748B"))

    ry = 515
    for name, sz, acc, col in comp_rows:
        d2.text((76, ry), f"{name:22s}  ({sz} MB)", fill="#E2E8F0", font=fonts["small"])
        bar_w = int(520 * acc)
        d2.rounded_rectangle([480, ry + 4, 1000, ry + 24], radius=6, fill="#0B0D12")
        d2.rounded_rectangle([480, ry + 4, 480 + bar_w, ry + 24], radius=6, fill=col)
        d2.text((1020, ry), f"{acc*100:.2f}% Core-12", fill="#FFFFFF", font=fonts["small"])
        ry += 44
    img2.save(ASSETS / "gallery_2_benchmarks.png", "PNG")

    # Gallery 3: Developer SDKs (JS & Python)
    img3, d3 = base_slide(
        "Zero-Friction Browser, Node.js & Python SDKs",
        "Bit-for-bit identical FNV-1a inference. Zero external runtime dependencies.",
        fonts,
    )
    d3.rounded_rectangle([48, 275, 615, 700], radius=14, fill="#161B27", outline="#262D3D", width=2)
    d3.text((76, 300), "JavaScript / TypeScript (npm i lipi-lid)", fill="#F97316", font=fonts["body"])
    js_code = (
        'import { Lipi } from "lipi-lid";\n\n'
        'const detector = await Lipi.load();\n'
        'const res = detector.detect(\n'
        '  "kal tum kya kar rahe ho?"\n'
        ');\n\n'
        '// { language: "hi",\n'
        '//   writingStyle: "romanized",\n'
        '//   confidence: 0.96,\n'
        '//   codeMixed: false }'
    )
    d3.text((76, 355), js_code, fill="#E2E8F0", font=fonts["mono"])

    d3.rounded_rectangle([655, 275, 1222, 700], radius=14, fill="#161B27", outline="#262D3D", width=2)
    d3.text((683, 300), "Python (pip install lipi-lid)", fill="#6366F1", font=fonts["body"])
    py_code = (
        'from lipi import Lipi\n\n'
        'detector = Lipi.load()\n'
        'res = detector.detect(\n'
        '    "naan school ku poren"\n'
        ')\n\n'
        'print(res.language, res.confidence)\n'
        '# ta 0.72\n'
        'batch = detector.detect_batch([...])'
    )
    d3.text((683, 355), py_code, fill="#E2E8F0", font=fonts["mono"])
    img3.save(ASSETS / "gallery_3_sdks.png", "PNG")

    # Gallery 4: Architecture & Privacy
    img4, d4 = base_slide(
        "Privacy-First Three-Stage Architecture",
        "Runs 100% locally in Browser or CPU. No API keys, no telemetry, no data leaves the device.",
        fonts,
    )
    stages = [
        ("Stage 1: Unicode Script Router", "NFC normalization + exact script profiling\nseparates Unique, Shared Native & Latin scripts.", "#22C55E"),
        ("Stage 2: int8 Quantized Hybrid Core", "FNV-1a SubwordMLP + FNV-1a Linear TF-IDF\nensemble (~6 MB gzipped, <1 ms inference).", "#F97316"),
        ("Stage 3: Calibration & Ambiguity Guard", "Temperature-scaled probabilities, honest\nuncertainty & close-pair ambiguity flags.", "#6366F1"),
    ]
    sy = 280
    for st_title, st_desc, col in stages:
        d4.rounded_rectangle([48, sy, 1222, sy + 125], radius=14, fill="#161B27", outline=col, width=2)
        d4.text((80, sy + 22), st_title, fill=col, font=fonts["h2"])
        d4.text((80, sy + 68), st_desc, fill="#E2E8F0", font=fonts["small"])
        sy += 145
    img4.save(ASSETS / "gallery_4_architecture.png", "PNG")
    print(f"Generated Product Hunt assets in {ASSETS}")


if __name__ == "__main__":
    main()
