"""Generate benchmark comparison charts and Lipi Next visual assets using Pillow."""

from __future__ import annotations

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
COMP_DIR = ROOT / "benchmarks" / "comparisons"
ASSETS_DIR = ROOT / "docs" / "launch_assets"
COMP_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def get_font(size: int, bold: bool = False):
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def draw_v1_vs_next_chart() -> None:
    v1_next = json.loads((COMP_DIR / "v1_vs_next.json").read_text(encoding="utf-8"))
    v1 = v1_next["v1.0.0"]
    nxt = v1_next["lipi_next_v2.0.0"]

    W, H = 1280, 680
    img = Image.new("RGB", (W, H), "#0f172a")
    d = ImageDraw.Draw(img)
    f_title = get_font(30, True)
    f_sub = get_font(18, False)
    f_lbl = get_font(16, True)
    f_val = get_font(15, True)

    d.text((56, 36), "Lipi v1.0.0 vs. Lipi Next (v2.0.0) — Measured Benchmarks", font=f_title, fill="#f8fafc")
    d.text((56, 78), "Identical held-out evaluation splits | Zero leakage | CPU-only int8 quantized bundles (5.91 MiB vs 9.55 MiB)", font=f_sub, fill="#94a3b8")

    # Legend
    d.rounded_rectangle([920, 40, 944, 62], radius=4, fill="#475569")
    d.text((954, 39), "v1.0.0 (5.91 MiB)", font=f_sub, fill="#cbd5e1")
    d.rounded_rectangle([920, 74, 944, 96], radius=4, fill="#6366f1")
    d.text((954, 73), "Next v2.0.0 (9.55 MiB)", font=f_sub, fill="#e0e7ff")

    metrics = [
        ("Cleaned Bhasha Rom+En", v1["bhasha_clean_rom_acc"] * 100, nxt["bhasha_clean_rom_acc"] * 100),
        ("Strict Zero-Exposure OOD", v1["strict_ood_rom_acc"] * 100, nxt["strict_ood_rom_acc"] * 100),
        ("Short Messages (<=4 words)", v1["short_messages_rom_acc"] * 100, nxt["short_messages_rom_acc"] * 100),
        ("Code-Mixed (Dakshina)", v1["codemix_dakshina_acc"] * 100, nxt["codemix_dakshina_acc"] * 100),
        ("Code-Mix Span Macro-F1", v1["span_token_f1_macro"] * 100, nxt["span_token_f1_macro"] * 100),
        ("Native Bhasha Scripts", v1["native_bhasha_acc"] * 100, nxt["native_bhasha_acc"] * 100),
    ]

    top_y = 148
    row_h = 80
    bar_x0 = 330
    bar_max_w = 780

    for i, (label, a, b) in enumerate(metrics):
        y = top_y + i * row_h
        d.text((56, y + 16), label, font=f_lbl, fill="#e2e8f0")
        w1 = int(bar_max_w * (a / 100.0))
        w2 = int(bar_max_w * (b / 100.0))
        d.rounded_rectangle([bar_x0, y + 4, bar_x0 + w1, y + 28], radius=5, fill="#475569")
        d.text((bar_x0 + w1 + 10, y + 4), f"{a:.2f}%", font=f_val, fill="#94a3b8")

        d.rounded_rectangle([bar_x0, y + 34, bar_x0 + w2, y + 58], radius=5, fill="#6366f1")
        delta = b - a
        d.text((bar_x0 + w2 + 10, y + 34), f"{b:.2f}% (+{delta:.2f} pp)", font=f_val, fill="#34d399" if delta > 0 else "#f8fafc")

    out1 = COMP_DIR / "v1_vs_next_comparison.png"
    img.save(out1)
    # Also save into launch_assets gallery_2
    img.resize((1270, 760), Image.Resampling.LANCZOS).save(ASSETS_DIR / "gallery_2_benchmarks_next.png")


def draw_strict_ood_competitors_chart() -> None:
    comp_next = json.loads((COMP_DIR / "competitors_next.json").read_text(encoding="utf-8"))
    v1_next = json.loads((COMP_DIR / "v1_vs_next.json").read_text(encoding="utf-8"))

    W, H = 1270, 760
    img = Image.new("RGB", (W, H), "#0b1120")
    d = ImageDraw.Draw(img)
    f_title = get_font(32, True)
    f_sub = get_font(19, False)
    f_lbl = get_font(20, True)
    f_val = get_font(18, True)

    d.text((56, 44), "Strict Zero-Exposure External OOD Benchmark (n = 3,981)", font=f_title, fill="#f8fafc")
    d.text((56, 90), "9 unseen external datasets (0% train overlap) | Identical inputs across every model", font=f_sub, fill="#94a3b8")

    bars = [
        ("Lipi Next v2.0.0 (9.55 MiB)", v1_next["lipi_next_v2.0.0"]["strict_ood_rom_acc"] * 100, "#6366f1"),
        ("Lipi v1.0.0 (5.91 MiB)", v1_next["v1.0.0"]["strict_ood_rom_acc"] * 100, "#10b981"),
        ("fastText Baseline (287.09 MiB)", comp_next["fastText_baseline_latn"]["strict_ood_rom_all"]["accuracy"] * 100, "#64748b"),
        ("AI4Bharat IndicLID-FTR (269.35 MiB)", comp_next["IndicLID_FTR"]["strict_ood_rom_all"]["accuracy"] * 100, "#f59e0b"),
        ("GlotLID v4 small (33.71 MiB)", comp_next["GlotLID_v4_small"]["strict_ood_rom_all"]["accuracy"] * 100, "#ef4444"),
    ]

    y0 = 175
    step = 104
    x_bar = 440
    max_w = 660
    for i, (name, pct, col) in enumerate(bars):
        y = y0 + i * step
        d.text((56, y + 18), name, font=f_lbl, fill="#e2e8f0")
        bw = max(12, int(max_w * (pct / 100.0)))
        d.rounded_rectangle([x_bar, y + 8, x_bar + bw, y + 54], radius=8, fill=col)
        d.text((x_bar + bw + 14, y + 18), f"{pct:.2f}%", font=f_val, fill="#f8fafc")

    d.text((56, 700), "Lipi Next achieves +35.5 pp over IndicLID-FTR and +59.5 pp over GlotLID while staying 28x smaller than IndicLID-FTR.", font=f_sub, fill="#a5b4fc")
    img.save(COMP_DIR / "accuracy_vs_size.png")


def draw_launch_gallery_next() -> None:
    # Gallery 1: Hero & Code-Mix Spans
    W, H = 1270, 760
    img = Image.new("RGB", (W, H), "#090d16")
    d = ImageDraw.Draw(img)
    f_h1 = get_font(44, True)
    f_h2 = get_font(22, False)
    f_sub = get_font(18, False)
    f_chip = get_font(22, True)
    f_code = get_font(20, False)

    d.text((64, 58), "Lipi Next v2.0.0 — Language & Code-Mix Intelligence", font=f_h1, fill="#f8fafc")
    d.text((64, 118), "Understand Every Way India Writes · 9.55 MiB offline · ~2.8 ms CPU · MIT Open Source", font=f_h2, fill="#94a3b8")

    # Card simulating live detect_detailed UI
    d.rounded_rectangle([64, 180, 1206, 680], radius=16, fill="#111827", outline="#334155", width=2)
    d.text((100, 212), 'Input: "yaar that meeting was so boring"', font=f_code, fill="#cbd5e1")
    d.text((100, 258), "Primary: Hindi (hi) / Mixed   |   is_code_mixed: true   |   languages_detected: ['hi', 'en']", font=f_code, fill="#a5b4fc")

    # Colored span chips
    d.rounded_rectangle([100, 320, 265, 382], radius=10, fill="#312e81", outline="#6366f1", width=2)
    d.text((120, 336), "yaar  [HI]", font=f_chip, fill="#e0e7ff")
    d.rounded_rectangle([285, 320, 765, 382], radius=10, fill="#064e3b", outline="#10b981", width=2)
    d.text((308, 336), "that meeting was so boring  [EN]", font=f_chip, fill="#d1fae5")

    d.text((100, 428), 'Input 2: "Engine-ta 2 parts-e divided, depending on kothay combustion hoy."', font=f_code, fill="#cbd5e1")
    d.rounded_rectangle([100, 480, 470, 540], radius=10, fill="#1e293b", outline="#38bdf8", width=2)
    d.text((120, 496), "Primary: Bengali (bn) 96.1%", font=f_chip, fill="#bae6fd")
    d.rounded_rectangle([490, 480, 960, 540], radius=10, fill="#1e293b", outline="#34d399", width=2)
    d.text((510, 496), "Code-Mix Span F1: 96.50%", font=f_chip, fill="#a7f3d0")

    d.text((100, 595), "Strict Zero-Exposure OOD: 89.4%   ·   Dakshina Code-Mix: 95.4%   ·   Native Scripts: 99.3%", font=f_h2, fill="#94a3b8")
    img.save(ASSETS_DIR / "gallery_1_hero_next.png")

    # OG image update (1200x630)
    og = img.resize((1200, 630), Image.Resampling.LANCZOS)
    og.save(ROOT / "website" / "assets" / "og-image.png")

    # Gallery 3: Python + JS SDKs
    img3 = Image.new("RGB", (W, H), "#090d16")
    d3 = ImageDraw.Draw(img3)
    d3.text((64, 54), "Zero-Dependency Python & JavaScript SDKs (`lipi-lid` v2.0.0)", font=f_h1, fill="#f8fafc")
    d3.text((64, 114), "Identical bit-for-bit inference in Browser, Node.js (ESM + CJS), and Python NumPy", font=f_h2, fill="#94a3b8")
    d3.rounded_rectangle([64, 175, 610, 680], radius=14, fill="#111827", outline="#334155", width=2)
    d3.rounded_rectangle([660, 175, 1206, 680], radius=14, fill="#111827", outline="#334155", width=2)
    d3.text((92, 200), "JavaScript / TypeScript (Browser & Node)", font=f_chip, fill="#6366f1")
    d3.text((92, 255), 'import { Lipi } from "lipi-lid";\n\nconst lipi = await Lipi.load();\nconst res = lipi.detectDetailed(\n  "yaar that meeting was so boring"\n);\n\nconsole.log(res.primaryLanguage);\nconsole.log(res.languagesDetected);\nconsole.log(res.segments);', font=f_code, fill="#e2e8f0")
    d3.text((688, 200), "Python 3.9+ (NumPy Offline)", font=f_chip, fill="#10b981")
    d3.text((688, 255), 'from lipi import Lipi\n\ndetector = Lipi.load()\nres = detector.detect_detailed(\n    "kal tum kya kar rahe ho?"\n)\n\nprint(res.primary_language, res.confidence)\nprint(res.is_code_mixed, res.segments)', font=f_code, fill="#e2e8f0")
    img3.save(ASSETS_DIR / "gallery_3_sdks_next.png")

    # Gallery 4: Architecture
    img4 = Image.new("RGB", (W, H), "#090d16")
    d4 = ImageDraw.Draw(img4)
    d4.text((64, 54), "Lipi Next v2.0.0 Architecture (~9.55 MiB int8 Bundle)", font=f_h1, fill="#f8fafc")
    d4.text((64, 114), "Three-Stage Script Routing + Dual-Bag SubwordMLP + 262k Wide Linear + Contextual Span Tagger", font=f_h2, fill="#94a3b8")
    stages = [
        ("Stage 1: Unicode Script Profiler", "NFC normalization + exact script profiling routes unique Indic scripts directly and isolates native vs Latin spans.", "#1e293b", "#38bdf8"),
        ("Stage 2A: Latin & Dual Native Specialists", "49k Word/Bigram Bag + 65k Char Bag SubwordMLP fused with 262k Wide-Linear + cleaned Devanagari/Bengali/Arabic heads.", "#1e1b4b", "#6366f1"),
        ("Stage 2B: Contextual Word-Span Tagger", "65k int8 FNV-1a token + +-1 neighbor classifier (96.50% Span F1) powers segment output and matrix filtering.", "#064e3b", "#10b981"),
        ("Stage 3: Calibration & Abstention", "Dev temperature scaling (ECE < 0.01), short-text uncertainty, and close-pair ambiguity reporting.", "#27272a", "#f59e0b"),
    ]
    for i, (t, desc, bg, bd) in enumerate(stages):
        y = 175 + i * 130
        d4.rounded_rectangle([64, y, 1206, y + 106], radius=12, fill=bg, outline=bd, width=2)
        d4.text((92, y + 16), t, font=f_chip, fill="#f8fafc")
        d4.text((92, y + 54), desc, font=f_sub, fill="#cbd5e1")
    img4.save(ASSETS_DIR / "gallery_4_architecture_next.png")


if __name__ == "__main__":
    draw_v1_vs_next_chart()
    draw_strict_ood_competitors_chart()
    draw_launch_gallery_next()
    print("[visuals] Generated all comparison charts & launch assets cleanly!")
