"""Gradio app for Lipi Next (v2.0.0) language & code-mixing identification (Hugging Face Spaces)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import gradio as gr

try:
    from lipi import Lipi
except ImportError:
    repo_src = Path(__file__).resolve().parents[2] / "packages" / "python" / "src"
    sys.path.insert(0, str(repo_src))
    from lipi import Lipi

WEIGHTS_CANDIDATES = [
    Path(__file__).resolve().parents[2] / "model" / "next" / "weights" / "lipi-next-v2.bin.gz",
    Path(__file__).resolve().parent / "lipi-next-v2.bin.gz",
]
WEIGHTS_PATH = next((p for p in WEIGHTS_CANDIDATES if p.exists()), None)
DETECTOR = Lipi.load(WEIGHTS_PATH)

EXAMPLES = [
    ["yaar that meeting was so boring"],
    ["kal tum kya kar rahe ho?"],
    ["naan school ku poren"],
    ["aaj office jana hai yar बहुत kaam hai"],
    ["ami bhalo achi, tumi kemon acho?"],
    ["Hanv dispott'to batmi-potr vachunk khub passand kortam"],
    ["nenu repu morning office ki velthunnanu"],
    ["Please send the quarterly report before 5 PM."],
    ["आज मौसम बहुत अच्छा है"],
]


def predict_language(text: str, top_k: int) -> tuple[dict, str, dict]:
    """Run Lipi Next detailed detection and return summary JSON, markdown badge card, and ranked scores."""
    if not text or not text.strip():
        empty = DETECTOR.detect_detailed("")
        return empty.to_dict(), "Enter text above to identify its language.", {}

    t0 = time.perf_counter()
    res = DETECTOR.detect_detailed(text, top_k=int(top_k))
    dt_ms = (time.perf_counter() - t0) * 1000.0

    status_badge = "Uncertain" if res.is_uncertain else ("Ambiguous" if res.is_ambiguous else "Confident")
    seg_md = (
        " · ".join(f"`{seg.text}` (**{seg.language}**)" for seg in res.segments)
        if res.segments
        else "—"
    )
    langs_str = ", ".join(f"`{lang}`" for lang in res.languages_detected) if res.languages_detected else "—"
    summary_md = (
        f"### {res.language_name} (`{res.language}`) · Lipi Next `v2.0.0`\n"
        f"- **Writing Style:** `{res.writing_style}` | **Script:** `{res.script}`\n"
        f"- **Calibrated Confidence:** `{res.confidence:.1%}` ({status_badge})\n"
        f"- **Code-Mixed:** `{res.code_mixed}` | **Languages Detected:** {langs_str} | **CPU Inference:** `{dt_ms:.2f} ms`\n"
        f"- **Word/Span Segments:** {seg_md}"
    )

    label_scores = {
        f"{alt.language_name} ({alt.language})": float(alt.confidence)
        for alt in res.alternatives
    }
    return res.to_dict(), summary_md, label_scores


with gr.Blocks(title="Lipi Next (v2.0.0) — Romanized, Native & Code-Mixed Indic Language ID") as demo:
    gr.Markdown(
        "# Lipi Next (v2.0.0) — Understand Every Way India Writes\n"
        "`9.55 MiB` (`10.01 MB`) quantized CPU-only language & code-mixing ID (`lipi-lid`, MIT) for 22 Scheduled Indian languages + English."
    )
    with gr.Row():
        with gr.Column(scale=3):
            text_in = gr.Textbox(
                label="Input text (Romanized, Native Script, Code-Mixed, or English)",
                value="yaar that meeting was so boring",
                lines=3,
                placeholder="Type Hinglish, Tanglish, Banglish, Romi Konkani, native Indic text, or code-mixed text...",
            )
            top_k_in = gr.Slider(minimum=1, maximum=8, value=5, step=1, label="Ranked Alternatives (top_k)")
            run_btn = gr.Button("Detect Language & Spans", variant="primary")
        with gr.Column(scale=3):
            summary_out = gr.Markdown(label="Prediction Summary & Word Spans")
            label_out = gr.Label(label="Ranked Probabilities", num_top_classes=5)
    json_out = gr.JSON(label="Structured detect_detailed() Output")

    gr.Examples(examples=EXAMPLES, inputs=[text_in])

    run_btn.click(fn=predict_language, inputs=[text_in, top_k_in], outputs=[json_out, summary_out, label_out])
    text_in.submit(fn=predict_language, inputs=[text_in, top_k_in], outputs=[json_out, summary_out, label_out])
    demo.load(fn=predict_language, inputs=[text_in, top_k_in], outputs=[json_out, summary_out, label_out])


if __name__ == "__main__":
    demo.launch()
