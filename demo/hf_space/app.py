"""Gradio app for Lipi language identification (Hugging Face Spaces)."""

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

DETECTOR = Lipi.load()

EXAMPLES = [
    ["kal tum kya kar rahe ho?"],
    ["naan school ku poren"],
    ["kal school mein bahut maza aaya"],
    ["aaj office jana hai yar बहुत kaam hai"],
    ["ami bhalo achi, tumi kemon acho?"],
    ["main aap se kuch baat karni thi"],
    ["nenu repu morning office ki velthunnanu"],
    ["Please send the quarterly report before 5 PM."],
    ["आज मौसम बहुत अच्छा है"],
]


def predict_language(text: str, top_k: int) -> tuple[dict, str, dict]:
    """Run Lipi detection and return summary JSON, markdown badge card, and ranked scores."""
    if not text or not text.strip():
        empty = DETECTOR.detect("")
        return empty.to_dict(), "Enter text above to identify its language.", {}

    t0 = time.perf_counter()
    res = DETECTOR.detect(text, top_k=int(top_k))
    dt_ms = (time.perf_counter() - t0) * 1000.0

    status_badge = "Uncertain" if res.uncertain else "Confident"
    summary_md = (
        f"### {res.language_name} (`{res.language}`)\n"
        f"- **Writing Style:** `{res.writing_style}` | **Script:** `{res.script}`\n"
        f"- **Calibrated Confidence:** `{res.confidence:.1%}` ({status_badge})\n"
        f"- **Code-Mixed:** `{res.code_mixed}` | **CPU Inference:** `{dt_ms:.2f} ms`"
    )
    if res.reason:
        summary_md += f"\n- **Note:** {res.reason}"

    label_scores = {alt["language_name"] + f" ({alt['language']})": float(alt["confidence"]) for alt in res.alternatives}
    return res.to_dict(), summary_md, label_scores


with gr.Blocks(title="Lipi — Romanized & Native Indic Language ID") as demo:
    gr.Markdown(
        "# Lipi — Understand India's Languages, Even When Not Written in Their Scripts\n"
        "5.9 MB quantized CPU-only language ID model (`lipi-lid`, MIT) for 22 Indian languages + English."
    )
    with gr.Row():
        with gr.Column(scale=3):
            text_in = gr.Textbox(
                label="Input text (Romanized, Native Script, Mixed, or English)",
                value="kal tum kya kar rahe ho?",
                lines=3,
                placeholder="Type Hinglish, Tanglish, Banglish, native Indic text, or English...",
            )
            top_k_in = gr.Slider(minimum=1, maximum=8, value=5, step=1, label="Ranked Alternatives (top_k)")
            run_btn = gr.Button("Detect Language", variant="primary")
        with gr.Column(scale=3):
            summary_out = gr.Markdown(label="Prediction Summary")
            label_out = gr.Label(label="Ranked Probabilities", num_top_classes=5)
    json_out = gr.JSON(label="Structured SDK Output")

    gr.Examples(examples=EXAMPLES, inputs=[text_in])

    run_btn.click(fn=predict_language, inputs=[text_in, top_k_in], outputs=[json_out, summary_out, label_out])
    text_in.submit(fn=predict_language, inputs=[text_in, top_k_in], outputs=[json_out, summary_out, label_out])
    demo.load(fn=predict_language, inputs=[text_in, top_k_in], outputs=[json_out, summary_out, label_out])


if __name__ == "__main__":
    demo.launch()
