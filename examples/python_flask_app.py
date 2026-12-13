"""Flask integration example for Lipi (`lipi-lid`).

Useful when adding offline Hinglish, native Indic, and code-mix language detection
to an existing synchronous Flask API or webhook handler.

Installation:
    pip install lipi-lid flask

Run server:
    python examples/python_flask_app.py serve
Or run built-in smoke test:
    python examples/python_flask_app.py
"""

from __future__ import annotations

from pathlib import Path
import sys

from flask import Flask, jsonify, request

REPO_SRC = Path(__file__).resolve().parents[1] / "packages" / "python" / "src"
if REPO_SRC.exists():
    sys.path.insert(0, str(REPO_SRC))

from lipi import Lipi

app = Flask(__name__)
DETECTOR = Lipi.load()


@app.get("/health")
def health():
    return jsonify({"status": "ok", "bundle_format": DETECTOR.bundle_format})


@app.post("/detect")
def detect_route():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
        return jsonify({"error": "JSON body must contain a string 'text' field."}), 400

    text = payload["text"]
    if not text.strip():
        return jsonify({"error": "Field 'text' must not be empty."}), 400

    detailed = bool(payload.get("detailed", False))
    top_k = payload.get("top_k", 3)
    if not isinstance(top_k, int) or top_k < 1 or top_k > 10:
        return jsonify({"error": "Field 'top_k' must be an integer between 1 and 10."}), 400

    res = DETECTOR.detect_detailed(text, top_k=top_k) if detailed else DETECTOR.detect(text, top_k=top_k)
    return jsonify(res.to_dict())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        app.run(host="127.0.0.1", port=5000)
    else:
        with app.test_client() as client:
            print("Health:", client.get("/health").get_json())
            print(
                "Detect:",
                client.post("/detect", json={"text": "kal tum kya kar rahe ho?"}).get_json(),
            )
            print(
                "Detailed:",
                client.post("/detect", json={"text": "आज का meeting बहुत important है", "detailed": True}).get_json(),
            )
            print("Error check:", client.post("/detect", json={"text": ""}).status_code)
