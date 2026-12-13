"""FastAPI integration example for Lipi (`lipi-lid`).

Useful when building an async Python microservice for Indian-language detection,
chatbot pre-routing, or code-mixed text tagging without calling remote APIs.

Installation:
    pip install lipi-lid fastapi uvicorn

Run server:
    uvicorn examples.python_fastapi_app:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import sys
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

REPO_SRC = Path(__file__).resolve().parents[1] / "packages" / "python" / "src"
if REPO_SRC.exists():
    sys.path.insert(0, str(REPO_SRC))

from lipi import Lipi

_STATE: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load the 9.55 MiB Lipi bundle once at application startup.
    _STATE["detector"] = Lipi.load()
    yield
    _STATE.clear()


app = FastAPI(title="Lipi Language Detection Service", version="2.0.1", lifespan=lifespan)


def get_detector() -> Lipi:
    if "detector" not in _STATE:
        _STATE["detector"] = Lipi.load()
    return _STATE["detector"]


class DetectRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input text to classify.")
    detailed: bool = Field(False, description="Include word/span code-mixing segments.")
    top_k: int = Field(3, ge=1, le=10, description="Number of ranked alternatives.")


class BatchDetectRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=256)
    detailed: bool = False
    top_k: int = Field(3, ge=1, le=10)


@app.get("/health")
def health() -> dict:
    det = get_detector()
    return {"status": "ok", "bundle_format": det.bundle_format}


@app.post("/detect")
def detect_language(req: DetectRequest) -> dict:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Input 'text' must not be blank.")
    det = get_detector()
    try:
        res = (
            det.detect_detailed(req.text, top_k=req.top_k)
            if req.detailed
            else det.detect(req.text, top_k=req.top_k)
        )
        return res.to_dict()
    except TypeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/detect/batch")
def detect_batch(req: BatchDetectRequest) -> dict:
    det = get_detector()
    try:
        items = (
            det.detect_detailed_batch(req.texts, top_k=req.top_k)
            if req.detailed
            else det.detect_batch(req.texts, top_k=req.top_k)
        )
        return {"count": len(items), "results": [item.to_dict() for item in items]}
    except TypeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        print("Health:", client.get("/health").json())
        print(
            "Single:",
            client.post("/detect", json={"text": "yaar that meeting was so boring", "detailed": True}).json(),
        )
        print(
            "Batch:",
            client.post("/detect/batch", json={"texts": ["naan school ku poren", "आज का meeting बहुत important है"], "detailed": True}).json(),
        )
