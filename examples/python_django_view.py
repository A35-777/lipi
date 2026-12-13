"""Standalone Django integration example for Lipi (`lipi-lid`).

Useful when integrating offline Indian-language detection into Django REST views,
form moderation endpoints, or CRM webhooks without adding external cloud APIs.

Installation:
    pip install lipi-lid django

Run built-in test client verification:
    python examples/python_django_view.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import django
from django.conf import settings
from django.http import HttpRequest, JsonResponse
from django.urls import path

REPO_SRC = Path(__file__).resolve().parents[1] / "packages" / "python" / "src"
if REPO_SRC.exists():
    sys.path.insert(0, str(REPO_SRC))

from lipi import Lipi

if not settings.configured:
    settings.configure(
        DEBUG=False,
        SECRET_KEY="lipi-example-not-for-production",
        ROOT_URLCONF=__name__,
        ALLOWED_HOSTS=["*"],
    )
    django.setup()

DETECTOR = Lipi.load()


def detect_view(request: HttpRequest) -> JsonResponse:
    if request.method != "POST":
        return JsonResponse({"error": "Use POST with a JSON body."}, status=405)
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JsonResponse({"error": "Invalid UTF-8 JSON body."}, status=400)

    text = payload.get("text") if isinstance(payload, dict) else None
    if not isinstance(text, str) or not text.strip():
        return JsonResponse({"error": "Provide a non-empty string 'text' field."}, status=400)

    detailed = bool(payload.get("detailed", False))
    result = DETECTOR.detect_detailed(text) if detailed else DETECTOR.detect(text)
    return JsonResponse(result.to_dict())


urlpatterns = [
    path("detect/", detect_view),
]


if __name__ == "__main__":
    from django.test import Client

    client = Client()
    r1 = client.post(
        "/detect/",
        data=json.dumps({"text": "ami aaj college jabo na"}),
        content_type="application/json",
    )
    print("Status:", r1.status_code, r1.json())

    r2 = client.post(
        "/detect/",
        data=json.dumps({"text": "yaar that meeting was so boring", "detailed": True}),
        content_type="application/json",
    )
    print("Detailed:", r2.status_code, r2.json()["languages_detected"], len(r2.json()["segments"]))

    r3 = client.post("/detect/", data="not-json", content_type="application/json")
    print("Bad JSON status:", r3.status_code, r3.json())
