"""Web app: upload a photo of a dish, get its name, calories, ingredients and how it is made.

    python -m udr.app                    # http://127.0.0.1:7860
    python -m udr.app --host 0.0.0.0     # also reachable from a phone on the same network

The page in udr/web/ calls two endpoints: GET /api/catalog (the dish list and the model's settings) and
POST /api/predict (the photo as the request body). Photos are processed in memory and never saved.
"""
from __future__ import annotations

import argparse
import io
import threading
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from .common import released_backbone, DEFAULT_BACKBONE
from .predict import Recognizer

WEB_DIR = Path(__file__).parent / "web"
# the page shrinks photos to well under 1 MB before sending; this only stops runaway uploads
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


def build(rec: Recognizer) -> FastAPI:
    app = FastAPI(title="Uzbek Dish Recognizer", docs_url=None, redoc_url=None, openapi_url=None)
    lock = threading.Lock()  # the model is shared and CPU-bound: one photo at a time
    catalog = {
        "model": {"kind": rec.kind, "threshold": rec.threshold, "trained": len(rec.trained)},
        "dishes": [
            {
                "id": d.id, "uz": d.uz, "ru": d.ru, "en": d.en, "kcal": d.kcal, "serving_g": d.serving_g,
                "kcal_serving": d.kcal_serving, "ingredients": list(d.ingredients), "how": d.how,
                "how_uz": d.how_uz or d.how, "keywords": list(d.keywords), "trained": d.id in rec.trained,
            }
            for d in rec.dishes
        ],
    }

    def recognize(data: bytes) -> dict:
        try:
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(400, "not_image")
        with lock:
            out = rec.predict(image, k=5)
        return {
            "verdict": out["verdict"],
            "food_probability": round(out["food_probability"], 4),
            "top": [{"id": d.id, "p": round(p, 4)} for d, p in out["top"]],
        }

    @app.get("/api/catalog")
    def get_catalog():
        return catalog

    @app.post("/api/predict")
    async def predict(request: Request):
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "too_large")
        if not data:
            raise HTTPException(400, "not_image")
        return await run_in_threadpool(recognize, bytes(data))

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=released_backbone())
    ap.add_argument("--frozen", action="store_true", help="use the frozen-backbone head even if a fine-tuned model exists")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 makes the page reachable from other devices on the network")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    rec = Recognizer(args.backbone, finetuned=False if args.frozen else None)
    uvicorn.run(build(rec), host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
