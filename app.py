"""FastAPI entry point. The model archive is only read from the server filesystem."""
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, UploadFile, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from inference import ARCH, LIMIT, Classifier, InvalidImage

ROOT = Path(__file__).resolve().parent
COLLECTION = json.loads((ROOT / "labels/collection.json").read_text(encoding="utf-8"))
if set(COLLECTION) != set(json.loads((ROOT / "labels/classes.json").read_bytes())):
    raise ValueError("The collection must cover every model label exactly once.")


@asynccontextmanager
async def lifespan(app):
    default = ROOT / "deployment" if (ROOT / "deployment").is_dir() else ROOT / "deployment.zip"
    path = Path(os.getenv("MODEL_BUNDLE", default))
    app.state.model = None
    app.state.message = "Place model.pth or deployment.zip in Downloads and restart Kemet."
    if path.exists():
        try:
            app.state.model = Classifier(path)
            app.state.message = "Ready"
        except Exception:
            logging.exception("Could not load model")
            app.state.message = "Model loading failed. Check the terminal and your Kaggle export."
    yield
    app.state.model = None


app = FastAPI(title="Kemet", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.middleware("http")
async def limit_upload(request: Request, call_next):
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdigit() or len(length) > 12:
            return JSONResponse({"detail": "A Content-Length header is required."}, 411)
        if int(length) > LIMIT + 65536:
            return JSONResponse({"detail": "Choose an image up to 10 MB."}, 413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.url.path in ("/health", "/predict"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "static/index.html")


@app.get("/collection")
def collection():
    return COLLECTION


@app.get("/health")
def health():
    model = app.state.model
    return JSONResponse({"ready": model is not None, "model": ARCH, "message": app.state.message,
                         "classes": len(model.names) if model else 0,
                         "backend": model.backend if model else None,
                         "device": model.device.type if model else None},
                        status_code=200 if model else 503)


@app.post("/predict")
def predict(file: UploadFile, include_crop: bool = False):
    if app.state.model is None:
        raise HTTPException(503, app.state.message)
    raw = file.file.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise HTTPException(413, "Choose an image up to 10 MB.")
    try:
        result = app.state.model.predict(raw, include_crop=include_crop)
        for match in result["top_k"]:
            match["info"] = COLLECTION[match["label"]]
        return result
    except InvalidImage as exc:
        raise HTTPException(422, str(exc)) from exc

# Relative asset URLs also work when opening static/index.html directly.
app.mount("/", StaticFiles(directory=ROOT / "static"), name="assets")
