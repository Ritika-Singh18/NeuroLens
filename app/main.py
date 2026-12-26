"""FastAPI backend. Serves the JSON API under /api and the web page from /static."""
from __future__ import annotations

import base64
import logging
import os
import re
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import config
from . import preprocess as pp
from .db import Store
from .inference import Pipeline, render_overlay
from .pdf_report import build_pdf
from .report import location_words

log = logging.getLogger("brain-tumor-app")
PID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
STATE: dict = {"pipe": None, "error": None, "store": None, "cfg": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    cfg = config.load_cfg()
    STATE["cfg"], STATE["store"] = cfg, Store(config.DATA_DIR)
    try:
        seg_path, cls_path = config.model_paths(cfg)
        STATE["pipe"] = Pipeline(cfg, seg_path, cls_path)
        p = STATE["pipe"]
        log.info("Models loaded (segmenter: %s, classifier: %s)", p.seg_match, p.cls_match)
    except Exception as e:  # keep the server up so the page can show what is wrong
        STATE["error"] = str(e)
        log.error("Model loading failed: %s", e)
    yield


app = FastAPI(title="NeuroLens", version="1.0.0", lifespan=lifespan)


def _public(rec: dict) -> dict:
    rid = rec["id"]
    rec = dict(rec)
    rec["images"] = {k: f"/api/records/{rid}/image/{k}" for k in ("original", "overlay", "crop")}
    if not rec["found"]:
        rec["images"].pop("crop")
    rec.pop("fingerprints", None)
    rec["report_no"] = f"NL-{rid:05d}"
    if rec["found"] and STATE["cfg"]:
        n = STATE["cfg"]["img_size"]
        rec["location"] = location_words(rec["cx"], rec["cy"], n)
        rec["grid"] = [min(2, int(3 * rec["cy"] / n)), min(2, int(3 * rec["cx"] / n))]  # row, col in a 3x3 grid
        rec["img_size"] = n
    return rec


@app.middleware("http")
async def basic_auth(request, call_next):
    """Optional password. Set APP_PASSWORD (and APP_USER, default 'admin') to protect the whole site."""
    pw = os.getenv("APP_PASSWORD")
    if not pw or request.url.path == "/healthz":
        return await call_next(request)
    user = os.getenv("APP_USER", "admin")
    try:
        given = base64.b64decode(request.headers.get("authorization", "")[6:]).decode()
        u, _, p = given.partition(":")
        ok = secrets.compare_digest(u, user) & secrets.compare_digest(p, pw)
    except Exception:
        ok = False
    if not ok:
        return Response("Login required", status_code=401, headers={"WWW-Authenticate": 'Basic realm="NeuroLens"'})
    return await call_next(request)


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/api/health")
def health():
    p, cfg = STATE["pipe"], STATE["cfg"]
    return {"status": "ok" if p else "models_unavailable", "error": STATE["error"], "demo": bool(cfg and cfg["demo"]),
            "class_names": cfg["class_names"] if cfg else None,
            "fingerprints": {k: v[:16] for k, v in p.fingerprints.items()} if p else None,
            "loaded_as": {"segmenter": p.seg_match, "classifier": p.cls_match} if p else None}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), patient_id: str = Form(...), note: str = Form("")):
    pipe, store, cfg = STATE["pipe"], STATE["store"], STATE["cfg"]
    if pipe is None:
        raise HTTPException(503, f"Models are not loaded: {STATE['error']}")
    if not PID_RE.match(patient_id):
        raise HTTPException(422, "Patient code must be 1-40 characters: letters, digits, '_' or '-'. Do not use real names.")
    data = await file.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {config.MAX_UPLOAD_MB} MB.")
    try:
        up = pp.read_upload(file.filename or "upload", data, cfg["mat_transpose"])
        if min(up.image.shape) < 64:
            raise pp.BadUpload("Image is too small (minimum 64x64).")
        res = pipe.run(up)
    except pp.BadUpload as e:
        raise HTTPException(422, str(e))
    rec = store.add(patient_id, file.filename, note.strip()[:500], res, pipe.fingerprints)
    rid, d = rec["id"], store.dir / "images"
    Image.fromarray((res["view01"] * 255).astype("uint8")).resize((512, 512), Image.BICUBIC).save(d / f"{rid}_original.png")
    render_overlay(res["view01"], res["mask"], res["crop_box"]).save(d / f"{rid}_overlay.png")
    if res["found"]:
        Image.fromarray((res["crop"] * 255).clip(0, 255).astype("uint8")).resize((256, 256), Image.BICUBIC).save(d / f"{rid}_crop.png")
    return _public(rec)


@app.get("/api/patients")
def patients():
    return STATE["store"].patients()


@app.get("/api/patients/{patient_id}/records")
def patient_records(patient_id: str):
    return [_public(r) for r in STATE["store"].records(patient_id)]


@app.delete("/api/patients/{patient_id}")
def delete_patient(patient_id: str):
    return {"deleted": STATE["store"].delete_patient(patient_id)}


def _record(rid: int) -> dict:
    rec = STATE["store"].get(rid)
    if not rec:
        raise HTTPException(404, "Record not found.")
    return rec


@app.get("/api/records/{rid}")
def get_record(rid: int):
    return _public(_record(rid))


@app.delete("/api/records/{rid}")
def delete_record(rid: int):
    _record(rid)
    STATE["store"].delete_record(rid)
    return {"deleted": rid}


@app.get("/api/records/{rid}/image/{kind}")
def record_image(rid: int, kind: str):
    if kind not in ("original", "overlay", "crop"):
        raise HTTPException(404, "Unknown image.")
    _record(rid)
    p = STATE["store"].dir / "images" / f"{rid}_{kind}.png"
    if not p.exists():
        raise HTTPException(404, "Image not available.")
    return FileResponse(p, media_type="image/png")


@app.get("/api/records/{rid}/report.txt")
def record_report(rid: int):
    rec = _record(rid)
    text = f"Patient code: {rec['patient_id']}\nDate (UTC): {rec['created_at']}\nFile: {rec['filename']}\n\n{rec['report']}\n"
    return PlainTextResponse(text, headers={"Content-Disposition": f'attachment; filename="report_{rid}.txt"'})


@app.get("/api/records/{rid}/report.pdf")
def record_pdf(rid: int):
    rec, cfg = _record(rid), STATE["cfg"]
    info = {"location": location_words(rec["cx"], rec["cy"], cfg["img_size"]) if rec["found"] else "", "img_size": cfg["img_size"],
            "conf_high": cfg["conf_high"], "conf_low": cfg["conf_low"]}
    pdf = build_pdf(rec, _img_dir(), info)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="NeuroLens_report_NL-{rid:05d}.pdf"'})


def _img_dir():
    return STATE["store"].dir / "images"


# Clean page URLs (the files live in /static)
for _name in ("analyze", "report", "history"):
    app.add_api_route(f"/{_name}", (lambda n: (lambda: FileResponse(config.ROOT / "static" / f"{n}.html")))(_name),
                      methods=["GET"], include_in_schema=False)

app.mount("/", StaticFiles(directory=config.ROOT / "static", html=True), name="static")
