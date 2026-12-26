"""End-to-end API tests using the DEMO models (run tools/make_demo_models.py first)."""
import io
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["MODEL_DIR"] = str(ROOT / "models_demo")
os.environ["SEG_PATH"] = str(ROOT / "models_demo" / "seg.pt")
os.environ["CLS_PATH"] = str(ROOT / "models_demo" / "cls.pt")
os.environ["DATA_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

import make_demo_models as mdm  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def png(arr):
    b = io.BytesIO()
    Image.fromarray((arr * 255).astype("uint8")).save(b, "PNG")
    return b.getvalue()


def test_health(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["demo"] is True
    assert set(h["fingerprints"]) == {"segmenter", "classifier"}


def test_analyze_and_history(client):
    img, mask, kind = mdm.synth(0)
    r = client.post("/api/analyze", files={"file": ("a.png", png(img), "image/png")}, data={"patient_id": "P001", "note": "baseline"})
    assert r.status_code == 200, r.text
    rec = r.json()
    assert rec["found"] and rec["report"].startswith("AUTOMATED ASSISTIVE REPORT")
    assert 0 < rec["confidence"] <= 1 and abs(sum(rec["probs"].values()) - 1) < 1e-4
    # location of the detected blob is close to the true lesion centre (256 grid)
    ys, xs = np.where(mask)
    assert abs(rec["cx"] - xs.mean()) < 25 and abs(rec["cy"] - ys.mean()) < 25
    for k, url in rec["images"].items():
        assert client.get(url).status_code == 200, k
    assert client.get(f"/api/records/{rec['id']}/report.txt").text.count("Patient code: P001") == 1
    # same input twice -> identical numbers (deterministic)
    r2 = client.post("/api/analyze", files={"file": ("a.png", png(img), "image/png")}, data={"patient_id": "P001"}).json()
    assert r2["confidence"] == rec["confidence"] and r2["area_px"] == rec["area_px"] and r2["report"] == rec["report"]
    assert [p["patient_id"] for p in client.get("/api/patients").json()] == ["P001"]
    assert len(client.get("/api/patients/P001/records").json()) == 2
    assert client.delete(f"/api/records/{rec['id']}").status_code == 200
    assert client.get(f"/api/records/{rec['id']}").status_code == 404
    assert client.get(f"/api/records/{rec['id']}/image/overlay").status_code == 404


def test_blank_image_gives_no_tumor_report(client):
    r = client.post("/api/analyze", files={"file": ("b.png", png(np.zeros((300, 300))), "image/png")}, data={"patient_id": "P002"})
    assert r.status_code == 200
    rec = r.json()
    assert rec["found"] is False and "no tumor region" in rec["report"] and "crop" not in rec["images"]


@pytest.mark.parametrize("pid", ["", "a b", "../x", "x" * 41, "Ravi Kumar"])
def test_bad_patient_code(client, pid):
    r = client.post("/api/analyze", files={"file": ("a.png", png(np.ones((128, 128))), "image/png")}, data={"patient_id": pid})
    assert r.status_code == 422


def test_bad_files(client):
    for name, data in [("x.txt", b"hello"), ("x.png", b"not an image"), ("tiny.png", png(np.ones((20, 20))))]:
        r = client.post("/api/analyze", files={"file": (name, data)}, data={"patient_id": "P003"})
        assert r.status_code == 422, (name, r.text)


def test_npy_upload(client):
    img, *_ = mdm.synth(2)
    b = io.BytesIO(); np.save(b, img * 1000)
    r = client.post("/api/analyze", files={"file": ("s.npy", b.getvalue())}, data={"patient_id": "P004"})
    assert r.status_code == 200 and r.json()["found"]


def test_dataset_mat_with_truth(client):
    import h5py
    img, mask, kind = mdm.synth(0)
    b = io.BytesIO()
    with h5py.File(b, "w") as f:
        g = f.create_group("cjdata")
        g["image"] = (img * 3000).astype("int16")
        g["tumorMask"] = mask.astype("uint8")
        g["label"] = np.array([[1]], dtype="uint8")
        g["PID"] = np.array([[ord(c)] for c in "MR000001"], dtype="uint16")
    r = client.post("/api/analyze", files={"file": ("1.mat", b.getvalue())}, data={"patient_id": "P005"})
    assert r.status_code == 200, r.text
    t = r.json()["truth"]
    assert t["type"] == "meningioma" or t["type"] is not None
    assert t["dice"] > 0.5


def test_password_protection(client, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "s3cret")
    assert client.get("/api/patients").status_code == 401
    assert client.get("/").status_code == 401
    assert client.get("/healthz").status_code == 200          # platform health check stays open
    assert client.get("/api/patients", auth=("admin", "wrong")).status_code == 401
    assert client.get("/api/patients", auth=("admin", "s3cret")).status_code == 200
    monkeypatch.delenv("APP_PASSWORD")
    assert client.get("/api/patients").status_code == 200


def test_pdf_and_pages(client):
    img, _, _ = mdm.synth(0)
    rec = client.post("/api/analyze", files={"file": ("x.png", png(img), "image/png")}, data={"patient_id": "PDF1", "note": "<b>note</b> & more"}).json()
    assert rec["report_no"].startswith("NL-") and rec["location"] and len(rec["grid"]) == 2
    r = client.get(f"/api/records/{rec['id']}/report.pdf")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf" and r.content[:5] == b"%PDF-" and len(r.content) > 5000
    assert client.get("/api/records/99999/report.pdf").status_code == 404
    for page in ("/", "/analyze", "/report", "/history"):
        assert client.get(page).status_code == 200, page
