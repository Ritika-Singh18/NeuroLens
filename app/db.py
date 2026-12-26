"""Tiny SQLite store: one row per analysis, grouped by a patient code."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  patient_id TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
  filename TEXT, note TEXT,
  found INTEGER NOT NULL, type_name TEXT, confidence REAL, band TEXT, probs TEXT,
  cx REAL, cy REAL, area_px INTEGER, area_pct REAL,
  report TEXT NOT NULL, truth TEXT, fingerprints TEXT
);
CREATE INDEX IF NOT EXISTS idx_records_patient ON records(patient_id, created_at);
"""


class Store:
    def __init__(self, data_dir: Path):
        self.dir = data_dir
        (data_dir / "images").mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(data_dir / "history.db", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.lock = threading.Lock()

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["found"] = bool(d["found"])
        for k in ("probs", "truth", "fingerprints"):
            d[k] = json.loads(d[k]) if d.get(k) else None
        return d

    def add(self, patient_id, filename, note, res: dict, fingerprints: dict) -> dict:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO records(patient_id,filename,note,found,type_name,confidence,band,probs,cx,cy,area_px,area_pct,report,truth,fingerprints)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (patient_id, filename, note, int(res["found"]), res["type_name"], res["confidence"], res["band"],
                 json.dumps(res["probs"]) if res["probs"] else None, res["cx"], res["cy"], res["area_px"], res["area_pct"],
                 res["report"], json.dumps(res.get("truth")) if res.get("truth") else None, json.dumps(fingerprints)))
            self.conn.commit()
            return self.get(cur.lastrowid, _locked=True)

    def get(self, rid: int, _locked: bool = False) -> dict | None:
        r = self.conn.execute("SELECT * FROM records WHERE id=?", (rid,)).fetchone()
        return self._row(r) if r else None

    def patients(self) -> list[dict]:
        rows = self.conn.execute("SELECT patient_id, COUNT(*) n, MAX(created_at) last_at FROM records GROUP BY patient_id ORDER BY last_at DESC").fetchall()
        return [dict(r) for r in rows]

    def records(self, patient_id: str) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM records WHERE patient_id=? ORDER BY created_at DESC, id DESC", (patient_id,)).fetchall()
        return [self._row(r) for r in rows]

    def delete_record(self, rid: int) -> bool:
        with self.lock:
            n = self.conn.execute("DELETE FROM records WHERE id=?", (rid,)).rowcount
            self.conn.commit()
        for f in (self.dir / "images").glob(f"{rid}_*.png"):
            f.unlink(missing_ok=True)
        return n > 0

    def delete_patient(self, patient_id: str) -> int:
        ids = [r["id"] for r in self.records(patient_id)]
        for i in ids:
            self.delete_record(i)
        return len(ids)
