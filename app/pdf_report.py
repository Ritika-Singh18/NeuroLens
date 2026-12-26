"""Standard-format PDF analysis report (reportlab). Every value comes from the stored record."""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (Flowable, Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

BRAND = "NeuroLens"
LOGO = Path(__file__).parent / "assets" / "logo.png"
INK = colors.HexColor("#14202b")
MUTED = colors.HexColor("#5b6b78")
LINE = colors.HexColor("#cfd8df")
PANEL = colors.HexColor("#f2f6f8")
TEAL = colors.HexColor("#0e7c86")
AMBER = colors.HexColor("#b26a00")
RED = colors.HexColor("#b3261e")
GREEN = colors.HexColor("#1b7f4b")
W = A4[0] - 36 * mm  # usable width

_base = getSampleStyleSheet()


def S(name, **kw):
    kw.setdefault("fontName", "Helvetica")
    kw.setdefault("textColor", INK)
    return ParagraphStyle(name, parent=_base["Normal"], **kw)


ST = {
    "h": S("h", fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=TEAL, spaceBefore=10, spaceAfter=4),
    "p": S("p", fontSize=9, leading=12.5),
    "small": S("small", fontSize=7.8, leading=10.5, textColor=MUTED),
    "cap": S("cap", fontSize=7.5, leading=10, textColor=MUTED, alignment=TA_CENTER),
    "k": S("k", fontSize=7.6, leading=10, textColor=MUTED),
    "v": S("v", fontName="Helvetica-Bold", fontSize=9.2, leading=12),
    "imp": S("imp", fontName="Helvetica-Bold", fontSize=12.5, leading=16),
    "impsub": S("impsub", fontSize=9, leading=12.5),
}


def t(x) -> str:
    """Escape user-provided text for reportlab markup and keep it in the Latin-1 range the built-in font supports."""
    return escape(str(x).encode("latin-1", "replace").decode("latin-1"))


def nice_date(iso: str) -> str:
    try:
        return datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").strftime("%d %b %Y, %H:%M UTC")
    except ValueError:
        return iso


class Bar(Flowable):
    """Horizontal probability bar."""

    def __init__(self, frac: float, width: float, color, height: float = 7):
        super().__init__()
        self.frac, self.width, self.height, self.color = max(0, min(1, frac)), width, height, color

    def wrap(self, *_):
        return self.width, self.height

    def draw(self):
        c = self.canv
        c.setFillColor(colors.HexColor("#e3eaee"))
        c.roundRect(0, 0, self.width, self.height, 3, stroke=0, fill=1)
        if self.frac > 0:
            c.setFillColor(self.color)
            c.roundRect(0, 0, max(self.width * self.frac, 4), self.height, 3, stroke=0, fill=1)


class NumberedCanvas(rl_canvas.Canvas):
    """Two-pass canvas so the footer can say 'Page x of y'."""

    meta = {"rid": "", "who": ""}

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._pages: list[dict] = []

    def showPage(self):
        self._pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        n = len(self._pages)
        for st in self._pages:
            self.__dict__.update(st)
            self._decorate(n)
            super().showPage()
        super().save()

    def _decorate(self, total: int):
        w, h = A4
        self.saveState()
        # header band
        self.setFillColor(INK)
        self.rect(0, h - 22 * mm, w, 22 * mm, stroke=0, fill=1)
        self.setFillColor(TEAL)
        self.rect(0, h - 22 * mm, w, 1.2 * mm, stroke=0, fill=1)
        x0 = 18 * mm
        if LOGO.exists():
            self.drawImage(str(LOGO), x0, h - 18.5 * mm, width=14 * mm, height=14 * mm, mask="auto")
            x0 += 17 * mm
        self.setFillColor(colors.white)
        self.setFont("Helvetica-Bold", 17)
        self.drawString(x0, h - 13.5 * mm, BRAND)
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#9fc7cc"))
        self.drawString(x0, h - 18.2 * mm, "AI-assisted brain MRI analysis")
        self.setFillColor(colors.white)
        self.setFont("Helvetica-Bold", 10.5)
        self.drawRightString(w - 18 * mm, h - 12.5 * mm, "BRAIN MRI TUMOR ANALYSIS REPORT")
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#9fc7cc"))
        self.drawRightString(w - 18 * mm, h - 18.2 * mm, f"Report no. {self.meta['rid']}")
        # footer
        self.setStrokeColor(LINE)
        self.line(18 * mm, 16 * mm, w - 18 * mm, 16 * mm)
        self.setFillColor(MUTED)
        self.setFont("Helvetica", 7.3)
        self.drawString(18 * mm, 11.5 * mm, "Machine-generated research output. Not a diagnosis. Must be reviewed by a qualified clinician.")
        self.drawRightString(w - 18 * mm, 11.5 * mm, f"Patient {self.meta['who']}  |  Page {self._pageNumber} of {total}")
        self.restoreState()


def _kv(rows: list[tuple[str, str]], cols: int = 2) -> Table:
    """Label/value grid, `cols` pairs per row."""
    cells, row = [], []
    for k, v in rows:
        row.append([Paragraph(t(k).upper(), ST["k"]), Paragraph(t(v), ST["v"])])
        if len(row) == cols:
            cells.append(row)
            row = []
    if row:
        cells.append(row + [[""]] * (cols - len(row)))
    tbl = Table(cells, colWidths=[W / cols] * cols)
    tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, -1), PANEL),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE), ("INNERGRID", (0, 0), (-1, -1), 0.4, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return tbl


def _img(path: Path, side: float):
    if not path.exists():
        return Paragraph("(image not available)", ST["cap"])
    return Image(str(path), width=side, height=side)


def build_pdf(rec: dict, img_dir: Path, info: dict) -> bytes:
    """rec: stored record. info: {'location': str, 'img_size': int, 'class_names': [...], 'conf_high', 'conf_low', 'seg_arch'}"""
    rid = f"NL-{rec['id']:05d}"
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=29 * mm, bottomMargin=22 * mm,
                            title=f"{BRAND} report {rid}", author=BRAND, subject="Brain MRI tumor analysis report")
    found, band = rec["found"], rec.get("band")
    story: list = []

    # ---- study details ----
    story.append(Paragraph("STUDY DETAILS", ST["h"]))
    story.append(_kv([
        ("Patient code", rec["patient_id"]), ("Report no.", rid),
        ("Analysis date", nice_date(rec["created_at"])), ("Examination", "Brain MRI, single 2-D slice"),
        ("Source file", rec.get("filename") or "n/a"), ("Processed size", f"{info['img_size']} x {info['img_size']} pixels"),
    ]))
    if rec.get("note"):
        story.append(Spacer(1, 3))
        story.append(Paragraph(f"<b>Operator note:</b> {t(rec['note'])}", ST["p"]))

    # ---- impression ----
    if found:
        col = {"high": GREEN, "moderate": AMBER, "low": RED}.get(band, AMBER)
        head = f"Tumor region detected: predicted type <font color='#{TEAL.hexval()[2:]}'>{t(rec['type_name'])}</font>"
        sub = (f"Model confidence {round(rec['confidence'] * 100)}% (<font color='#{col.hexval()[2:]}'><b>{t(band)}</b></font>). "
               f"Located in the {t(info['location'])}. Estimated size {rec['area_px']} pixels ({rec['area_pct']:.1f}% of the image).")
    else:
        col = MUTED
        head = "No tumor region found by the segmentation model"
        sub = "This does not rule out a tumor: a small or unusual lesion may be missed. Clinical correlation is required."
    imp = Table([[Paragraph("IMPRESSION", ST["k"])], [Paragraph(head, ST["imp"])], [Paragraph(sub, ST["impsub"])]], colWidths=[W])
    imp.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, col), ("LINEBEFORE", (0, 0), (0, -1), 4, col),
                             ("LEFTPADDING", (0, 0), (-1, -1), 11), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
                             ("TOPPADDING", (0, 0), (-1, 0), 7)]))
    story += [Spacer(1, 8), imp]

    # ---- images ----
    side = (W - 16) / 3
    kinds = [("original", "A. Original slice"), ("overlay", "B. Tumor outline (yellow) and classifier box (blue)")]
    if found:
        kinds.append(("crop", "C. Crop used for tumor typing"))
    cells = [[_img(img_dir / f"{rec['id']}_{k}.png", side) for k, _ in kinds], [Paragraph(c, ST["cap"]) for _, c in kinds]]
    tbl = Table(cells, colWidths=[side + 8] * len(kinds))
    tbl.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 0), (-1, 0), 3)]))
    story += [Paragraph("IMAGING", ST["h"]), tbl]

    # ---- findings ----
    story.append(Paragraph("FINDINGS", ST["h"]))
    if found:
        story.append(_kv([
            ("Tumor region", "Present (largest connected region)"), ("Predicted type", rec["type_name"][:1].upper() + rec["type_name"][1:]),
            ("Location", info["location"]), ("Centroid (x, y)", f"{round(rec['cx'])}, {round(rec['cy'])} px"),
            ("Estimated area", f"{rec['area_px']} px ({rec['area_pct']:.1f}% of image)"),
            ("Physical size", "Not available (pixel spacing unknown)"),
        ]))
        rows = [[Paragraph("TUMOR TYPE", ST["k"]), Paragraph("PROBABILITY", ST["k"]), "", ""]]
        for name, p in sorted(rec["probs"].items(), key=lambda kv: -kv[1]):
            top = name == rec["type_name"]
            nm = t(name[:1].upper() + name[1:])
            rows.append([Paragraph(f"<b>{nm}</b>" if top else nm, ST["p"]), Bar(p, W * 0.44, TEAL if top else colors.HexColor("#9db2bd")),
                         Paragraph(f"{p * 100:.1f}%", ST["p"]), ""])
        pt = Table(rows, colWidths=[W * 0.28, W * 0.5, W * 0.12, W * 0.10])
        pt.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, 0), 0.6, LINE),
                                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LEFTPADDING", (0, 0), (-1, -1), 2)]))
        story += [Spacer(1, 6), KeepTogether([Paragraph("CLASSIFICATION PROBABILITIES", ST["h"]), pt])]
        low, high = round(info["conf_low"] * 100), round(info["conf_high"] * 100)
        story.append(Paragraph(f"Confidence bands used: high >= {high}%, moderate {low}-{high - 1}%, low < {low}%.", ST["small"]))
        if band == "low":
            story.append(Paragraph("<b>Note:</b> confidence is low. Treat this predicted type with extra caution.", ST["p"]))
    else:
        story.append(Paragraph("No tumor region was found on this slice by the segmentation model. No tumor type was predicted.", ST["p"]))

    # ---- reference comparison (dataset files only) ----
    if rec.get("truth"):
        tr = rec["truth"]
        story.append(Paragraph("REFERENCE COMPARISON (RESEARCH DATA ONLY)", ST["h"]))
        story.append(_kv([("Expert tumor type", tr.get("type") or "n/a"), ("Expert tumor area", f"{tr['area_px']} px"),
                          ("Overlap with model outline (Dice)", f"{tr['dice']:.3f}"),
                          ("Type matches expert label", "n/a" if not (tr.get("type") and found) else ("Yes" if tr["type"] == rec["type_name"] else "No"))]))
        story.append(Paragraph("Present only because the uploaded file came from the research dataset with expert annotations. Real patient files do not carry this.", ST["small"]))

    # ---- method ----
    story.append(Paragraph("METHOD", ST["h"]))
    story.append(Paragraph(
        "The slice was resized and intensity-normalised, a U-Net-style segmentation network outlined the tumor, the largest connected region was kept, "
        "a square crop around it was passed to a ResNet18 classifier (meningioma, glioma, pituitary tumor), and this report was produced from a fixed "
        "template that only inserts the model outputs. No free-text generation is used.", ST["p"]))
    fp = rec.get("fingerprints") or {}
    if fp:
        story.append(Paragraph(f"Model traceability (SHA-256, first 12): segmenter {t(fp.get('segmenter', '')[:12])}, classifier {t(fp.get('classifier', '')[:12])}.", ST["small"]))

    # ---- limitations + sign-off ----
    lim = ("<b>Limitations.</b> Research prototype trained on a public dataset of 2-D slices from a limited set of patients. It handles only three tumor types, "
           "analyses one slice at a time, and has not been clinically validated. Output can be wrong, especially for unusual lesions or scans from different "
           "scanners. It must not be used for diagnosis or treatment decisions. All results require review by a qualified radiologist or physician.")
    box = Table([[Paragraph(lim, ST["small"])]], colWidths=[W])
    box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, LINE), ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff8ec")),
                             ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    sign = Table([[Paragraph("Reviewed by (name, designation)", ST["k"]), Paragraph("Signature", ST["k"]), Paragraph("Date", ST["k"])]],
                 colWidths=[W * 0.5, W * 0.3, W * 0.2], rowHeights=[None])
    sign.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.6, INK), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 3)]))
    story += [Spacer(1, 10), KeepTogether([box, Spacer(1, 26), sign])]

    # per-call subclass so concurrent requests never share header/footer text
    canvas_cls = type("Canvas", (NumberedCanvas,), {"meta": {"rid": rid, "who": t(rec["patient_id"])}})
    doc.build(story, canvasmaker=canvas_cls)
    return buf.getvalue()
