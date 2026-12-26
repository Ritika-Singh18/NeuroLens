"""Fixed-template report. Only model outputs are inserted, so the text is deterministic."""
from __future__ import annotations

ROWS = ("upper", "middle", "lower")
COLS = ("left", "central", "right")


def location_words(cx: float, cy: float, size: int) -> str:
    r = min(2, int(3 * cy / size))
    c = min(2, int(3 * cx / size))
    if r == 1 and c == 1:
        return "middle, central part of the image"
    return f"{ROWS[r]}, {COLS[c]} part of the image"


def confidence_band(p: float, high: float, low: float) -> str:
    return "high" if p >= high else ("moderate" if p >= low else "low")


def make_report(found: bool, type_name: str | None, conf: float | None, cx: float | None, cy: float | None,
                area_px: int | None, size: int, high: float, low: float) -> str:
    head = "AUTOMATED ASSISTIVE REPORT (research prototype; not a diagnosis)"
    tail = "Machine-generated. Must be reviewed by a qualified clinician."
    if not found:
        return "\n".join([
            head,
            "Finding: no tumor region found by the segmentation model",
            "This does not rule out a tumor. The model may have missed a small or unusual lesion.",
            tail,
        ])
    lines = [
        head,
        "Finding: tumor region detected",
        f"Predicted type: {type_name} (model confidence {round(conf * 100)}%)",
        f"Location (image coordinates, {size}x{size}): centre x={round(cx)}, y={round(cy)} -> {location_words(cx, cy, size)}",
        f"Estimated size: {area_px} pixels ({area_px / (size * size) * 100:.1f}% of the image); physical size not available",
    ]
    if confidence_band(conf, high, low) == "low":
        lines.append("Note: low confidence. Treat this prediction with extra caution.")
    lines.append(tail)
    return "\n".join(lines)
