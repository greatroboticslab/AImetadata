"""One parser per format. Each returns a `Parsed`; the loader joins them up."""
from __future__ import annotations

import math


def num(v, default=float("nan")) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(f) or math.isinf(f) else f


def box_row(file_name, class_name, x=None, y=None, w=None, h=None, *, image_id=None, split=None,
            confidence=None, nx=None, ny=None, nw=None, nh=None, **extra) -> dict:
    row = {
        "image_id": None if image_id is None else str(image_id),
        "file_name": file_name,
        "class_name": str(class_name) if class_name is not None else "object",
        "x": num(x), "y": num(y), "w": num(w), "h": num(h),
        "nx": num(nx), "ny": num(ny), "nw": num(nw), "nh": num(nh),
        "split": split,
        "confidence": num(confidence),
    }
    row.update(extra)
    return row


def image_row(file_name, width=None, height=None, *, image_id=None, split=None, **extra) -> dict:
    row = {
        "image_id": None if image_id is None else str(image_id),
        "file_name": file_name,
        "width": num(width), "height": num(height),
        "split": split,
    }
    row.update(extra)
    return row
