"""Apple CreateML JSON, one of Roboflow's export options: [{image, annotations:[{label, coordinates}]}]."""
from __future__ import annotations

from ..model import Parsed
from . import box_row, image_row


def looks_like_createml(data) -> bool:
    return (
        isinstance(data, list) and data and isinstance(data[0], dict)
        and "image" in data[0] and isinstance(data[0].get("annotations"), list)
        and all(isinstance(a, dict) and "coordinates" in a for a in data[0]["annotations"][:3])
    )


def parse_createml(data: list, label: str, split: str | None = None) -> Parsed:
    out = Parsed("CreateML JSON", label)
    names = []
    for item in data:
        if not isinstance(item, dict):
            continue
        fn = str(item.get("image"))
        out.images.append(image_row(fn, split=split))
        for a in item.get("annotations", []):
            c = a.get("coordinates") or {}
            w, h = c.get("width"), c.get("height")
            cx, cy = c.get("x"), c.get("y")  # CreateML stores the box centre
            try:
                x, y = float(cx) - float(w) / 2, float(cy) - float(h) / 2
            except (TypeError, ValueError):
                x = y = None
            names.append(a.get("label"))
            out.boxes.append(box_row(fn, a.get("label"), x, y, w, h, split=split))
    out.class_names = sorted({str(n) for n in names if n is not None})
    out.detail = f"{len(out.images)} images, {len(out.boxes)} boxes (centre coordinates converted)"
    return out
