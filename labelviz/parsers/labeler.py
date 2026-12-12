"""Laser Labeler files: per-image sidecar JSON.

The sidecar lists laser boxes and object boxes separately. This reproduces the
class names the labeler's own COCO export would write, so the two views agree:

    laser  ->  las_<kind>            (full scheme)   or  <component>   (components / merged)
    object ->  obj_<object>_<material>_<colour>_<incidence>
"""
from __future__ import annotations

from ..model import Parsed
from . import box_row, image_row, num


def looks_like_sidecar(data) -> bool:
    return isinstance(data, dict) and ("laser_boxes" in data or "object_boxes" in data) and "image_name" in data


def _object_class(o: dict, grayscale: bool) -> str:
    obj = o.get("general_object") or "object"
    mat = o.get("material") or "unknown"
    color = "na" if grayscale else (o.get("color") or "unknown")
    inc = o.get("incidence") or "unknown"
    return f"obj_{obj}_{mat}_{color}_{inc}".replace(" ", "-")


def parse_sidecar(data: dict, label: str, split: str | None = None) -> Parsed:
    out = Parsed("Laser Labeler sidecar", label)
    name = data.get("image_name") or data.get("image_id") or label
    w, h = data.get("image_width"), data.get("image_height")
    exposure = data.get("exposure") if isinstance(data.get("exposure"), dict) else {}
    meta = {
        "camera_id": data.get("camera_id"),
        "is_grayscale": data.get("is_grayscale"),
        "background_level": data.get("background_level"),
        "label_status": data.get("status"),
        "provider": data.get("provider"),
        "model": data.get("model"),
        "scheme": data.get("scheme"),
    }
    for k, v in exposure.items():
        if isinstance(v, (int, float, str)) and not isinstance(v, bool):
            meta[f"exposure_{k}"] = v
    meta = {k: v for k, v in meta.items() if v is not None}
    out.images.append(image_row(name, w, h, image_id=data.get("image_id"), split=split, **meta))
    gray = bool(data.get("is_grayscale"))

    obj_by_laser: dict = {}
    for o in data.get("object_boxes") or []:
        for lid in o.get("laser_ids") or []:
            obj_by_laser.setdefault(lid, o)

    scheme = data.get("scheme") or "full"
    for lb in data.get("laser_boxes") or []:
        box = lb.get("box") or [None] * 4
        comp = lb.get("component")
        kind = (lb.get("kind") or "laser").replace("_", "-")
        cname = comp if (scheme in ("components", "merged") and comp) else f"las_{kind}"
        extra = {"box_id": lb.get("id"), "order": lb.get("order")}
        for k, v in (lb.get("metrics") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                extra[f"m_{k}"] = v
        linked = obj_by_laser.get(lb.get("id"))
        if linked:
            extra["linked_object"] = _object_class(linked, gray)
        row = box_row(name, cname, *box[:4], image_id=data.get("image_id"), split=split, **extra)
        row["kind"] = kind
        out.boxes.append(row)

    for ob in data.get("object_boxes") or []:
        box = ob.get("box") or [None] * 4
        row = box_row(name, _object_class(ob, gray), *box[:4], image_id=data.get("image_id"), split=split,
                      confidence=ob.get("confidence"), box_id=ob.get("id"), finish=ob.get("finish"))
        out.boxes.append(row)

    out.class_names = sorted({b["class_name"] for b in out.boxes})
    return out


def merge(parts: list[Parsed], label: str) -> Parsed:
    out = Parsed("Laser Labeler sidecars", label)
    for p in parts:
        out.images += p.images
        out.boxes += p.boxes
    out.class_names = sorted({b["class_name"] for b in out.boxes})
    out.detail = f"{len(out.images)} labelled images, {len(out.boxes)} boxes ({len(out.class_names)} classes)"
    return out
