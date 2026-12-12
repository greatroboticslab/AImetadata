"""Pascal VOC XML (Roboflow "Pascal VOC" export, LabelImg, CVAT)."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from ..model import Parsed
from . import box_row, image_row, num


def looks_like_voc(head: bytes) -> bool:
    return b"<annotation" in head[:2000]


def parse_voc_xml(data: bytes, label: str, split: str | None = None) -> Parsed:
    low = data[:4000].lower()
    if b"<!doctype" in low or b"<!entity" in low:
        # Entity tricks ("billion laughs") need a DOCTYPE; real VOC files never have one.
        raise ValueError("XML with a DOCTYPE/ENTITY declaration is refused for safety")
    root = ET.fromstring(data)
    if root.tag != "annotation":
        raise ValueError("not a Pascal VOC annotation")
    out = Parsed("Pascal VOC XML", label)
    fn = (root.findtext("filename") or label).strip()
    size = root.find("size")
    w = num(size.findtext("width")) if size is not None else None
    h = num(size.findtext("height")) if size is not None else None
    out.images.append(image_row(fn, w, h, split=split))
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        x0, y0 = num(bb.findtext("xmin")), num(bb.findtext("ymin"))
        x1, y1 = num(bb.findtext("xmax")), num(bb.findtext("ymax"))
        extra = {}
        if obj.findtext("difficult") not in (None, ""):
            extra["difficult"] = obj.findtext("difficult").strip() == "1"
        if obj.findtext("truncated") not in (None, ""):
            extra["truncated"] = obj.findtext("truncated").strip() == "1"
        out.boxes.append(box_row(fn, (obj.findtext("name") or "object").strip(), x0, y0, x1 - x0, y1 - y0, split=split, **extra))
    out.class_names = sorted({b["class_name"] for b in out.boxes})
    return out


def merge(parts: list[Parsed], label: str) -> Parsed:
    out = Parsed("Pascal VOC XML", label)
    for p in parts:
        out.images += p.images
        out.boxes += p.boxes
    out.class_names = sorted({b["class_name"] for b in out.boxes})
    out.detail = f"{len(out.images)} images, {len(out.boxes)} boxes, {len(out.class_names)} classes"
    return out
