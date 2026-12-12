"""4DAI sample records: [{category, date, data: {...}}], one per submitted sample.

The labeler's "Send to 4DAI" export puts boxes inside `data` as a COCO JSON
string under "Annotations (COCO JSON)". Everything else in `data` becomes
image-level metadata (the prompts the person or the labeler filled in).
"""
from __future__ import annotations

import json

from ..model import Parsed
from . import box_row, image_row
from .coco import looks_like_coco, parse_coco

ANNOTATIONS_KEY = "Annotations (COCO JSON)"


def looks_like_fourdai(data) -> bool:
    items = data if isinstance(data, list) else None
    if items is None:
        return False
    sample = [i for i in items[:5] if isinstance(i, dict)]
    return bool(sample) and all(isinstance(i.get("data"), dict) and ("category" in i or "sample_id" in i) for i in sample)


def parse_fourdai(items: list, label: str) -> Parsed:
    out = Parsed("4DAI samples", label)
    cats = set()
    for n, item in enumerate(items):
        if not isinstance(item, dict) or not isinstance(item.get("data"), dict):
            continue
        sid = item.get("sample_id") or item.get("_id") or item.get("id") or n
        data = dict(item["data"])
        meta = {"fourdai_category": item.get("category"), "date": item.get("date"), "sample_id": str(sid)}
        raw = data.pop(ANNOTATIONS_KEY, None)
        for k, v in data.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                meta[k] = v
        cats.add(item.get("category"))
        coco = None
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
                coco = parsed if looks_like_coco(parsed) else None
            except json.JSONDecodeError:
                out.notes.append(f"sample {sid}: annotations are not valid JSON")
        elif isinstance(raw, dict) and looks_like_coco(raw):
            coco = raw
        if coco:
            sub = parse_coco(coco, label)
            for im in sub.images:
                im.update({k: v for k, v in meta.items() if v is not None})
                im["image_id"] = str(sid)
                out.images.append(im)
            for b in sub.boxes:
                b["image_id"] = str(sid)
                out.boxes.append(b)
            if not sub.images:
                out.images.append(image_row(f"sample_{sid}", image_id=sid, **{k: v for k, v in meta.items() if v is not None}))
        else:
            out.images.append(image_row(f"sample_{sid}", image_id=sid, **{k: v for k, v in meta.items() if v is not None}))
    out.class_names = sorted({b["class_name"] for b in out.boxes})
    out.detail = f"{len(out.images)} samples, {len(out.boxes)} boxes; category {', '.join(sorted(str(c) for c in cats if c)) or '?'}"
    return out
