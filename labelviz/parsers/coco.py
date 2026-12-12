"""COCO JSON, which is what Roboflow's "COCO" export (and Laser Labeler's COCO export) writes."""
from __future__ import annotations

from ..model import Parsed
from . import box_row, image_row, num


def looks_like_coco(data) -> bool:
    return isinstance(data, dict) and isinstance(data.get("images"), list) and isinstance(data.get("annotations"), list)


def _poly_bbox(seg):
    xs, ys = [], []
    polys = seg if seg and isinstance(seg[0], list) else [seg]
    for p in polys:
        if isinstance(p, list):
            xs += p[0::2]
            ys += p[1::2]
    xs = [v for v in xs if isinstance(v, (int, float))]
    ys = [v for v in ys if isinstance(v, (int, float))]
    if not xs or not ys:
        return None
    return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


def parse_coco(data: dict, label: str, split: str | None = None) -> Parsed:
    out = Parsed("COCO JSON", label)
    cats_raw = [c for c in data.get("categories", []) if isinstance(c, dict)]
    ann_by_cat: dict = {}
    for a in data["annotations"]:
        if isinstance(a, dict):
            ann_by_cat[a.get("category_id")] = ann_by_cat.get(a.get("category_id"), 0) + 1

    # Roboflow writes the project name as category 0 with supercategory "none"; it is not a class.
    supers = {c.get("supercategory") for c in cats_raw if c.get("supercategory") not in (None, "none", "")}
    cats = {}
    for c in cats_raw:
        if c.get("name") in supers and not ann_by_cat.get(c.get("id")):
            out.info["project"] = c.get("name")
            continue
        cats[c.get("id")] = str(c.get("name", c.get("id")))
    out.class_names = list(cats.values())

    images = {}
    for im in data["images"]:
        if not isinstance(im, dict):
            continue
        name = im.get("file_name") or im.get("filename") or str(im.get("id"))
        extra = {k: v for k, v in im.items() if k not in ("id", "file_name", "filename", "width", "height", "license", "coco_url", "flickr_url") and isinstance(v, (str, int, float, bool))}
        row = image_row(name, im.get("width"), im.get("height"), image_id=im.get("id"), split=split, **extra)
        images[im.get("id")] = row
        out.images.append(row)

    polygons = 0
    skipped = 0
    for a in data["annotations"]:
        if not isinstance(a, dict):
            continue
        im = images.get(a.get("image_id"))
        if im is None:
            skipped += 1
            continue
        bbox = a.get("bbox")
        seg = a.get("segmentation")
        if isinstance(seg, list) and seg:
            polygons += 1
        if not (isinstance(bbox, list) and len(bbox) == 4) and isinstance(seg, list) and seg:
            bbox = _poly_bbox(seg)
        if not (isinstance(bbox, list) and len(bbox) == 4):
            bbox = [None] * 4
        cname = cats.get(a.get("category_id"), f"category {a.get('category_id')}")
        extra = {}
        if "score" in a:
            extra["confidence"] = a["score"]
        out.boxes.append(box_row(im["file_name"], cname, *bbox, image_id=im["image_id"], split=split, **extra))

    out.detail = f"{len(out.images)} images, {len(out.boxes)} boxes, {len(cats)} classes"
    if polygons:
        out.notes.append(f"{polygons} annotations also have polygon outlines; boxes use the bbox field.")
    if skipped:
        out.notes.append(f"{skipped} annotations point at an image id that is not in the file and were skipped.")
    return out
