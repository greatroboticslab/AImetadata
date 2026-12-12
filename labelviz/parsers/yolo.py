"""YOLO label files (.txt) plus the class list from data.yaml / classes.txt / obj.names."""
from __future__ import annotations

import io
import re

from ..model import Parsed
from ..names import image_key
from ..sources import Entry, IMAGE_EXTS
from . import box_row, image_row

NAMES_FILES = {"classes.txt", "obj.names", "labels.txt", "names.txt", "classes.names"}
NOT_LABELS = {"readme.roboflow.txt", "readme.dataset.txt", "readme.txt", "requirements.txt", "license.txt"}
_LINE = re.compile(r"^\s*-?\d+(\s+[-+0-9.eE]+){4,}\s*$")


def parse_names_file(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def parse_data_yaml(text: str) -> tuple[list[str], dict]:
    import yaml

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        return [], {}
    if not isinstance(data, dict):
        return [], {}
    names = data.get("names")
    if isinstance(names, dict):
        try:
            names = [names[k] for k in sorted(names, key=lambda k: int(k))]
        except (ValueError, TypeError):
            names = list(names.values())
    names = [str(n) for n in names] if isinstance(names, list) else []
    info = {}
    rf = data.get("roboflow")
    if isinstance(rf, dict):
        info["roboflow"] = {k: rf[k] for k in ("workspace", "project", "version", "license", "url") if k in rf}
    return names, info


def is_label_candidate(e: Entry, image_dirs: set[str], image_stems: set[tuple[str, str]]) -> bool:
    if e.ext != ".txt" or e.basename.lower() in NAMES_FILES | NOT_LABELS:
        return False
    parent = e.parts[-2].lower() if len(e.parts) > 1 else ""
    if parent == "labels":
        return True
    if (e.split_hint() or "", e.stem) in image_stems:
        return True
    return False


def parse_yolo(label_entries: list[Entry], names: list[str], image_entries: list[Entry], label: str,
               read_dims=None) -> Parsed:
    out = Parsed("YOLO text labels", label)
    out.class_names = list(names)
    by_stem: dict[tuple[str, str], Entry] = {}
    for im in image_entries:
        by_stem.setdefault((im.split_hint() or "", im.stem), im)

    seen_stems: set[tuple[str, str]] = set()
    bad_lines = 0
    unknown_ids: set[int] = set()
    polygons = 0
    dims_cache: dict = {}

    def dims(im: Entry):
        if read_dims is None:
            return (None, None)
        if im.name not in dims_cache:
            dims_cache[im.name] = read_dims(im)
        return dims_cache[im.name]

    for le in label_entries:
        split = le.split_hint()
        stem_key = (split or "", le.stem)
        seen_stems.add(stem_key)
        im = by_stem.get(stem_key)
        file_name = im.basename if im else le.stem
        w = h = None
        if im is not None:
            w, h = dims(im)
        out.images.append(image_row(file_name, w, h, split=split))
        try:
            text = le.read().decode("utf-8", "replace")
        except Exception as exc:  # noqa: BLE001
            out.notes.append(f"{le.name}: {exc}")
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if not _LINE.match(line):
                bad_lines += 1
                continue
            tok = line.split()
            cid = int(tok[0])
            vals = [float(t) for t in tok[1:]]
            conf = None
            if len(vals) == 4:
                cx, cy, bw, bh = vals
            elif len(vals) == 5:
                cx, cy, bw, bh, conf = vals
            else:  # polygon: x1 y1 x2 y2 ...
                polygons += 1
                xs, ys = vals[0::2], vals[1::2]
                cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                bw, bh = max(xs) - min(xs), max(ys) - min(ys)
            if 0 <= cid < len(names):
                cname = names[cid]
            else:
                cname = f"class {cid}"
                unknown_ids.add(cid)
            nx, ny = cx - bw / 2, cy - bh / 2
            px = (nx * w, ny * h, bw * w, bh * h) if (w and h) else (None,) * 4
            out.boxes.append(box_row(file_name, cname, *px, split=split, confidence=conf, nx=nx, ny=ny, nw=bw, nh=bh))

    # Images that have no label file are real images with zero boxes.
    for key, im in by_stem.items():
        if key in seen_stems:
            continue
        w, h = dims(im)
        out.images.append(image_row(im.basename, w, h, split=im.split_hint()))

    if not names:
        out.notes.append("No class list found (data.yaml / classes.txt); classes are shown as 'class 0', 'class 1'...")
        out.class_names = sorted({b["class_name"] for b in out.boxes})
    if unknown_ids:
        out.notes.append(f"Class ids {sorted(unknown_ids)[:8]} are not in the class list.")
    if bad_lines:
        out.notes.append(f"{bad_lines} lines in label files were not valid YOLO rows and were skipped.")
    if polygons:
        out.notes.append(f"{polygons} segmentation polygons were reduced to their bounding boxes.")
    if not any(im["width"] == im["width"] for im in out.images):
        out.notes.append("Image sizes were not available, so box sizes are shown as fractions of the image.")
    out.detail = f"{len(out.images)} images, {len(out.boxes)} boxes, {len(out.class_names)} classes"
    return out
