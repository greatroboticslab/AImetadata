"""Make a small, realistic demo: a Roboflow COCO export (zip) plus an Excel sheet of capture metadata.

Used by the "Try demo data" button and by the tests. Names follow what Roboflow
really writes (`IMG_0001_jpg.rf.<hash>.jpg`, a project-name category 0,
README.roboflow.txt), and the Excel file lists the *original* names under a
title block, the way people really keep them.
"""
from __future__ import annotations

import io
import json
import random
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

CLASSES = [
    "las_first-incidence", "las_reflection", "obj_pen_rubber_red_first",
    "obj_mug_ceramic_white_first", "obj_book_paper_blue_first", "obj_coin_metal_gray_first",
]
LIGHTING = ["dark room", "dim", "office", "daylight"]
OPERATORS = ["Ana", "Ben", "Chen"]
MATERIALS = {"pen": "rubber", "mug": "ceramic", "book": "paper", "coin": "metal"}


def _jpeg(w: int, h: int, seed: int) -> bytes:
    from PIL import Image

    rnd = random.Random(seed)
    base = rnd.randint(10, 60)
    im = Image.new("RGB", (w, h), (base, base, base + 5))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=60)
    return buf.getvalue()


def make_demo(out_dir: str | Path, n_images: int = 60, seed: int = 7) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(seed)
    W, H = 320, 240
    originals = [f"IMG_{i:04d}.jpg" for i in range(1, n_images + 1)]
    splits = {}
    for i, name in enumerate(originals):
        splits[name] = "train" if i < int(n_images * 0.7) else "valid" if i < int(n_images * 0.85) else "test"

    per_split = {s: {"images": [], "annotations": []} for s in ("train", "valid", "test")}
    ann_id = 1
    cats = [{"id": 0, "name": "laser-demo", "supercategory": "none"}] + [
        {"id": i + 1, "name": c, "supercategory": "laser-demo"} for i, c in enumerate(CLASSES)
    ]
    cat_id = {c: i + 1 for i, c in enumerate(CLASSES)}
    files: dict[str, bytes] = {}
    meta_rows = []
    start = datetime(2025, 3, 3, 9, 30)

    for i, orig in enumerate(originals):
        s = splits[orig]
        rf_name = orig.replace(".", "_") + ".rf." + "".join(rnd.choice("0123456789abcdef") for _ in range(32)) + ".jpg"
        files[f"{s}/{rf_name}"] = _jpeg(W, H, i)
        im_id = len(per_split[s]["images"])
        per_split[s]["images"].append({"id": im_id, "file_name": rf_name, "width": W, "height": H})
        lighting = rnd.choice(LIGHTING)
        obj = rnd.choice(list(MATERIALS))
        # background images: no boxes at all
        if rnd.random() > 0.08:
            n_laser = rnd.choice([1, 1, 2, 3])
            for k in range(n_laser):
                cx, cy = rnd.randint(40, W - 40), rnd.randint(30, H - 30)
                bw, bh = rnd.randint(6, 18), rnd.randint(6, 18)
                cname = "las_first-incidence" if k == 0 else "las_reflection"
                per_split[s]["annotations"].append({"id": ann_id, "image_id": im_id, "category_id": cat_id[cname],
                                                    "bbox": [cx, cy, bw, bh], "area": bw * bh, "iscrowd": 0})
                ann_id += 1
            o = f"obj_{obj}_{MATERIALS[obj]}_{'red' if obj == 'pen' else 'white' if obj == 'mug' else 'blue' if obj == 'book' else 'gray'}_first"
            if o in cat_id:
                ow, oh = rnd.randint(60, 140), rnd.randint(50, 110)
                ox, oy = rnd.randint(0, W - ow), rnd.randint(0, H - oh)
                per_split[s]["annotations"].append({"id": ann_id, "image_id": im_id, "category_id": cat_id[o],
                                                    "bbox": [ox, oy, ow, oh], "area": ow * oh, "iscrowd": 0})
                ann_id += 1
        meta_rows.append([
            orig, lighting, rnd.choice(OPERATORS), (start + timedelta(minutes=37 * i)),
            rnd.choice([20, 30, 40, 50]), round(rnd.uniform(0.5, 8.0), 2) if lighting != "daylight" else round(rnd.uniform(5, 14), 2),
        ])

    # two deliberate problems so the checks have something real to say
    bad = per_split["train"]["annotations"]
    bad.append({"id": ann_id, "image_id": 0, "category_id": cat_id["las_reflection"], "bbox": [W - 5, H - 4, 30, 30], "area": 900, "iscrowd": 0})
    ann_id += 1
    per_split["train"]["annotations"].append({"id": ann_id, "image_id": 1, "category_id": cat_id["obj_coin_metal_gray_first"],
                                              "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0})

    for s, d in per_split.items():
        files[f"{s}/_annotations.coco.json"] = json.dumps({
            "info": {"description": "demo"}, "licenses": [], "categories": cats, **d}).encode()
    files["README.roboflow.txt"] = (
        "\nlaser-demo - v3 2025-03-03 10:12am\n==============================\n\n"
        "This dataset was exported via roboflow.com on March 3, 2025 at 10:12 AM GMT\n\n"
        "It includes %d images.\nLaser are annotated in COCO format.\n\n"
        "The following pre-processing was applied to each image:\n* Auto-orientation of pixel data (with EXIF-orientation stripping)\n"
        "* Resize to 320x240 (Stretch)\n\nNo image augmentation techniques were applied.\n"
        "https://universe.roboflow.com/demo-lab/laser-demo\n" % n_images).encode()

    zpath = out / "roboflow_coco_export.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)

    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Captures"
    ws["A1"] = "Laser capture log - March 2025"
    ws["A2"] = "Kept by the optics bench team"
    ws.append([])
    ws.append(["Original file", "Lighting", "Operator", "Captured on", "Distance (cm)", "Exposure (ms)"])
    for r in meta_rows:
        ws.append(r)
    ws2 = wb.create_sheet("Notes")
    ws2.append(["Date", "Note"])
    ws2.append([datetime(2025, 3, 3), "Re-aligned the mirror before IMG_0030"])
    xpath = out / "capture_log.xlsx"
    wb.save(xpath)
    return {"coco_zip": zpath, "excel": xpath}
