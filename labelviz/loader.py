"""Open anything, work out what each file is, and build one Dataset from it all."""
from __future__ import annotations

import io
import json
import os
import re
from typing import Callable

import numpy as np
import pandas as pd

from . import checks
from .classes import decode_class
from .columns import profile_table
from .model import Dataset, JoinReport, Parsed, SourceReport
from .names import image_key, split_from_path, squash_key
from .parsers import coco, createml, fourdai, labeler, records, tabular, voc, yolo
from .sources import Collection, Entry, IMAGE_EXTS, SourceError, open_paths

Progress = Callable[[str, float], None]

TABLE_EXTS = {".csv", ".tsv", ".xlsx", ".xlsm"}
MAX_JSON_BYTES = 200 * 1024 * 1024


def load_paths(paths, progress: Progress | None = None, keep_open: bool = False, dedupe: bool = True) -> Dataset:
    """keep_open leaves the files readable (for image previews); call ds.close() when done."""
    col = open_paths(list(paths))
    try:
        ds = load_collection(col, progress, dedupe)
    except BaseException:
        col.close()
        raise
    if keep_open:
        ds.image_entries = {}
        for e in col.entries:
            if e.ext in IMAGE_EXTS:
                ds.image_entries.setdefault((e.split_hint() or "", e.basename), e)
                ds.image_entries.setdefault(("", e.basename), e)
        ds._collection = col
    else:
        col.close()
    return ds


def load_collection(col: Collection, progress: Progress | None = None, dedupe: bool = True) -> Dataset:
    say = progress or (lambda msg, frac: None)
    ds = Dataset(warnings=list(col.warnings))
    entries = col.entries
    images = [e for e in entries if e.ext in IMAGE_EXTS]
    ds.image_files = {e.basename for e in images}
    parsed: list[tuple[Parsed, SourceReport]] = []

    def add(p: Parsed, name: str, **kw) -> None:
        rep = SourceReport(name, p.kind, p.detail, len(p.images), len(p.boxes), sum(len(t) for t in p.tables.values()), True, list(p.notes))
        parsed.append((p, rep))

    def fail(name: str, kind: str, why: str) -> None:
        ds.sources.append(SourceReport(name, kind, why, ok=False))

    # ---- decide what is what ------------------------------------------------
    names_list: list[str] = []
    yaml_info: dict = {}
    for e in entries:
        low = e.basename.lower()
        try:
            if e.ext in (".yaml", ".yml") and e.size < 2_000_000:
                n, info = yolo.parse_data_yaml(e.read().decode("utf-8", "replace"))
                if n and not names_list:
                    names_list = n
                    ds.sources.append(SourceReport(e.name, "YOLO class list (yaml)", f"{len(n)} classes", ok=True))
                yaml_info.update(info)
            elif low in yolo.NAMES_FILES and e.size < 1_000_000:
                n = yolo.parse_names_file(e.read().decode("utf-8", "replace"))
                if n and not names_list:
                    names_list = n
                    ds.sources.append(SourceReport(e.name, "YOLO class list", f"{len(n)} classes"))
            elif low in ("readme.roboflow.txt", "readme.dataset.txt") and e.size < 1_000_000:
                ds.info.setdefault("roboflow", {}).update(_parse_roboflow_readme(e.read().decode("utf-8", "replace")))
        except Exception as exc:  # noqa: BLE001
            fail(e.name, "class list", str(exc))
    if yaml_info.get("roboflow"):
        ds.info.setdefault("roboflow", {}).update(yaml_info["roboflow"])

    image_dirs = {"/".join(e.parts[:-1]) for e in images}
    image_stems = {(e.split_hint() or "", e.stem) for e in images}
    yolo_labels = [e for e in entries if yolo.is_label_candidate(e, image_dirs, image_stems)]
    yolo_set = {e.name for e in yolo_labels}

    sidecars: list[Parsed] = []
    voc_parts: list[Parsed] = []
    voc_bad = 0
    work = [e for e in entries if e.name not in yolo_set]
    total = max(1, len(work))

    for i, e in enumerate(work):
        if i % 50 == 0:
            say(f"Reading {e.basename}", 0.05 + 0.6 * i / total)
        ext = e.ext
        try:
            if ext in (".json", ".jsonl", ".ndjson", ".geojson"):
                _handle_json(e, ds, add, fail, sidecars)
            elif ext in (".csv", ".tsv"):
                df = tabular.read_csv_bytes(e.read())
                if df is None or df.empty:
                    fail(e.name, "CSV", "empty file")
                else:
                    add(tabular.parse_frame(df, e.name, e.split_hint()), e.name)
            elif ext in (".xlsx", ".xlsm"):
                sheets = tabular.read_excel_sheets(e.read())
                if not sheets:
                    fail(e.name, "Excel", "no data found")
                for sname, df in sheets.items():
                    label = e.name if len(sheets) == 1 else f"{e.name} [{sname}]"
                    p = tabular.parse_frame(df, label, e.split_hint())
                    p.kind = f"Excel sheet: {p.kind.lower()}"
                    hdr = df.attrs.get("header_row", 1)
                    if hdr > 1:
                        p.notes.append(f"Header found on row {hdr} (rows above it were skipped).")
                    add(p, label)
            elif ext == ".xls":
                fail(e.name, "Excel (old .xls)", "old .xls files are not supported; re-save as .xlsx")
            elif ext == ".xml" and e.size < 5_000_000:
                head = e.head(4000)
                if voc.looks_like_voc(head):
                    try:
                        voc_parts.append(voc.parse_voc_xml(e.read(), e.name, e.split_hint()))
                    except ValueError as exc:
                        voc_bad += 1
                        ds.warnings.append(f"{e.name}: {exc}")
        except SourceError as exc:
            fail(e.name, "file", str(exc))
        except Exception as exc:  # noqa: BLE001 - one bad file must never stop the load
            fail(e.name, "file", f"{type(exc).__name__}: {exc}")

    if sidecars:
        add(labeler.merge(sidecars, f"{len(sidecars)} sidecar files"), f"{len(sidecars)} Laser Labeler sidecar files")
    if voc_parts:
        add(voc.merge(voc_parts, f"{len(voc_parts)} XML files"), f"{len(voc_parts)} Pascal VOC XML files")

    if yolo_labels:
        say("Reading YOLO labels", 0.7)
        p = yolo.parse_yolo(yolo_labels, names_list, images, f"{len(yolo_labels)} label files",
                            read_dims=_dims_reader(len(images)))
        add(p, f"{len(yolo_labels)} YOLO label files")
    elif images and not parsed:
        p = _classification_folders(images)
        if p:
            add(p, f"{len(images)} images in class folders")

    say("Combining", 0.8)
    parsed = _skip_repeats(ds, parsed, dedupe)
    _combine(ds, parsed, names_list)
    say("Joining tables", 0.88)
    _join_tables(ds, parsed)
    say("Checking", 0.95)
    checks.run(ds)
    say("Done", 1.0)
    return ds


def _rank(p: Parsed) -> int:
    """Which description of an image to trust when several exist (lower wins)."""
    k = p.kind.lower()
    if "sidecar" in k:
        return 0
    if "per-box rows" in k:
        return 3
    if "4dai" in k:
        return 2
    return 1


def _skip_repeats(ds: Dataset, parsed: list, dedupe: bool) -> list:
    """The same images described in several formats (sidecar + COCO + measurements.csv from one
    labeler run, or COCO + YOLO of one Roboflow export) would multiply every count. Keep the
    richest description and skip the others, saying so. Files of the same kind (train/valid/test
    COCO files) are never compared: those are meant to be added together."""
    if not dedupe:
        return parsed
    ann = [(p, rep) for p, rep in parsed if p.images and (p.boxes or "per-box" in p.kind)]
    kept: list = []
    drop: dict[int, tuple] = {}
    for p, rep in sorted(ann, key=lambda t: (_rank(t[0]), t[1].name)):
        keys = {image_key(r["file_name"]) for r in p.images}
        clash = None
        for q, qrep in kept:
            if q.kind == p.kind:
                continue
            qkeys = {image_key(r["file_name"]) for r in q.images}
            if keys and len(keys & qkeys) / len(keys) >= 0.8:
                clash = qrep
                break
        if clash is None:
            kept.append((p, rep))
        else:
            drop[id(p)] = (rep, clash)
    out = []
    for p, rep in parsed:
        if id(p) in drop:
            _, clash = drop[id(p)]
            rep.skipped = True
            rep.notes.append(f"Skipped: its {rep.images:,} images are already described by '{clash.name}', and counting both would double every box. "
                             "To use this file instead, open it on its own, or turn off 'Skip repeated data'.")
            ds.sources.append(rep)
            continue
        out.append((p, rep))
    return out


def _dims_reader(n_images: int):
    if n_images > 8000:
        return None
    from PIL import Image

    def read(e: Entry):
        try:
            with Image.open(io.BytesIO(e.head())) as im:
                return im.size
        except Exception:  # noqa: BLE001
            return (None, None)

    return read


def _classification_folders(images: list[Entry]) -> Parsed | None:
    """Roboflow classification exports and plain class folders: <split>/<class>/<image>."""
    rows = []
    for e in images:
        parts = e.parts
        if len(parts) >= 2 and parts[-2].lower() not in ("images", "image", "img"):
            rows.append((e, parts[-2]))
    if len(rows) < len(images) * 0.8 or len({c for _, c in rows}) < 2:
        return None
    from .parsers import image_row

    out = Parsed("Images in class folders", "folders")
    for e, cls in rows:
        out.images.append(image_row(e.basename, split=e.split_hint(), image_class=cls))
    out.detail = f"{len(out.images)} images in {len({c for _, c in rows})} class folders (classification, no boxes)"
    return out


def _handle_json(e: Entry, ds: Dataset, add, fail, sidecars: list) -> None:
    raw = e.read(MAX_JSON_BYTES).decode("utf-8-sig", "replace")
    if e.ext in (".jsonl", ".ndjson"):
        data = records.read_jsonl(raw)
    else:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = records.read_jsonl(raw)  # some tools write one object per line into .json
    split = e.split_hint()
    if coco.looks_like_coco(data):
        add(coco.parse_coco(data, e.name, split), e.name)
    elif labeler.looks_like_sidecar(data):
        sidecars.append(labeler.parse_sidecar(data, e.name, split))
    elif createml.looks_like_createml(data):
        add(createml.parse_createml(data, e.name, split), e.name)
    elif fourdai.looks_like_fourdai(data):
        add(fourdai.parse_fourdai(data, e.name), e.name)
    else:
        recs = records.to_records(data)
        if recs is None:
            fail(e.name, "JSON", "valid JSON, but not a recognised label format or a list of records")
            return
        add(records.parse_records(recs, e.name), e.name)


def _parse_roboflow_readme(text: str) -> dict:
    out: dict = {}
    m = re.search(r"https://(?:universe\.)?roboflow\.com/[^\s)]+", text)
    if m:
        out["url"] = m.group(0).rstrip(".,")
    m = re.search(r"exported via roboflow\.com on ([^\n]+)", text, re.I)
    if m:
        out["exported"] = m.group(1).strip()
    m = re.search(r"includes (\d[\d,]*) images", text, re.I)
    if m:
        out["images_declared"] = int(m.group(1).replace(",", ""))
    m = re.search(r"^\s*([\w .'-]+) - v(\d+)", text, re.M)
    if m:
        out["project"], out["version"] = m.group(1).strip(), m.group(2)
    steps = re.findall(r"^\* (.+)$", text, re.M)
    if steps:
        out["steps"] = steps[:12]
    return out


# ----------------------------------------------------------------- combine ---

def _combine(ds: Dataset, parsed: list[tuple[Parsed, SourceReport]], names_list: list[str]) -> None:
    img_rows, box_rows, class_names = [], [], []
    for n, (p, rep) in enumerate(parsed):
        ds.sources.append(rep)
        if p.images or p.boxes:
            tag = f"s{n}"
            for r in p.images:
                r["source"] = rep.name
                r["uid"] = f"{tag}:{r.get('split') or ''}:{r.get('image_id') or r.get('file_name')}"
                img_rows.append(r)
            for r in p.boxes:
                r["source"] = rep.name
                r["uid"] = f"{tag}:{r.get('split') or ''}:{r.get('image_id') or r.get('file_name')}"
                box_rows.append(r)
        class_names += p.class_names
        for k, v in p.info.items():
            if k == "profiles":
                continue
            ds.info.setdefault(k, v)
        for tname, df in p.tables.items():
            ds.tables[tname] = df
    ds.class_names = list(dict.fromkeys(class_names or names_list))

    images = pd.DataFrame(img_rows)
    boxes = pd.DataFrame(box_rows)
    # Box-only sources still imply images.
    if images.empty and not boxes.empty:
        images = boxes[["uid", "file_name", "source", "split"]].drop_duplicates("uid").assign(width=np.nan, height=np.nan, image_id=None)
    for col in ("image_id", "file_name", "width", "height", "split", "source", "uid"):
        if col not in images.columns:
            images[col] = np.nan if col in ("width", "height") else None
    if not images.empty:
        images = images.drop_duplicates("uid", keep="first").reset_index(drop=True)
        images["split"] = [s if isinstance(s, str) else split_from_path(str(f)) for s, f in zip(images["split"], images["file_name"])]
        images["key"] = images["file_name"].map(image_key)
        # Roboflow COCO lists "images" without width/height rarely; fill from boxes' normalisation is not possible.
    else:
        images["key"] = pd.Series(dtype=object)

    if not boxes.empty:
        for col in ("x", "y", "w", "h", "nx", "ny", "nw", "nh", "confidence"):
            if col not in boxes.columns:
                boxes[col] = np.nan
            boxes[col] = pd.to_numeric(boxes[col], errors="coerce")
        boxes["key"] = boxes["file_name"].map(image_key)
        boxes["class_name"] = boxes["class_name"].astype(str)
        # image sizes -> box fractions (and the reverse), using whichever is known
        dims = images.set_index("uid")[["width", "height"]]
        w = boxes["uid"].map(dims["width"])
        h = boxes["uid"].map(dims["height"])
        need_n = boxes["nw"].isna() & boxes["w"].notna() & w.notna()
        for src, dst, dim in (("x", "nx", w), ("y", "ny", h), ("w", "nw", w), ("h", "nh", h)):
            boxes.loc[need_n, dst] = boxes.loc[need_n, src] / dim[need_n]
        need_p = boxes["w"].isna() & boxes["nw"].notna() & w.notna()
        for src, dst, dim in (("nx", "x", w), ("ny", "y", h), ("nw", "w", w), ("nh", "h", h)):
            boxes.loc[need_p, dst] = boxes.loc[need_p, src] * dim[need_p]
        dec = {n: decode_class(n) for n in boxes["class_name"].unique()}
        for field in ("family", "object", "material", "color", "incidence", "event", "component"):
            boxes[field] = boxes["class_name"].map(lambda n, f=field: dec[n][f])
        if "split" not in boxes.columns or boxes["split"].isna().all():
            boxes["split"] = boxes["uid"].map(images.set_index("uid")["split"]) if not images.empty else None
        else:
            fill = boxes["uid"].map(images.set_index("uid")["split"]) if not images.empty else None
            boxes["split"] = boxes["split"].where(boxes["split"].notna(), fill)
        # Images without width/height can borrow from a sibling source with the same key (e.g. COCO + Excel).
        ds.class_names = list(dict.fromkeys(ds.class_names + sorted(boxes["class_name"].unique())))
    ds.images, ds.boxes = images, boxes
    _count_boxes_per_image(ds)


def _count_boxes_per_image(ds: Dataset) -> None:
    if ds.images.empty:
        return
    counts = ds.boxes.groupby("uid").size() if not ds.boxes.empty else pd.Series(dtype=int)
    ds.images["n_boxes"] = ds.images["uid"].map(counts).fillna(0).astype(int)


# -------------------------------------------------------------------- join ---

def _join_tables(ds: Dataset, parsed: list[tuple[Parsed, SourceReport]]) -> None:
    metas = {}
    for p, _ in parsed:
        metas.update(p.table_meta)
    images = ds.images

    for name, df in list(ds.tables.items()):
        meta = metas.get(name, {})
        df = df.copy()
        ds.profiles[name] = profile_table(df)
        if meta.get("role") != "image_meta" or meta.get("file_col") is None:
            continue
        fcol = meta["file_col"]
        df["key"] = df[fcol].map(image_key)
        df = df[df["key"] != ""]
        # create images from the table when nothing else described the images
        if images.empty:
            uniq = df.drop_duplicates("key")
            images = pd.DataFrame({
                "uid": [f"t:{k}" for k in uniq["key"]], "image_id": None, "file_name": uniq[fcol].astype(str).values,
                "key": uniq["key"].values, "width": np.nan, "height": np.nan, "split": None, "source": name,
            })
            ds.images = images
            _count_boxes_per_image(ds)

        keys = set(images["key"])
        squash = {squash_key(k): k for k in keys}
        table_keys = df["key"].map(lambda k: k if k in keys else squash.get(squash_key(k), k))
        df["key"] = table_keys
        matched_rows = table_keys.isin(keys)
        matched = int(table_keys[matched_rows].nunique())
        total = int(df["key"].nunique())
        unique = not df["key"].duplicated().any()
        unmatched = sorted(set(table_keys[~matched_rows]))[:5]
        rep = JoinReport(name, fcol, matched, total, "kept as separate table", unmatched)
        if unique and matched:
            add_cols = [c for c in df.columns if c not in (fcol, "key")]
            rename = {}
            for c in add_cols:
                new = c
                if new in images.columns:
                    new = f"{c} ({os.path.basename(name).rsplit('.', 1)[0][:18]})"
                rename[c] = new
            sub = df.drop(columns=[fcol]).rename(columns=rename).drop_duplicates("key")
            before = set(images.columns)
            images = images.merge(sub, on="key", how="left")
            rep.mode = "merged into images"
            rep.columns_added = [c for c in images.columns if c not in before]
            ds.images = images
        elif not unique:
            rep.mode = "kept as separate table (several rows per image)"
        ds.tables[name] = df
        ds.profiles[name] = profile_table(df)
        ds.joins.append(rep)
    ds.images = images
    if not images.empty:
        ds.profiles["images"] = profile_table(images.drop(columns=[c for c in ("uid", "key", "source") if c in images.columns]))
    if not ds.boxes.empty:
        ds.profiles["boxes"] = profile_table(ds.boxes[[c for c in ds.boxes.columns if c not in ("uid", "key")]])
