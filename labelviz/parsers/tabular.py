"""CSV, TSV and Excel files, plus any JSON that is really a table.

A table can be one of three things, decided from its columns:

* annotations  : a file column, a class column and box coordinates (Roboflow CSV,
                 an Excel export of boxes, ...). Becomes images + boxes.
* per-box rows : a file column and a class column but no coordinates (Laser
                 Labeler's measurements.csv). Becomes boxes without geometry.
* image info   : a file column only (an Excel sheet of lighting, operator, material...).
                 Kept as a table and joined onto the images by file name.
Anything else is kept as a plain table for the Explore tab.
"""
from __future__ import annotations

import csv
import io
import zipfile
from datetime import date, datetime

import numpy as np
import pandas as pd

from ..columns import BoxSpec, coerce_columns, detect_bbox, norm_col, parse_box_value, pick, profile_table
from ..model import Parsed
from ..names import normalize_split
from . import box_row  # noqa: F401  (re-exported for symmetry)

MAX_EXCEL_UNCOMPRESSED = 1_500_000_000
NOT_METRICS = {"order", "index", "row", "no", "number", "num", "boxid", "id", "cameraid", "imageid", "frame"}


# ---------------------------------------------------------------- reading ---

def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def read_csv_bytes(data: bytes) -> pd.DataFrame:
    text = _decode(data)
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delim = dialect.delimiter
    except csv.Error:
        delim = ","
    rows = list(csv.reader(io.StringIO(text), delimiter=delim))
    return _clean_grid(pd.DataFrame(_pad(rows), dtype=object))


def _pad(rows: list[list]) -> list[list]:
    width = max((len(r) for r in rows), default=0)
    return [r + [None] * (width - len(r)) for r in rows]


def read_excel_sheets(data: bytes) -> dict[str, pd.DataFrame]:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            if sum(i.file_size for i in zf.infolist()) > MAX_EXCEL_UNCOMPRESSED:
                raise ValueError("workbook expands to more than 1.5 GB; refusing to open it")
    except zipfile.BadZipFile as exc:
        raise ValueError("not a valid .xlsx file (old .xls files are not supported; save as .xlsx)") from exc
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, dtype=object, engine="openpyxl")
    out = {}
    for name, raw in sheets.items():
        df = _clean_grid(raw)
        if df is not None and not df.empty:
            out[str(name)] = df
    return out


def _clean_grid(raw: pd.DataFrame) -> pd.DataFrame | None:
    """Find the header row (titles and blank rows above it are common) and build a typed frame."""
    raw = raw.replace(r"^\s*$", np.nan, regex=True) if raw.size < 2_000_000 else raw
    raw = raw.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if raw.empty:
        return None
    window = raw.head(30)
    counts = window.notna().sum(axis=1)
    widest = int(counts.max())
    header_at = 0
    for i in range(len(window)):
        vals = window.iloc[i].dropna()
        if len(vals) < max(1, int(0.6 * widest)):
            continue
        if vals.map(lambda v: isinstance(v, str)).mean() >= 0.7:
            header_at = i
            break
    names, seen = [], {}
    for j, v in enumerate(raw.iloc[header_at]):
        base = str(v).strip() if isinstance(v, (str, int, float)) and not (isinstance(v, float) and np.isnan(v)) else f"column {j + 1}"
        if isinstance(v, (datetime, date)):
            base = str(v)
        k = seen.get(base, 0)
        seen[base] = k + 1
        names.append(base if k == 0 else f"{base}_{k + 1}")
    body = raw.iloc[header_at + 1:].reset_index(drop=True)
    body.columns = names
    body = body.dropna(how="all")
    if body.empty:
        return None
    body.attrs["header_row"] = header_at + 1
    return coerce_columns(body.reset_index(drop=True))


# ---------------------------------------------------------------- parsing ---

def _class_col(profiles) -> str | None:
    cands = pick(profiles, "class")
    for pref in ("class", "classname", "label", "category", "categoryname", "cls", "object"):
        for c in cands:
            if norm_col(c) == pref:
                return c
    return cands[0] if cands else None


def _box_geometry(df: pd.DataFrame, spec: BoxSpec):
    """Return x, y, w, h Series, in pixels or (if normalized) fractions."""
    if spec.mode == "json":
        parsed = df[spec.cols[0]].map(parse_box_value)
        arr = np.array([p if p is not None else [np.nan] * 4 for p in parsed], dtype=float).reshape(-1, 4)
        return tuple(pd.Series(arr[:, i], index=df.index) for i in range(4))
    a, b, c, d = (pd.to_numeric(df[col], errors="coerce") for col in spec.cols)
    if spec.mode == "xyxy":
        return a, b, c - a, d - b
    if spec.mode == "cxcywh":
        return a - c / 2, b - d / 2, c, d
    return a, b, c, d


def parse_frame(df: pd.DataFrame, name: str, split_hint: str | None = None) -> Parsed:
    bbox = detect_bbox(df)
    profiles = profile_table(df, bbox)
    files = pick(profiles, "file")
    file_col = files[0] if files else None
    cls_col = _class_col(profiles)
    split_cols = pick(profiles, "split")
    conf_cols = pick(profiles, "confidence")
    id_cols = pick(profiles, "id")

    out = Parsed("Table", name)
    out.info["profiles"] = {name: profiles}
    consumed = set()

    if file_col is not None and bbox is not None:
        out.kind = "Table of boxes"
        consumed |= {file_col, *bbox.cols}
        if cls_col:
            consumed.add(cls_col)
        if bbox.image_dims:
            consumed |= set(bbox.image_dims)
        for c in split_cols[:1] + conf_cols[:1]:
            consumed.add(c)
        x, y, w, h = _box_geometry(df, bbox)
        iw = ih = None
        if bbox.image_dims:
            iw = pd.to_numeric(df[bbox.image_dims[0]], errors="coerce")
            ih = pd.to_numeric(df[bbox.image_dims[1]], errors="coerce")
        frame = pd.DataFrame({
            "file_name": df[file_col].map(lambda v: None if pd.isna(v) else str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)),
            "class_name": df[cls_col].astype(object).where(df[cls_col].notna(), "object").astype(str) if cls_col else "object",
            "split": df[split_cols[0]].map(normalize_split) if split_cols else split_hint,
            "confidence": pd.to_numeric(df[conf_cols[0]], errors="coerce") if conf_cols else np.nan,
        })
        if bbox.normalized:
            frame["nx"], frame["ny"], frame["nw"], frame["nh"] = x, y, w, h
            if iw is not None:
                frame["x"], frame["y"], frame["w"], frame["h"] = x * iw, y * ih, w * iw, h * ih
        else:
            frame["x"], frame["y"], frame["w"], frame["h"] = x, y, w, h
            if iw is not None:
                frame["nx"], frame["ny"], frame["nw"], frame["nh"] = x / iw, y / ih, w / iw, h / ih
        _add_extras(frame, df, profiles, consumed | set(id_cols))
        frame = frame[frame["file_name"].notna()]
        out.boxes = frame.to_dict("records")
        imgs = frame.groupby("file_name", sort=False).agg(split=("split", "first")).reset_index()
        if iw is not None:
            dims = pd.DataFrame({"file_name": frame["file_name"], "width": iw.reindex(frame.index), "height": ih.reindex(frame.index)})
            dims = dims.groupby("file_name", sort=False).first().reset_index()
            imgs = imgs.merge(dims, on="file_name", how="left")
        out.images = imgs.to_dict("records")
        out.class_names = sorted(frame["class_name"].unique())
        out.detail = (
            f"{len(out.images)} images, {len(out.boxes)} boxes; "
            f"file = '{file_col}', class = '{cls_col or '(none, all boxes called object)'}', "
            f"boxes = {bbox.mode}{' (fractions)' if bbox.normalized else ''}"
        )
        return out

    if file_col is not None and cls_col is not None and (
        any(norm_col(c) in ("boxid", "annotationid", "objectid") for c in df.columns)
        or df[file_col].duplicated().mean() > 0.3
    ):
        out.kind = "Table of per-box rows"
        consumed |= {file_col, cls_col, *split_cols[:1], *conf_cols[:1]}
        frame = pd.DataFrame({
            "file_name": df[file_col].map(lambda v: None if pd.isna(v) else str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)),
            "class_name": df[cls_col].astype(str),
            "split": df[split_cols[0]].map(normalize_split) if split_cols else split_hint,
            "confidence": pd.to_numeric(df[conf_cols[0]], errors="coerce") if conf_cols else np.nan,
        })
        for c in ("x", "y", "w", "h", "nx", "ny", "nw", "nh"):
            frame[c] = np.nan
        _add_extras(frame, df, profiles, consumed)
        frame = frame[frame["file_name"].notna()]
        out.boxes = frame.to_dict("records")
        out.images = [{"file_name": f, "width": np.nan, "height": np.nan, "split": split_hint} for f in frame["file_name"].unique()]
        out.class_names = sorted(frame["class_name"].unique())
        out.detail = f"{len(out.boxes)} rows, one per box, with no coordinates (numbers kept as measurements)"
        return out

    if file_col is not None:
        out.kind = "Table of image information"
        out.tables[name] = df
        out.table_meta[name] = {"file_col": file_col, "id_col": id_cols[0] if id_cols else None, "role": "image_meta"}
        out.detail = f"{len(df)} rows, {len(df.columns)} columns; files listed in '{file_col}'"
        return out

    out.kind = "Table"
    out.tables[name] = df
    out.table_meta[name] = {"file_col": None, "id_col": id_cols[0] if id_cols else None, "role": "generic"}
    out.detail = f"{len(df)} rows, {len(df.columns)} columns; no image file column found, kept for the Explore tab"
    return out


def _add_extras(frame: pd.DataFrame, df: pd.DataFrame, profiles, consumed: set) -> None:
    taken = set(frame.columns)
    role = {p.name: p.role for p in profiles}
    for col in df.columns:
        if col in consumed or role.get(col) == "empty":
            continue
        s = df[col]
        label = str(col)
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and norm_col(col) not in NOT_METRICS and role.get(col) not in ("id", "boolean"):
            new = "m_" + label
        else:
            new = label if label not in taken else f"{label}_2"
        if new in taken:
            continue
        frame[new] = s.values
        taken.add(new)
