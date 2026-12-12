"""Work out what each spreadsheet / CSV column means.

Roles: file, id, class, split, confidence, date, image_dim, bbox, numeric,
boolean, category, text, empty. Names are matched loosely ("File Name",
"filename" and "image_path" are all a file column), but a name alone is never
trusted: values are checked too.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .model import ColumnProfile
from .names import looks_like_image_name, normalize_split


def norm_col(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


FILE_NAMES = {
    "file", "filename", "filepath", "imagefile", "imagename", "image", "img", "imgname", "imagepath",
    "imgpath", "photo", "picture", "path", "fname", "imagefilename", "filenames", "images", "sample",
    "samplename", "pic", "imagefn",
}
ID_NAMES = {"id", "imageid", "imgid", "uid", "sampleid", "photoid", "recordid", "index"}
CLASS_NAMES = {
    "class", "classname", "label", "labels", "category", "categoryname", "cls", "object", "objectname",
    "type", "classlabel", "name", "tag",
}
SPLIT_NAMES = {"split", "set", "subset", "partition", "dataset", "fold"}
CONF_NAMES = {"confidence", "conf", "score", "probability", "prob"}
DIM_W = {"imagewidth", "imgwidth", "imgw", "imagew", "pagewidth", "widthpx", "imwidth"}
DIM_H = {"imageheight", "imgheight", "imgh", "imageh", "pageheight", "heightpx", "imheight"}
DATE_HINTS = ("date", "time", "timestamp", "created", "labeledat", "capturedat", "taken", "updated", "when")
BOX_SINGLE = {"bbox", "box", "boundingbox", "bndbox", "rect", "rectangle", "bboxes", "boxes", "bounds"}


@dataclass
class BoxSpec:
    mode: str  # "xyxy" | "xywh" | "cxcywh" | "json"
    cols: tuple
    normalized: bool = False
    image_dims: tuple | None = None  # (width_col, height_col)


def _first(cols: dict[str, str], *names):
    for n in names:
        if n in cols:
            return cols[n]
    return None


def detect_bbox(df: pd.DataFrame) -> BoxSpec | None:
    cols = {norm_col(c): c for c in df.columns}
    dims = None
    wc = next((cols[n] for n in cols if n in DIM_W), None)
    hc = next((cols[n] for n in cols if n in DIM_H), None)
    if wc and hc:
        dims = (wc, hc)

    spec = None
    xyxy = [
        ("xmin", "ymin", "xmax", "ymax"), ("x1", "y1", "x2", "y2"), ("left", "top", "right", "bottom"),
        ("bboxxmin", "bboxymin", "bboxxmax", "bboxymax"), ("boxxmin", "boxymin", "boxxmax", "boxymax"),
        ("minx", "miny", "maxx", "maxy"),
    ]
    for names in xyxy:
        if all(n in cols for n in names):
            spec = BoxSpec("xyxy", tuple(cols[n] for n in names))
            break
    if spec is None:
        xywh = [
            ("x", "y", "w", "h"), ("x", "y", "width", "height"), ("left", "top", "width", "height"),
            ("xmin", "ymin", "w", "h"), ("xmin", "ymin", "width", "height"),
            ("bboxx", "bboxy", "bboxw", "bboxh"), ("bboxx", "bboxy", "bboxwidth", "bboxheight"),
            ("boxx", "boxy", "boxw", "boxh"), ("boxx", "boxy", "boxwidth", "boxheight"),
        ]
        for names in xywh:
            if all(n in cols for n in names):
                spec = BoxSpec("xywh", tuple(cols[n] for n in names))
                break
    if spec is None:
        cxy = [
            ("xcenter", "ycenter", "width", "height"), ("cx", "cy", "w", "h"), ("xc", "yc", "w", "h"),
            ("centerx", "centery", "width", "height"), ("xcenter", "ycenter", "w", "h"),
        ]
        for names in cxy:
            if all(n in cols for n in names):
                spec = BoxSpec("cxcywh", tuple(cols[n] for n in names))
                break
    if spec is None:
        for n in BOX_SINGLE:
            if n in cols:
                col = df[cols[n]].dropna()
                if len(col) and col.map(lambda v: parse_box_value(v) is not None).mean() > 0.8:
                    spec = BoxSpec("json", (cols[n],))
                    break
    if spec is None:
        return None

    nums = [c for c in spec.cols if spec.mode != "json"]
    if nums:
        vals = pd.concat([pd.to_numeric(df[c], errors="coerce") for c in nums])
        vals = vals.dropna()
        spec.normalized = bool(len(vals)) and vals.min() >= 0 and vals.max() <= 1.0001
    # "width"/"height" are image dims only when the box itself is not described by them
    if dims is None and spec.mode == "xyxy" and "width" in cols and "height" in cols:
        dims = (cols["width"], cols["height"])
    if spec.mode != "xyxy" and dims is not None and set(dims) & set(spec.cols):
        dims = None
    spec.image_dims = dims
    return spec


def parse_box_value(v):
    """'[1, 2, 30, 40]', '1 2 30 40', [1,2,30,40] or {'x':..,'y':..,'width':..,'height':..} -> [x,y,w,h]."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, str):
        s = v.strip()
        try:
            if s.startswith(("[", "{")):
                v = json.loads(s)
            else:
                v = [float(t) for t in re.split(r"[,\s;]+", s) if t]
        except (ValueError, json.JSONDecodeError):
            return None
    if isinstance(v, dict):
        low = {str(k).lower(): x for k, x in v.items()}
        try:
            return [
                float(low.get("x", low.get("left", low.get("xmin")))),
                float(low.get("y", low.get("top", low.get("ymin")))),
                float(low.get("width", low.get("w"))),
                float(low.get("height", low.get("h"))),
            ]
        except (TypeError, ValueError):
            return None
    if isinstance(v, (list, tuple)) and len(v) == 4:
        try:
            return [float(t) for t in v]
        except (TypeError, ValueError):
            return None
    return None


def coerce_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Turn text columns into numbers / dates where nearly every value agrees."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if s.dtype != object and not pd.api.types.is_string_dtype(s):
            continue
        s = s.map(lambda v: v.strip() if isinstance(v, str) else v).replace("", np.nan)
        nonnull = s.dropna()
        if nonnull.empty:
            out[col] = s
            continue
        if nonnull.map(lambda v: isinstance(v, (datetime, date, pd.Timestamp))).all():
            out[col] = pd.to_datetime(s, errors="coerce")
            continue
        num = pd.to_numeric(nonnull.map(lambda v: str(v).replace(",", "") if isinstance(v, str) else v), errors="coerce")
        if num.notna().mean() >= 0.95 and not _is_zero_padded(nonnull):
            out[col] = pd.to_numeric(s.map(lambda v: str(v).replace(",", "") if isinstance(v, str) else v), errors="coerce")
            continue
        hinted = any(h in norm_col(col) for h in DATE_HINTS)
        if hinted and nonnull.map(lambda v: isinstance(v, str)).all():
            parsed = pd.to_datetime(nonnull, errors="coerce", utc=False, format="mixed")
            if parsed.notna().mean() >= 0.9:
                out[col] = pd.to_datetime(s, errors="coerce", format="mixed")
                continue
        out[col] = s
    return out


def _is_zero_padded(values: pd.Series) -> bool:
    """'0012' is an identifier, not the number 12."""
    sample = values.astype(str).head(200)
    return bool((sample.str.len() > 1).any() and sample.str.match(r"^0\d+$").mean() > 0.5)


def _name_role(col: str) -> str | None:
    n = norm_col(col)
    if n in FILE_NAMES:
        return "file"
    if n in SPLIT_NAMES:
        return "split"
    if n in CONF_NAMES:
        return "confidence"
    if n in DIM_W or n in DIM_H:
        return "image_dim"
    if n in ID_NAMES or n.endswith("id") and n not in ("valid", "paid"):
        return "id"
    if n in CLASS_NAMES:
        return "class"
    return None


def profile_table(df: pd.DataFrame, bbox: BoxSpec | None = None) -> list[ColumnProfile]:
    out: list[ColumnProfile] = []
    bbox_cols = set(bbox.cols) if bbox else set()
    n = len(df)
    for col in df.columns:
        s = df[col]
        nonnull = s.dropna()
        n_unique = int(nonnull.nunique()) if len(nonnull) else 0
        dtype = str(s.dtype)
        role = _decide_role(col, s, nonnull, n_unique, n, bbox_cols, bbox)
        prof = ColumnProfile(str(col), role, dtype, n_unique, int(s.isna().sum()), n)
        if len(nonnull):
            prof.sample = [_short(v) for v in nonnull.drop_duplicates().head(4).tolist()]
        if role in ("numeric", "confidence", "bbox", "image_dim") and pd.api.types.is_numeric_dtype(s) and len(nonnull):
            prof.minimum, prof.maximum, prof.mean = float(nonnull.min()), float(nonnull.max()), float(nonnull.mean())
        out.append(prof)
    return out


def _short(v):
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d %H:%M")
    if isinstance(v, float) and v.is_integer():
        return int(v)
    s = str(v)
    return s if len(s) <= 40 else s[:39] + "…"


def _decide_role(col, s, nonnull, n_unique, n, bbox_cols, bbox) -> str:
    if len(nonnull) == 0:
        return "empty"
    if col in bbox_cols:
        return "bbox"
    if bbox and bbox.image_dims and col in bbox.image_dims:
        return "image_dim"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    by_name = _name_role(col)
    is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    if by_name == "file":
        if is_num or nonnull.astype(str).map(looks_like_image_name).mean() > 0.5 or n_unique > 1:
            return "file"
    elif by_name == "split":
        if nonnull.map(normalize_split).notna().mean() > 0.8:
            return "split"
    elif by_name == "confidence" and is_num and nonnull.between(0, 1.0001).mean() > 0.95:
        return "confidence"
    elif by_name == "image_dim" and is_num:
        return "image_dim"
    elif by_name == "id":
        if n_unique > 1 or n == 1:
            return "id"
    elif by_name == "class" and not is_num:
        return "class"
    if not by_name and not is_num and nonnull.astype(str).head(200).map(looks_like_image_name).mean() > 0.6:
        return "file"
    if pd.api.types.is_bool_dtype(s) or set(map(str, nonnull.unique()[:5])) <= {"0", "1", "True", "False", "true", "false", "yes", "no", "Yes", "No", "0.0", "1.0"} and n_unique <= 2:
        return "boolean"
    if is_num:
        return "category" if n_unique <= 6 and n_unique < n * 0.2 and (nonnull % 1 == 0).all() and n >= 30 else "numeric"
    limit = max(20, int(0.05 * n))
    if n_unique <= limit or n_unique <= 2:
        return "category"
    return "text"


def pick(profiles: list[ColumnProfile], role: str) -> list[str]:
    return [p.name for p in profiles if p.role == role]
