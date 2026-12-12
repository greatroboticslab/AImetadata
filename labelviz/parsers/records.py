"""Generic JSON / JSONL records, including model-output style nesting.

[{"file": "a.jpg", "tool": "x"}, ...]                      -> a table of image information
[{"image": "a.jpg", "predictions": [{"x","y","width","height","class","confidence"}]}]
                                                             -> boxes (Roboflow inference output)
"""
from __future__ import annotations

import json

import pandas as pd

from ..columns import coerce_columns
from ..model import Parsed
from .tabular import parse_frame

NESTED_KEYS = ("predictions", "annotations", "objects", "boxes", "detections", "labels", "shapes", "regions")


def to_records(data) -> list[dict] | None:
    """Find the list of record-dicts inside whatever JSON we were given."""
    if isinstance(data, list):
        return data if data and all(isinstance(i, dict) for i in data[:20]) else None
    if isinstance(data, dict):
        for key in ("samples", "records", "items", "results", "data", "rows", "images", "entries"):
            v = data.get(key)
            if isinstance(v, list) and v and all(isinstance(i, dict) for i in v[:20]):
                return v
        best = [v for v in data.values() if isinstance(v, list) and v and all(isinstance(i, dict) for i in v[:20])]
        if best:
            return max(best, key=len)
        if all(isinstance(v, (str, int, float, bool, type(None))) for v in data.values()):
            return [data]
    return None


def read_jsonl(text: str) -> list:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _flatten(rec: dict, prefix: str = "") -> dict:
    flat = {}
    for k, v in rec.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(_flatten(v, key + "."))
        elif isinstance(v, (list, tuple)):
            flat[key] = json.dumps(v) if v and not all(isinstance(i, (str, int, float)) for i in v) else ", ".join(map(str, v))
        else:
            flat[key] = v
    return flat


def parse_records(records: list[dict], label: str) -> Parsed:
    nested = next((k for k in NESTED_KEYS if any(isinstance(r.get(k), list) and r.get(k) and isinstance(r[k][0], dict) for r in records[:50])), None)
    rows = []
    if nested:
        for r in records:
            parent = {k: v for k, v in _flatten({k: v for k, v in r.items() if k != nested}).items()}
            kids = r.get(nested) or []
            if not kids:
                rows.append(parent)
            for kid in kids:
                if not isinstance(kid, dict):
                    continue
                kid = _flatten(kid)
                # Roboflow inference output: x,y are the box *centre* and there is a confidence/class_id
                if {"x", "y", "width", "height"} <= kid.keys() and ("confidence" in kid or "class_id" in kid):
                    kid["xcenter"], kid["ycenter"] = kid.pop("x"), kid.pop("y")
                row = dict(parent)
                row.update(kid if "class" in kid or "label" in kid else {f"{nested}.{k}": v for k, v in kid.items()})
                rows.append(row)
    else:
        rows = [_flatten(r) for r in records]
    df = coerce_columns(pd.DataFrame(rows).astype(object).where(lambda d: d.notna(), None))
    out = parse_frame(df, label)
    out.kind = f"JSON records ({out.kind.lower()})"
    return out
