"""Plain-language summary of what was found, plus HTML / Excel / CSV export."""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import charts
from .checks import _pl
from .model import ColumnProfile, Dataset

ROLE_WORDS = {
    "file": "image file name", "id": "identifier", "class": "class / label", "split": "train / valid / test",
    "confidence": "confidence score", "date": "date / time", "image_dim": "image size", "bbox": "box coordinate",
    "numeric": "number", "boolean": "yes / no", "category": "category", "text": "free text", "empty": "empty",
}


def headline(ds: Dataset) -> str:
    c = ds.counts()
    if ds.is_empty:
        return "Nothing readable was found."
    parts = []
    if c["images"]:
        parts.append(f"{c['images']:,} images")
    if c["boxes"]:
        parts.append(f"{c['boxes']:,} boxes in {c['classes']} classes")
    if c["tables"] and not parts:
        parts.append(f"{c['tables']} tables")
    text = "Found " + " with ".join(parts) + "."
    if not ds.images.empty and ds.images["split"].notna().any():
        sp = ds.images["split"].value_counts(normalize=True)
        text += " Split: " + ", ".join(f"{v:.0%} {k}" for k, v in sp.items()) + "."
    return text


def describe(ds: Dataset) -> list[tuple[str, list[str]]]:
    """Sections of plain sentences: what each file was taken to be, and how things were joined."""
    out: list[tuple[str, list[str]]] = []
    rf = ds.info.get("roboflow") or {}
    proj = ds.info.get("project") or rf.get("project")
    if rf or proj:
        lines = []
        if proj:
            lines.append(f"Roboflow project: {proj}" + (f", version {rf['version']}" if rf.get("version") else "") + ".")
        if rf.get("exported"):
            lines.append(f"Exported {rf['exported']}.")
        if rf.get("url"):
            lines.append(f"Project page: {rf['url']}")
        if rf.get("images_declared") and ds.counts()["images"] and rf["images_declared"] != ds.counts()["images"]:
            lines.append(f"The README says {rf['images_declared']:,} images but {ds.counts()['images']:,} were loaded.")
        for step in rf.get("steps", []):
            lines.append(f"Preprocessing: {step}")
        out.append(("Roboflow export", lines))

    src = []
    for s in ds.sources:
        mark = "" if s.ok else "Could not read: "
        if s.skipped:
            mark = "Skipped (repeat): "
        src.append(f"{mark}{s.name}: {s.kind}" + (f" ({s.detail})" if s.detail else ""))
        src += [f"    note: {n}" for n in s.notes]
    if src:
        out.append(("Files and what they were taken to be", src))

    if ds.has_boxes:
        fam = ds.boxes.groupby("family")["class_name"].nunique()
        lines = []
        if set(fam.index) - {"other"}:
            bits = []
            if "laser" in fam:
                bits.append(f"{_pl(int(fam['laser']), 'laser event class')} (las_…)")
            if "object" in fam:
                objs = ds.boxes["object"].nunique()
                bits.append(f"{_pl(int(fam['object']), 'object class')} (obj_…, {_pl(objs, 'different object')})")
            if "component" in fam:
                bits.append(_pl(int(fam["component"]), "component class"))
            if "other" in fam:
                bits.append(_pl(int(fam["other"]), "other class"))
            lines.append("Class names follow the Laser Labeler naming pattern: " + ", ".join(bits) + ".")
            lines.append("Object, material, colour and incidence were read out of the names and can be charted.")
        else:
            lines.append(f"{_pl(int(ds.boxes['class_name'].nunique()), 'plain class name')} (no special naming pattern).")
        if ds.metric_columns:
            lines.append(f"{len(ds.metric_columns)} measurement columns found: " + ", ".join(c[2:] for c in ds.metric_columns[:10]) + ("…" if len(ds.metric_columns) > 10 else "") + ".")
        if not ds.has_geometry:
            lines.append("These files carry no box coordinates, so size and position charts are unavailable.")
        out.append(("Classes", lines))

    if ds.joins:
        lines = []
        for j in ds.joins:
            lines.append(f"{j.table}: matched {j.matched} of {j.total} file names ({j.fraction:.0%}) via column '{j.on}'; {j.mode}."
                         + (f" Added: {', '.join(j.columns_added[:8])}{'…' if len(j.columns_added) > 8 else ''}." if j.columns_added else ""))
        out.append(("How your tables were joined to the images", lines))
    return out


def column_rows(ds: Dataset) -> list[dict]:
    rows = []
    file_tables = [t for t in ds.profiles if t not in ("images", "boxes")]
    for table, profs in ds.profiles.items():
        if table in ("images", "boxes") and file_tables:
            continue  # their columns are already listed under the files they came from
        for p in profs:
            if p.name == "key":
                continue
            rows.append({
                "table": table, "column": p.name, "understood as": ROLE_WORDS.get(p.role, p.role),
                "type": p.dtype, "distinct": p.n_unique, "missing": f"{p.missing_fraction:.0%}",
                "examples": ", ".join(map(str, p.sample[:3])),
            })
    return rows


# -------------------------------------------------------------------- HTML ---

CSS = """
:root{color-scheme:light dark;--bg:#fff;--fg:#191919;--mut:#666;--line:#e4e4e4;--card:#fafafa;--warn:#b25c00;--err:#c0292a}
@media (prefers-color-scheme:dark){:root{--bg:#191919;--fg:#efefef;--mut:#9c9c9c;--line:#333;--card:#222}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:28px 16px 60px}
h1{font-size:1.6rem;margin:.2em 0}h2{font-size:1.15rem;margin:1.8em 0 .5em;border-bottom:1px solid var(--line);padding-bottom:.3em}
h3{font-size:.95rem;margin:1.4em 0 .3em;color:var(--mut);font-weight:600}
.lead{color:var(--mut)}ul{padding-left:1.1em}li{margin:.15em 0}
.stats{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0}.stat{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 16px;min-width:110px}
.stat b{display:block;font-size:1.5rem}.stat span{color:var(--mut);font-size:.8rem}
.issue{padding:6px 10px;border-left:3px solid var(--line);margin:6px 0;background:var(--card)}.issue.warn{border-color:var(--warn)}.issue.error{border-color:var(--err)}
.tag{font-weight:600;text-transform:uppercase;font-size:.7rem;margin-right:6px}
img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:6px;background:#fff}
table{border-collapse:collapse;width:100%;font-size:.85rem}th,td{border-bottom:1px solid var(--line);padding:4px 8px;text-align:left;vertical-align:top}
pre{white-space:pre-wrap}.hint{color:var(--mut);font-size:.85rem;margin:.2em 0 1em}
"""


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor=fig.get_facecolor())
    return base64.b64encode(buf.getvalue()).decode()


def _e(s) -> str:
    return html.escape(str(s))


def html_report(ds: Dataset, title: str = "Label data report") -> str:
    theme = charts.LIGHT
    c = ds.counts()
    parts = [f"<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>{_e(title)}</title><style>{CSS}</style><main>",
             f"<h1>{_e(title)}</h1><p class='lead'>{_e(headline(ds))} Generated {datetime.now():%Y-%m-%d %H:%M}.</p>",
             "<div class='stats'>" + "".join(f"<div class='stat'><b>{v:,}</b><span>{k}</span></div>" for k, v in c.items() if v) + "</div>"]

    if ds.issues:
        parts.append("<h2>Things to check</h2>")
        for i in ds.issues:
            ex = f" <span class='lead'>e.g. {_e(', '.join(i.examples))}</span>" if i.examples else ""
            parts.append(f"<div class='issue {i.level}'><span class='tag'>{_e(i.level)}</span>{_e(i.message)}{ex}</div>")

    parts.append("<h2>What was found</h2>")
    for heading, lines in describe(ds):
        parts.append(f"<h3>{_e(heading)}</h3><ul>" + "".join(f"<li>{_e(l)}</li>" for l in lines) + "</ul>")

    rows = column_rows(ds)
    if rows:
        parts.append("<h3>Columns and what each was understood as</h3><table><tr>" + "".join(f"<th>{_e(k)}</th>" for k in rows[0]) + "</tr>"
                     + "".join("<tr>" + "".join(f"<td>{_e(v)}</td>" for v in r.values()) + "</tr>" for r in rows) + "</table>")

    names = {"overview": "Overview", "classes": "Classes", "boxes": "Boxes", "attributes": "Attributes and metadata"}
    specs = charts.gallery(ds)
    for group, label in names.items():
        sel = [s for s in specs if s.group == group]
        if not sel:
            continue
        parts.append(f"<h2>{label}</h2>")
        last = None
        for sp in sel:
            if sp.section and sp.section != last:
                parts.append(f"<h3>{_e(sp.section)}</h3>")
                last = sp.section
            fig = charts.build_safely(sp, ds, theme)
            parts.append(f"<img alt='{_e(sp.title)}' src='data:image/png;base64,{_png(fig)}'>")
            if sp.hint:
                parts.append(f"<p class='hint'>{_e(sp.hint)}</p>")
    parts.append("</main>")
    return "".join(parts)


# ----------------------------------------------------------- Excel / CSV ---

def _excel_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Strip anything that would start a spreadsheet formula, and drop time zones Excel refuses."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]) and getattr(out[col].dt, "tz", None) is not None:
            out[col] = out[col].dt.tz_localize(None)
        elif out[col].dtype == object or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].map(lambda v: "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@") and len(v) > 1 else v)
    return out


def export_excel(ds: Dataset, path: str | Path) -> Path:
    path = Path(path)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        summary = pd.DataFrame({"": [headline(ds)] + [f"[{i.level}] {i.message}" for i in ds.issues]})
        summary.to_excel(xw, sheet_name="Summary", index=False)
        if ds.has_boxes:
            cc = ds.boxes.groupby(["class_name", "family"]).size().rename("boxes").reset_index().sort_values("boxes", ascending=False)
            _excel_safe(cc).to_excel(xw, sheet_name="Class counts", index=False)
        if not ds.images.empty:
            _excel_safe(ds.images.drop(columns=["uid"], errors="ignore")).to_excel(xw, sheet_name="Images", index=False)
        if ds.has_boxes:
            _excel_safe(ds.boxes.drop(columns=["uid"], errors="ignore")).to_excel(xw, sheet_name="Boxes", index=False)
        for i, (name, df) in enumerate(ds.tables.items()):
            _excel_safe(df).to_excel(xw, sheet_name=f"Table {i + 1}"[:31], index=False)
    return path


def export_csvs(ds: Dataset, folder: str | Path) -> list[Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, df in (("images.csv", ds.images), ("boxes.csv", ds.boxes)):
        if not df.empty:
            p = folder / name
            _excel_safe(df.drop(columns=["uid"], errors="ignore")).to_csv(p, index=False)
            written.append(p)
    return written
