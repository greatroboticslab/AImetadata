"""Plain-language sanity checks on a loaded dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import Dataset, Issue

THIN_CLASS = 10


def _pl(n: int, word: str) -> str:
    """'1 box', '2 boxes', '1 class', '3 classes'."""
    if n == 1:
        return f"1 {word}"
    return f"{n:,} {word}es" if word.endswith(("s", "x")) else f"{n:,} {word}s"


def _ex(values, n: int = 4) -> list[str]:
    return [str(v) for v in list(values)[:n]]


def run(ds: Dataset) -> None:
    issues = ds.issues
    imgs, boxes = ds.images, ds.boxes

    if ds.is_empty:
        issues.append(Issue("error", "empty", "Nothing readable was found in what you opened."))
        return

    if not imgs.empty and not boxes.empty:
        none = imgs[imgs["n_boxes"] == 0]
        if len(none):
            share = len(none) / len(imgs)
            issues.append(Issue(
                "info" if share < 0.3 else "warn", "no_boxes",
                f"{len(none)} of {len(imgs)} images ({share:.0%}) have no boxes. That is normal for background images, "
                "but check it is intended.", len(none), _ex(none["file_name"])))

    if ds.image_files and not imgs.empty:
        listed = set(imgs["file_name"].astype(str).map(lambda s: s.rsplit("/", 1)[-1]))
        missing = sorted(listed - ds.image_files)
        extra = sorted(ds.image_files - listed)
        if missing:
            issues.append(Issue("warn", "missing_images", f"{_pl(len(missing), 'image')} named in the labels {'is' if len(missing) == 1 else 'are'} not in what you opened.", len(missing), _ex(missing)))
        if extra and len(extra) < len(ds.image_files):
            issues.append(Issue("info", "unlabelled_images", f"{_pl(len(extra), 'image file')} {'has' if len(extra) == 1 else 'have'} no label entry.", len(extra), _ex(extra)))

    if not boxes.empty and ds.has_geometry:
        geo = boxes[boxes["w"].notna()]
        zero = geo[(geo["w"] <= 0) | (geo["h"] <= 0)]
        if len(zero):
            issues.append(Issue("error", "zero_boxes", f"{_pl(len(zero), 'box')} {'has' if len(zero) == 1 else 'have'} zero or negative width/height.", len(zero), _ex(zero["file_name"])))
        dims = geo.merge(imgs[["uid", "width", "height"]], on="uid", how="left", suffixes=("", "_img"))
        known = dims[dims["width"].notna() & dims["height"].notna()] if "width" in dims else dims.iloc[0:0]
        if len(known):
            tol = 1.5
            out = known[(known["x"] < -tol) | (known["y"] < -tol) | (known["x"] + known["w"] > known["width"] + tol) | (known["y"] + known["h"] > known["height"] + tol)]
            if len(out):
                issues.append(Issue("warn", "out_of_bounds", f"{_pl(len(out), 'box')} {'reaches' if len(out) == 1 else 'reach'} outside {'its' if len(out) == 1 else 'their'} image.", len(out), _ex(out["file_name"])))
        tiny = geo[(geo["w"] > 0) & (geo["h"] > 0) & (geo["w"] * geo["h"] < 16)]
        if len(tiny):
            issues.append(Issue("info", "tiny_boxes", f"{_pl(len(tiny), 'box')} {'is' if len(tiny) == 1 else 'are'} smaller than 16 pixels in area; may be a slip of the mouse.", len(tiny)))
        dup = geo.duplicated(["uid", "class_name", "x", "y", "w", "h"], keep="first")
        if dup.any():
            issues.append(Issue("warn", "duplicate_boxes", f"{_pl(int(dup.sum()), 'box')} {'is an exact duplicate' if int(dup.sum()) == 1 else 'are exact duplicates'} of another box on the same image.", int(dup.sum())))

    if not boxes.empty:
        counts = boxes["class_name"].value_counts()
        thin = counts[counts < THIN_CLASS]
        if len(thin):
            issues.append(Issue("warn", "thin_classes", f"{_pl(len(thin), 'class')} {'has' if len(thin) == 1 else 'have'} fewer than {THIN_CLASS} boxes, too few to learn from or test on.", len(thin), _ex(f"{k} ({v})" for k, v in thin.items())))
        if len(counts) > 1 and counts.min() > 0:
            ratio = counts.max() / counts.min()
            if ratio >= 10:
                issues.append(Issue("warn", "imbalance", f"The biggest class ({counts.index[0]}, {counts.iloc[0]}) has {ratio:.0f}x more boxes than the smallest ({counts.index[-1]}, {counts.iloc[-1]}).", int(ratio)))
        unused = [c for c in ds.class_names if c not in set(counts.index)]
        if unused:
            issues.append(Issue("info", "unused_classes", f"{_pl(len(unused), 'class')} {'is' if len(unused) == 1 else 'are'} defined but never used.", len(unused), _ex(unused)))

    if not imgs.empty and imgs["split"].notna().any():
        # the same picture in train and test is the classic way to get a fake-good score
        has = imgs[imgs["split"].notna()]
        g = has.groupby("key")["split"].nunique()
        leaks = g[g > 1]
        if len(leaks):
            issues.append(Issue("warn", "split_leak", f"{len(leaks)} pictures appear in more than one of train/valid/test (by file name).", len(leaks), _ex(leaks.index)))
        if imgs["split"].isna().any():
            issues.append(Issue("info", "split_missing", f"{int(imgs['split'].isna().sum())} images have no train/valid/test split.", int(imgs["split"].isna().sum())))

    if not imgs.empty and imgs["key"].duplicated().any() and imgs["split"].nunique() <= 1:
        n = int(imgs["key"].duplicated().sum())
        issues.append(Issue("info", "repeated_names", f"{n} image names repeat across sources or augmentations.", n))

    for j in ds.joins:
        if j.total and j.fraction < 0.9:
            level = "error" if j.fraction < 0.2 else "warn"
            issues.append(Issue(level, "join_partial",
                                f"Only {j.matched} of {j.total} rows in '{j.table}' matched an image by file name "
                                f"({j.fraction:.0%}). Unmatched examples: {', '.join(j.unmatched) or 'none'}.", j.total - j.matched, j.unmatched))
        if j.mode.startswith("kept") and j.matched == 0 and not ds.images.empty and j.total:
            issues.append(Issue("error", "join_none", f"'{j.table}' lists files but none of them match an image. Check the file-name column.", j.total, j.unmatched))

    # the same images described by two sources (e.g. COCO and YOLO of one export) would double every count
    ann_sources = [s for s in ds.sources if s.ok and s.boxes]
    if len(ann_sources) > 1 and not imgs.empty:
        sets = {s: set(imgs.loc[imgs["source"] == s, "key"]) for s in {i for i in imgs["source"].unique()}}
        names = list(sets)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = sets[names[i]], sets[names[j]]
                if a and b and len(a & b) / min(len(a), len(b)) > 0.8:
                    issues.append(Issue("warn", "same_data_twice", f"'{names[i]}' and '{names[j]}' describe mostly the same images, so box counts may be doubled. Open only one of them for exact counts.", 0))
                    break

    for s in ds.sources:
        if s.skipped:
            issues.append(Issue("info", "skipped_repeat", f"Skipped '{s.name}': it repeats images already described by another file, so counts are not doubled. (Open it alone, or turn off 'Skip repeated data', to use it instead.)", 0))
    for s in ds.sources:
        if not s.ok:
            issues.append(Issue("warn", "unreadable", f"Could not read {s.name}: {s.detail}", 0))
    for w in ds.warnings:
        issues.append(Issue("warn", "open_warning", w, 0))
    order = {"error": 0, "warn": 1, "info": 2}
    issues.sort(key=lambda i: order[i.level])
