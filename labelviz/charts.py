"""Every chart is a plain function: (Dataset, Theme) -> matplotlib Figure.

No pyplot and no Qt in here, so the same code draws on screen, into the HTML
report and into the tests. Colours follow the validated reference palette:
categorical hues in fixed order (never cycled, never repainted when a filter
changes), one-hue sequential ramps for magnitude, blue-gray-red for diverging.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .columns import profile_table
from .model import Dataset

CAT_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CAT_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
OTHER_GRAY = "#9aa0a6"

SPLIT_SLOT = {"train": 0, "valid": 1, "test": 2}
FAMILY_SLOT = {"object": 0, "laser": 1, "component": 2, "other": 3}


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    text: str
    text2: str
    grid: str
    cat: tuple
    seq: LinearSegmentedColormap
    div: LinearSegmentedColormap
    ring: str

    @property
    def main(self) -> str:
        return self.cat[0]


LIGHT = Theme(
    "light", "#ffffff", "#191919", "#666666", "#e4e4e4", tuple(CAT_LIGHT),
    LinearSegmentedColormap.from_list("seq_l", SEQ),
    LinearSegmentedColormap.from_list("div_l", ["#1757ac", "#efefef", "#dc3c3d"]),
    "#ffffff",
)
# On a dark surface "near zero" must recede into the surface, so the ramp runs dark -> light.
DARK = Theme(
    "dark", "#191919", "#efefef", "#9c9c9c", "#333333", tuple(CAT_DARK),
    LinearSegmentedColormap.from_list("seq_d", ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7"]),
    LinearSegmentedColormap.from_list("div_d", ["#338ced", "#383838", "#eb6263"]),
    "#191919",
)


def theme_named(name: str) -> Theme:
    return DARK if name == "dark" else LIGHT


# ------------------------------------------------------------------ helpers ---

def _fmt_int(v, _pos=None) -> str:
    return f"{v:,.0f}" if abs(v - round(v)) < 1e-9 else f"{v:,.3g}"


def new_figure(theme: Theme, w: float = 7.4, h: float = 4.2) -> Figure:
    fig = Figure(figsize=(w, h), dpi=100, facecolor=theme.surface)
    FigureCanvasAgg(fig)
    fig.tip_lookup = None  # type: ignore[attr-defined]
    return fig


def _style(ax, theme: Theme, grid_axis: str | None = "y") -> None:
    ax.set_facecolor(theme.surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.grid)
    ax.tick_params(colors=theme.text2, labelsize=8.5, length=3, color=theme.grid)
    ax.xaxis.label.set_color(theme.text2)
    ax.yaxis.label.set_color(theme.text2)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
    if grid_axis:
        ax.grid(axis=grid_axis, color=theme.grid, linewidth=0.8)
        ax.set_axisbelow(True)


def _title(fig: Figure, ax, title: str, theme: Theme, caveat: str | None = None) -> None:
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=theme.text, pad=12)
    if caveat:
        fig.text(0.012, 0.012, caveat, fontsize=7.6, color=theme.text2, ha="left", va="bottom")


def message_figure(theme: Theme, title: str, message: str) -> Figure:
    fig = new_figure(theme, 7.4, 2.4)
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.0, 0.8, title, fontsize=11.5, fontweight="bold", color=theme.text, transform=ax.transAxes)
    ax.text(0.0, 0.5, message, fontsize=9.5, color=theme.text2, transform=ax.transAxes, wrap=True)
    return fig


def _cat_colors(labels, theme: Theme, fixed: dict | None = None) -> dict:
    """label -> colour. Fixed slots win; everything else takes the next free slot in sorted order.
    More than eight labels never get a ninth hue: the rest share a neutral gray."""
    out, used = {}, set()
    for lab in labels:
        slot = (fixed or {}).get(str(lab).lower())
        if slot is not None:
            out[lab] = theme.cat[slot]
            used.add(slot)
    free = [i for i in range(len(theme.cat)) if i not in used]
    for lab in sorted((l for l in labels if l not in out), key=str):
        out[lab] = theme.cat[free.pop(0)] if free else OTHER_GRAY
    return out


def _tip(patch, text: str) -> None:
    patch.set_gid(text)


def _legend(ax, theme: Theme, handles_labels: list[tuple], ncol: int = 1, loc: str = "best") -> None:
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=c, edgecolor="none", label=str(l)) for l, c in handles_labels]
    leg = ax.legend(handles=handles, frameon=False, fontsize=8.5, ncol=ncol, loc=loc, labelcolor=theme.text)
    for t in leg.get_texts():
        t.set_color(theme.text)


def _short(s, n: int = 30) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def _top_with_other(counts: pd.Series, top: int) -> pd.Series:
    if len(counts) <= top:
        return counts
    head = counts.iloc[: top - 1]
    other = counts.iloc[top - 1:].sum()
    return pd.concat([head, pd.Series({f"Other ({len(counts) - top + 1})": other})])


def _hbar(fig, ax, theme, labels, values, colors, title, xlabel="", caveat=None, show_share=False) -> None:
    n = len(labels)
    y = np.arange(n)
    bars = ax.barh(y, values, height=0.62, color=colors, edgecolor="none")
    total = float(np.sum(values)) or 1.0
    for b, lab, v in zip(bars, labels, values):
        _tip(b, f"{lab}: {_fmt_int(v)}" + (f" ({v / total:.0%})" if show_share else ""))
    ax.set_yticks(y, [_short(l) for l in labels])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_int))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    _style(ax, theme, "x")
    ax.tick_params(axis="y", length=0, labelcolor=theme.text, labelsize=8.5)
    vmax = float(np.max(values)) if n else 1
    ax.set_xlim(0, vmax * 1.14 if vmax else 1)
    for b, v in zip(bars, values):
        ax.text(v + vmax * 0.012, b.get_y() + b.get_height() / 2, _fmt_int(v), va="center", fontsize=8, color=theme.text2)
    _title(fig, ax, title, theme, caveat)
    _adjust(fig, 0.30 if max((len(_short(l)) for l in labels), default=0) > 14 else 0.2, 0.96, 0.14 if caveat else 0.12)


def _adjust(fig: Figure, left, right, bottom) -> None:
    """Margins in inches (so labels never clip, however tall the chart is)."""
    h = fig.get_figheight()
    fig.subplots_adjust(left=left, right=right, top=1 - 0.55 / h, bottom=min(0.45, bottom * 4.2 / h + 0.1 / h))


def _height_for(n: int, per: float = 0.3, base: float = 1.5) -> float:
    return max(2.6, min(10.5, base + per * n))


def _nonempty(df: pd.DataFrame, theme: Theme, title: str, what: str):
    if df is None or df.empty:
        return message_figure(theme, title, f"No {what} in the loaded data.")
    return None


# ------------------------------------------------------------ class charts ---

def class_counts(ds: Dataset, theme: Theme, top: int = 30) -> Figure:
    title = "Boxes per class"
    if (m := _nonempty(ds.boxes, theme, title, "boxes")) is not None:
        return m
    counts = ds.boxes["class_name"].value_counts()
    shown = _top_with_other(counts, top)
    fam = ds.boxes.groupby("class_name")["family"].first()
    fams = sorted({fam.get(c, "other") for c in counts.index if c in fam.index} or {"other"})
    cmap = _cat_colors(fams, theme, FAMILY_SLOT)
    colors = [cmap.get(fam.get(l, "other"), OTHER_GRAY) if l in fam.index else OTHER_GRAY for l in shown.index]
    if len(fams) == 1:
        colors = [theme.main] * len(shown)
    fig = new_figure(theme, 7.4, _height_for(len(shown)))
    ax = fig.add_subplot(111)
    _hbar(fig, ax, theme, list(shown.index), shown.values, colors, title, "boxes", show_share=True,
          caveat=f"Top {top - 1} classes shown; the rest are grouped as Other." if len(counts) > top else None)
    if len(fams) > 1:
        _legend(ax, theme, [(f, cmap[f]) for f in fams], loc="lower right")
    return fig


def class_by_split(ds: Dataset, theme: Theme, top: int = 25) -> Figure:
    title = "Boxes per class, by split"
    b = ds.boxes
    if b.empty or b["split"].nunique() < 2:
        return message_figure(theme, title, "Needs at least two of train / valid / test. Open the full export folder or zip to see this.")
    tab = b.groupby(["class_name", "split"]).size().unstack(fill_value=0)
    tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index].head(top)
    splits = [s for s in ("train", "valid", "test") if s in tab.columns] + [s for s in tab.columns if s not in ("train", "valid", "test")]
    cmap = _cat_colors(splits, theme, SPLIT_SLOT)
    fig = new_figure(theme, 7.4, _height_for(len(tab)))
    ax = fig.add_subplot(111)
    left = np.zeros(len(tab))
    y = np.arange(len(tab))
    for s in splits:
        vals = tab[s].values.astype(float)
        bars = ax.barh(y, vals, left=left, height=0.62, color=cmap[s], edgecolor=theme.surface, linewidth=1.5)
        for bar, lab, v in zip(bars, tab.index, vals):
            _tip(bar, f"{lab} · {s}: {_fmt_int(v)}")
        left += vals
    ax.set_yticks(y, [_short(l) for l in tab.index])
    ax.invert_yaxis()
    ax.set_xlabel("boxes")
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_int))
    _style(ax, theme, "x")
    ax.tick_params(axis="y", length=0, labelcolor=theme.text)
    _legend(ax, theme, [(s, cmap[s]) for s in splits], loc="lower right")
    _title(fig, ax, title, theme)
    _adjust(fig, 0.30, 0.96, 0.12)
    return fig


def class_cooccurrence(ds: Dataset, theme: Theme, top: int = 18) -> Figure:
    title = "Which classes appear together in an image"
    b = ds.boxes
    if b.empty or b["class_name"].nunique() < 2:
        return message_figure(theme, title, "Needs at least two classes.")
    classes = b["class_name"].value_counts().head(top).index.tolist()
    pres = pd.crosstab(b["uid"], b["class_name"]).reindex(columns=classes, fill_value=0).clip(upper=1)
    mat = pres.T.dot(pres).values.astype(float)
    n = len(classes)
    side = max(4.8, min(9.2, 2.6 + 0.34 * n))
    fig = new_figure(theme, max(7.4, side + 2.4), side + 0.6)
    ax = fig.add_subplot(111)
    im = ax.imshow(mat, cmap=theme.seq, vmin=0)
    ax.set_xticks(range(n), [_short(c, 22) for c in classes], rotation=60, ha="right")
    ax.set_yticks(range(n), [_short(c, 22) for c in classes])
    ax.tick_params(colors=theme.text, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if n <= 12:
        top_v = mat.max() or 1
        for i in range(n):
            for j in range(n):
                ax.text(j, i, _fmt_int(mat[i, j]), ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if mat[i, j] > 0.55 * top_v else theme.text)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("images containing both", color=theme.text2, fontsize=8.5)
    cb.ax.tick_params(colors=theme.text2, labelsize=8)
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=theme.text, pad=12)

    def tipfn(event):
        if event.inaxes is ax and event.xdata is not None:
            i, j = int(round(event.ydata)), int(round(event.xdata))
            if 0 <= i < n and 0 <= j < n:
                return f"{classes[i]} + {classes[j]}: {_fmt_int(mat[i, j])} images"
        return None

    fig.tip_lookup = tipfn
    fig.subplots_adjust(left=0.3, bottom=0.3, top=0.92)
    return fig


# ------------------------------------------------------------- split / size ---

def split_balance(ds: Dataset, theme: Theme) -> Figure:
    title = "Images and boxes per split"
    im = ds.images
    if im.empty or im["split"].nunique() < 1 or im["split"].isna().all():
        return message_figure(theme, title, "No train / valid / test split was found in the loaded data.")
    order = [s for s in ("train", "valid", "test") if s in set(im["split"])] + sorted(s for s in set(im["split"].dropna()) if s not in SPLIT_SLOT)
    cmap = _cat_colors(order, theme, SPLIT_SLOT)
    fig = new_figure(theme, 7.4, 3.4)
    for k, (label, series) in enumerate((("images", im["split"].value_counts()),
                                         ("boxes", ds.boxes["split"].value_counts() if not ds.boxes.empty else pd.Series(dtype=int)))):
        ax = fig.add_subplot(1, 2, k + 1)
        vals = [int(series.get(s, 0)) for s in order]
        bars = ax.bar(order, vals, color=[cmap[s] for s in order], width=0.55, edgecolor="none")
        tot = sum(vals) or 1
        for bar, s, v in zip(bars, order, vals):
            _tip(bar, f"{s}: {_fmt_int(v)} {label} ({v / tot:.0%})")
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{_fmt_int(v)}\n{v / tot:.0%}", ha="center", va="bottom", fontsize=8, color=theme.text2)
        ax.set_ylim(0, (max(vals) or 1) * 1.28)
        ax.yaxis.set_major_formatter(FuncFormatter(_fmt_int))
        _style(ax, theme, "y")
        ax.set_title(label, loc="left", fontsize=10, color=theme.text, pad=8)
    fig.suptitle(title, x=0.012, ha="left", fontsize=11.5, fontweight="bold", color=theme.text)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.12, wspace=0.28)
    return fig


def boxes_per_image(ds: Dataset, theme: Theme, cap: int = 20) -> Figure:
    title = "How many boxes each image has"
    if ds.images.empty or "n_boxes" not in ds.images or not ds.has_boxes:
        return message_figure(theme, title, "No boxes to count.")
    n = ds.images["n_boxes"].clip(upper=cap)
    counts = n.value_counts().sort_index()
    full = pd.Series(0, index=range(0, int(counts.index.max()) + 1))
    full.update(counts)
    labels = [str(i) if i < cap else f"{cap}+" for i in full.index]
    fig = new_figure(theme, 7.4, 3.6)
    ax = fig.add_subplot(111)
    bars = ax.bar(range(len(full)), full.values, color=theme.main, width=0.7, edgecolor="none")
    for bar, lab, v in zip(bars, labels, full.values):
        _tip(bar, f"{lab} boxes: {_fmt_int(v)} images")
    step = max(1, len(labels) // 14)
    ax.set_xticks(range(0, len(labels), step), labels[::step])
    ax.set_xlabel("boxes in the image")
    ax.set_ylabel("images")
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_int))
    _style(ax, theme, "y")
    med = float(ds.images["n_boxes"].median())
    _title(fig, ax, title, theme, f"Median {med:g} boxes per image; {int((ds.images['n_boxes'] == 0).sum())} images have none.")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.2)
    return fig


def image_sizes(ds: Dataset, theme: Theme, top: int = 10) -> Figure:
    title = "Image sizes"
    im = ds.images
    if im.empty or im["width"].isna().all():
        return message_figure(theme, title, "Image sizes are not in the loaded files.")
    sizes = (im["width"].astype("Int64").astype(str) + " × " + im["height"].astype("Int64").astype(str))[im["width"].notna()]
    counts = _top_with_other(sizes.value_counts(), top)
    fig = new_figure(theme, 7.4, _height_for(len(counts), base=1.4))
    ax = fig.add_subplot(111)
    _hbar(fig, ax, theme, list(counts.index), counts.values, [theme.main] * len(counts), title, "images", show_share=True)
    return fig


# --------------------------------------------------------------- box charts ---

def _geom(ds: Dataset):
    """Prefer pixels; fall back to fractions of the image when sizes are unknown."""
    b = ds.boxes
    if b["w"].notna().any():
        return b[b["w"].notna()], "w", "h", "x", "y", "px", None
    return b[b["nw"].notna()], "nw", "nh", "nx", "ny", "fraction of image", "Image sizes unknown, so sizes are fractions of the image."


def box_size_scatter(ds: Dataset, theme: Theme, limit: int = 6000) -> Figure:
    title = "Box width and height"
    if ds.boxes.empty or not (ds.boxes["w"].notna().any() or ds.boxes["nw"].notna().any()):
        return message_figure(theme, title, "These files have no box coordinates.")
    g, wc, hc, _, _, unit, caveat = _geom(ds)
    fam = g["family"].fillna("other")
    fams = sorted(fam.unique(), key=lambda f: FAMILY_SLOT.get(f, 9))
    if len(fams) > 3:  # all-pairs series cap of the palette
        fams = fams[:3]
    cmap = _cat_colors(fams, theme, FAMILY_SLOT)
    if len(g) > limit:
        g = g.sample(limit, random_state=0)
        caveat = (caveat + " " if caveat else "") + f"Random {limit:,} of {len(ds.boxes):,} boxes shown."
        fam = fam.loc[g.index]
    fig = new_figure(theme, 7.4, 4.4)
    ax = fig.add_subplot(111)
    if len(fams) == 1:
        ax.scatter(g[wc], g[hc], s=14, color=theme.main, alpha=0.55, linewidths=0)
    else:
        for f in fams:
            sub = g[fam == f]
            ax.scatter(sub[wc], sub[hc], s=14, color=cmap[f], alpha=0.6, linewidths=0, label=f)
        _legend(ax, theme, [(f, cmap[f]) for f in fams], loc="upper right")
    ax.set_xlabel(f"width ({unit})")
    ax.set_ylabel(f"height ({unit})")
    _style(ax, theme, "both")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    _title(fig, ax, title, theme, caveat)
    _adjust(fig, 0.1, 0.97, 0.17 if caveat else 0.13)
    return fig


def box_size_by_class(ds: Dataset, theme: Theme, top: int = 15) -> Figure:
    title = "Box size by class (square root of area)"
    if ds.boxes.empty or not (ds.boxes["w"].notna().any() or ds.boxes["nw"].notna().any()):
        return message_figure(theme, title, "These files have no box coordinates.")
    g, wc, hc, _, _, unit, caveat = _geom(ds)
    g = g.assign(size=np.sqrt(g[wc].clip(lower=0) * g[hc].clip(lower=0)))
    classes = g["class_name"].value_counts().head(top).index
    groups = [g.loc[g["class_name"] == c, "size"].dropna().values for c in classes]
    med = [np.median(x) if len(x) else 0 for x in groups]
    order = np.argsort(med)
    fig = new_figure(theme, 7.4, _height_for(len(classes), 0.32, 1.5))
    ax = fig.add_subplot(111)
    _boxplot(ax, theme, [groups[i] for i in order], [classes[i] for i in order])
    ax.set_xlabel(f"√area ({unit})")
    if (g["size"] > 0).any() and g.loc[g["size"] > 0, "size"].max() / max(g.loc[g["size"] > 0, "size"].min(), 1e-9) > 60 and unit == "px":
        ax.set_xscale("log")
    _style(ax, theme, "x")
    ax.tick_params(axis="y", length=0, labelcolor=theme.text)
    _title(fig, ax, title, theme, caveat or (f"Top {top} classes by box count." if g["class_name"].nunique() > top else None))
    _adjust(fig, 0.3, 0.96, 0.16)
    return fig


def _boxplot(ax, theme: Theme, groups: list, labels: list, color: str | None = None) -> None:
    color = color or theme.main
    keep = [(g, l) for g, l in zip(groups, labels) if len(g)]
    if not keep:
        return
    gs, ls = zip(*keep)
    style = dict(patch_artist=True, widths=0.5, showfliers=True,
                 flierprops=dict(marker="o", markersize=3, markerfacecolor=color, markeredgecolor="none", alpha=0.45),
                 medianprops=dict(color=theme.text, linewidth=1.6),
                 whiskerprops=dict(color=theme.text2, linewidth=1),
                 capprops=dict(color=theme.text2, linewidth=1),
                 boxprops=dict(edgecolor=color, linewidth=1))
    try:  # matplotlib >= 3.10 spells it orientation=; older versions only know vert=
        bp = ax.boxplot(gs, orientation="horizontal", **style)
    except TypeError:
        bp = ax.boxplot(gs, vert=False, **style)
    for patch, g, l in zip(bp["boxes"], gs, ls):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        q1, med, q3 = np.percentile(g, [25, 50, 75])
        _tip(patch, f"{l}\nmedian {med:.3g}, middle half {q1:.3g} – {q3:.3g}\nn = {len(g):,}")
    ax.set_yticks(range(1, len(ls) + 1), [_short(l) for l in ls])


def center_heatmap(ds: Dataset, theme: Theme, bins: int = 24) -> Figure:
    title = "Where boxes sit in the image"
    b = ds.boxes
    g = b[b["nw"].notna()]
    if g.empty:
        return message_figure(theme, title, "These files have no box coordinates.")
    cx = (g["nx"] + g["nw"] / 2).clip(0, 1)
    cy = (g["ny"] + g["nh"] / 2).clip(0, 1)
    H, xe, ye = np.histogram2d(cx, cy, bins=bins, range=[[0, 1], [0, 1]])
    aspect = 0.75
    if ds.images["width"].notna().any():
        aspect = float((ds.images["height"] / ds.images["width"]).median())
    fig = new_figure(theme, 7.4, 4.6)
    ax = fig.add_subplot(111)
    im = ax.imshow(H.T, cmap=theme.seq, origin="upper", extent=[0, 1, 1, 0], aspect=aspect, vmin=0, interpolation="nearest")
    ax.set_xlabel("left → right of image")
    ax.set_ylabel("top → bottom")
    ax.set_xticks([0, 0.5, 1], ["0", "½", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "½", "1"])
    ax.tick_params(colors=theme.text2, labelsize=8.5)
    for s in ax.spines.values():
        s.set_color(theme.grid)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("box centres", color=theme.text2, fontsize=8.5)
    cb.ax.tick_params(colors=theme.text2, labelsize=8)
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=theme.text, pad=12)
    ax.xaxis.label.set_color(theme.text2)
    ax.yaxis.label.set_color(theme.text2)

    def tipfn(event):
        if event.inaxes is ax and event.xdata is not None and 0 <= event.xdata <= 1 and 0 <= event.ydata <= 1:
            i, j = min(int(event.xdata * bins), bins - 1), min(int(event.ydata * bins), bins - 1)
            return f"{int(H[i, j])} box centres in this cell"
        return None

    fig.tip_lookup = tipfn
    fig.subplots_adjust(left=0.09, right=0.97, top=0.9, bottom=0.12)
    return fig


# ------------------------------------------------------- decoded attributes ---

ATTR_TITLES = {
    "object": "Boxes per object", "material": "Boxes per material", "color": "Boxes per colour",
    "incidence": "Boxes per incidence", "event": "Laser boxes per event type", "component": "Boxes per component",
}


def attribute_counts(ds: Dataset, theme: Theme, attr: str, top: int = 20) -> Figure:
    title = ATTR_TITLES.get(attr, f"Boxes per {attr}")
    s = ds.boxes[attr].dropna() if attr in ds.boxes else pd.Series(dtype=object)
    if s.empty:
        return message_figure(theme, title, f"No class names carry a '{attr}' part.")
    counts = _top_with_other(s.value_counts(), top)
    fig = new_figure(theme, 7.4, _height_for(len(counts), base=1.4))
    ax = fig.add_subplot(111)
    _hbar(fig, ax, theme, list(counts.index), counts.values, [theme.main] * len(counts), title, "boxes", show_share=True,
          caveat="Read from the class names (las_…, obj_<object>_<material>_<colour>_<incidence>).")
    return fig


def object_by_material(ds: Dataset, theme: Theme) -> Figure:
    title = "Object × material"
    b = ds.boxes.dropna(subset=["object", "material"]) if {"object", "material"} <= set(ds.boxes.columns) else pd.DataFrame()
    if b.empty:
        return message_figure(theme, title, "No class names carry both an object and a material.")
    tab = pd.crosstab(b["object"], b["material"])
    tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index, tab.sum(axis=0).sort_values(ascending=False).index]
    return _heat_table(tab, theme, title, "boxes")


def _heat_table(tab: pd.DataFrame, theme: Theme, title: str, cbar: str, caveat: str | None = None) -> Figure:
    r, c = tab.shape
    fig = new_figure(theme, max(7.4, 3 + 0.7 * c), max(3.2, 1.9 + 0.38 * r))
    ax = fig.add_subplot(111)
    im = ax.imshow(tab.values, cmap=theme.seq, vmin=0, aspect="auto")
    ax.set_xticks(range(c), [_short(x, 18) for x in tab.columns], rotation=45 if c > 6 else 0, ha="right" if c > 6 else "center")
    ax.set_yticks(range(r), [_short(x, 24) for x in tab.index])
    ax.tick_params(colors=theme.text, labelsize=8.5, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    top_v = float(np.nanmax(tab.values)) or 1
    if r * c <= 120:
        for i in range(r):
            for j in range(c):
                v = tab.values[i, j]
                ax.text(j, i, _fmt_int(v), ha="center", va="center", fontsize=8,
                        color="#ffffff" if v > 0.55 * top_v else theme.text)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(cbar, color=theme.text2, fontsize=8.5)
    cb.ax.tick_params(colors=theme.text2, labelsize=8)
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=theme.text, pad=12)

    def tipfn(event):
        if event.inaxes is ax and event.xdata is not None:
            i, j = int(round(event.ydata)), int(round(event.xdata))
            if 0 <= i < r and 0 <= j < c:
                return f"{tab.index[i]} · {tab.columns[j]}: {_fmt_int(tab.values[i, j])}"
        return None

    fig.tip_lookup = tipfn
    if caveat:
        fig.text(0.012, 0.012, caveat, fontsize=7.6, color=theme.text2)
    _adjust(fig, 0.22, 0.95, 0.2 if c > 6 else 0.12)
    return fig


# ---------------------------------------------------------- laser metrics ---

def _metric_label(col: str) -> str:
    return col[2:].replace("_", " ") if col.startswith("m_") else col


def metric_hist(ds: Dataset, theme: Theme, col: str, bins: int = 30) -> Figure:
    title = f"Distribution of {_metric_label(col)}"
    s = pd.to_numeric(ds.boxes[col], errors="coerce").dropna() if col in ds.boxes else pd.Series(dtype=float)
    return _hist(s, theme, title, _metric_label(col), "boxes", bins)


def _hist(s: pd.Series, theme: Theme, title: str, xlabel: str, unit: str, bins: int = 30) -> Figure:
    s = s[np.isfinite(s)]
    if s.empty:
        return message_figure(theme, title, "No numbers to plot.")
    fig = new_figure(theme, 7.4, 3.8)
    ax = fig.add_subplot(111)
    if s.nunique() == 1:
        bins = 1
    counts, edges = np.histogram(s, bins=min(bins, max(1, s.nunique())))
    centers = (edges[:-1] + edges[1:]) / 2
    widths = np.diff(edges) * 0.94
    bars = ax.bar(centers, counts, width=widths, color=theme.main, edgecolor="none")
    for bar, lo, hi, c in zip(bars, edges[:-1], edges[1:], counts):
        _tip(bar, f"{lo:.3g} – {hi:.3g}: {_fmt_int(c)} {unit}")
    med = float(s.median())
    ax.axvline(med, color=theme.text, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(med, ax.get_ylim()[1] * 0.97, f" median {med:.3g}", fontsize=8, color=theme.text, va="top")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(unit)
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_int))
    _style(ax, theme, "y")
    _title(fig, ax, title, theme, f"n = {len(s):,}; range {s.min():.3g} to {s.max():.3g}.")
    _adjust(fig, 0.09, 0.97, 0.2)
    return fig


def metric_by_class(ds: Dataset, theme: Theme, col: str, top: int = 12) -> Figure:
    title = f"{_metric_label(col).capitalize()} by class"
    b = ds.boxes
    if col not in b:
        return message_figure(theme, title, "Metric not found.")
    d = b[[col, "class_name"]].dropna()
    if d.empty:
        return message_figure(theme, title, "No numbers to plot.")
    classes = d["class_name"].value_counts().head(top).index
    groups = [pd.to_numeric(d.loc[d["class_name"] == c, col]).values for c in classes]
    order = np.argsort([np.median(g) if len(g) else 0 for g in groups])
    fig = new_figure(theme, 7.4, _height_for(len(classes), 0.34, 1.5))
    ax = fig.add_subplot(111)
    _boxplot(ax, theme, [groups[i] for i in order], [classes[i] for i in order])
    ax.set_xlabel(_metric_label(col))
    _style(ax, theme, "x")
    ax.tick_params(axis="y", length=0, labelcolor=theme.text)
    _title(fig, ax, title, theme, "Box = middle half of values, line = median." + (f" Top {top} classes with data." if d["class_name"].nunique() > top else ""))
    _adjust(fig, 0.3, 0.96, 0.17)
    return fig


def metric_correlation(ds: Dataset, theme: Theme, limit: int = 14) -> Figure:
    title = "How the laser measurements move together"
    cols = [c for c in ds.metric_columns if ds.boxes[c].notna().sum() >= 5 and ds.boxes[c].nunique() > 1][:limit]
    if len(cols) < 2:
        return message_figure(theme, title, "Needs at least two measurement columns with data.")
    corr = ds.boxes[cols].apply(pd.to_numeric, errors="coerce").corr()
    n = len(cols)
    labels = [_short(_metric_label(c), 18) for c in cols]
    side = max(4.6, min(8.6, 2.4 + 0.45 * n))
    fig = new_figure(theme, side + 2.6, side + 0.4)
    ax = fig.add_subplot(111)
    im = ax.imshow(corr.values, cmap=theme.div, vmin=-1, vmax=1)
    ax.set_xticks(range(n), labels, rotation=55, ha="right")
    ax.set_yticks(range(n), labels)
    ax.tick_params(colors=theme.text, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if n <= 12:
        for i in range(n):
            for j in range(n):
                v = corr.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="#ffffff" if abs(v) > 0.6 else theme.text)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("correlation (−1 opposite, +1 together)", color=theme.text2, fontsize=8.5)
    cb.ax.tick_params(colors=theme.text2, labelsize=8)
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=theme.text, pad=12)

    def tipfn(event):
        if event.inaxes is ax and event.xdata is not None:
            i, j = int(round(event.ydata)), int(round(event.xdata))
            if 0 <= i < n and 0 <= j < n:
                return f"{labels[i]} vs {labels[j]}: r = {corr.values[i, j]:.2f}"
        return None

    fig.tip_lookup = tipfn
    fig.subplots_adjust(left=0.25, bottom=0.27, top=0.92)
    return fig


# ----------------------------------------------------------- metadata charts ---

def category_counts(df: pd.DataFrame, theme: Theme, col: str, unit: str = "images", top: int = 20, title: str | None = None) -> Figure:
    title = title or f"{unit.capitalize()} per {col}"
    s = df[col].dropna().astype(str) if col in df else pd.Series(dtype=object)
    if s.empty:
        return message_figure(theme, title, "No values.")
    counts = _top_with_other(s.value_counts(), top)
    missing = int(df[col].isna().sum())
    fig = new_figure(theme, 7.4, _height_for(len(counts), base=1.4))
    ax = fig.add_subplot(111)
    _hbar(fig, ax, theme, list(counts.index), counts.values, [theme.main] * len(counts), title, unit, show_share=True,
          caveat=f"{missing:,} of {len(df):,} rows have no value." if missing else None)
    return fig


def numeric_hist(df: pd.DataFrame, theme: Theme, col: str, unit: str = "images") -> Figure:
    s = pd.to_numeric(df[col], errors="coerce").dropna() if col in df else pd.Series(dtype=float)
    return _hist(s, theme, f"Distribution of {col}", col, unit)


def over_time(df: pd.DataFrame, theme: Theme, col: str, unit: str = "images") -> Figure:
    title = f"{unit.capitalize()} over time ({col})"
    s = pd.to_datetime(df[col], errors="coerce").dropna() if col in df else pd.Series(dtype="datetime64[ns]")
    if s.empty:
        return message_figure(theme, title, "No dates to plot.")
    span = s.max() - s.min()
    freq, label = ("h", "hour") if span <= pd.Timedelta(days=1) else ("D", "day") if span <= pd.Timedelta(days=120) else ("W", "week") if span <= pd.Timedelta(days=900) else ("MS", "month")
    counts = s.dt.floor("h").value_counts() if freq == "h" else s.dt.to_period(freq[0] if freq != "MS" else "M").dt.start_time.value_counts()
    counts = counts.sort_index()
    fig = new_figure(theme, 7.4, 3.6)
    ax = fig.add_subplot(111)
    ax.plot(counts.index, counts.values, color=theme.main, linewidth=2, marker="o" if len(counts) <= 40 else None, markersize=4.5,
            markerfacecolor=theme.main, markeredgecolor=theme.surface, markeredgewidth=1.5)
    ax.set_ylabel(f"{unit} per {label}")
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    fig.autofmt_xdate(rotation=30, ha="right")
    _style(ax, theme, "y")
    _title(fig, ax, title, theme, f"{len(s):,} dated rows, {s.min():%Y-%m-%d} to {s.max():%Y-%m-%d}.")
    _adjust(fig, 0.09, 0.97, 0.26)

    def tipfn(event):
        if event.inaxes is ax and event.xdata is not None and len(counts):
            import matplotlib.dates as mdates

            xs = mdates.date2num(counts.index.to_pydatetime())
            i = int(np.argmin(np.abs(xs - event.xdata)))
            return f"{counts.index[i]:%Y-%m-%d %H:%M}: {int(counts.values[i])} {unit}"
        return None

    fig.tip_lookup = tipfn
    return fig


def boxes_per_image_by(ds: Dataset, theme: Theme, col: str, top: int = 15) -> Figure:
    title = f"Average boxes per image, by {col}"
    im = ds.images
    if col not in im or "n_boxes" not in im:
        return message_figure(theme, title, "Column not found.")
    d = im[[col, "n_boxes"]].dropna()
    if d.empty:
        return message_figure(theme, title, "No values.")
    g = d.groupby(col)["n_boxes"].agg(["mean", "size"]).sort_values("mean", ascending=False).head(top)
    labels = [f"{k}  (n={int(n)})" for k, n in zip(g.index.astype(str), g["size"])]
    fig = new_figure(theme, 7.4, _height_for(len(g), base=1.4))
    ax = fig.add_subplot(111)
    bars = ax.barh(range(len(g)), g["mean"].values, height=0.62, color=theme.main, edgecolor="none")
    for b, l, m in zip(bars, labels, g["mean"].values):
        _tip(b, f"{l}: {m:.2f} boxes per image")
        ax.text(m + g["mean"].max() * 0.012, b.get_y() + b.get_height() / 2, f"{m:.2f}", va="center", fontsize=8, color=theme.text2)
    ax.set_yticks(range(len(g)), [_short(l, 34) for l in labels])
    ax.invert_yaxis()
    ax.set_xlim(0, g["mean"].max() * 1.14)
    ax.set_xlabel("boxes per image (mean)")
    _style(ax, theme, "x")
    ax.tick_params(axis="y", length=0, labelcolor=theme.text)
    _title(fig, ax, title, theme)
    _adjust(fig, 0.32, 0.96, 0.14)
    return fig


# ------------------------------------------------------------------ explore ---

KINDS = ("bar", "histogram", "box", "scatter", "line over time", "heatmap")


def explore_frame(ds: Dataset, name: str) -> pd.DataFrame:
    if name == "Images":
        return ds.images.drop(columns=[c for c in ("uid", "key") if c in ds.images.columns])
    if name == "Boxes":
        b = ds.boxes
        meta = ["uid"] + [c for c in ds.meta_columns if c != "n_boxes"]
        if len(meta) > 1:
            b = b.merge(ds.images[meta], on="uid", how="left", suffixes=("", " (image)"))
        return b.drop(columns=[c for c in ("uid", "key") if c in b.columns])
    return ds.tables.get(name, pd.DataFrame())


def frame_names(ds: Dataset) -> list[str]:
    names = []
    if not ds.images.empty:
        names.append("Images")
    if not ds.boxes.empty:
        names.append("Boxes")
    names += list(ds.tables)
    return names


def column_kinds(df: pd.DataFrame) -> dict[str, list[str]]:
    """Group the columns the Explore pickers can offer."""
    out = {"category": [], "numeric": [], "date": []}
    for p in profile_table(df):
        if p.role == "date":
            out["date"].append(p.name)
        elif p.role in ("numeric", "confidence", "image_dim", "bbox"):
            out["numeric"].append(p.name)
            if 1 < p.n_unique <= 12:
                out["category"].append(p.name)
        elif p.role in ("category", "class", "boolean", "split", "file") or (p.role == "text" and p.n_unique <= 60):
            if p.n_unique > 0:
                out["category"].append(p.name)
        elif p.role == "id" and p.n_unique <= 40:
            out["category"].append(p.name)
    return out


def explore(df: pd.DataFrame, theme: Theme, kind: str, x: str | None, y: str | None = None,
            color: str | None = None, agg: str = "count") -> Figure:
    title = _explore_title(kind, x, y, color, agg)
    if df is None or df.empty or not x or x not in df:
        return message_figure(theme, title, "Pick a table and a column to start.")
    try:
        if kind == "bar":
            return _ex_bar(df, theme, title, x, y, color, agg)
        if kind == "histogram":
            return _ex_hist(df, theme, title, x, color)
        if kind == "box":
            return _ex_box(df, theme, title, x, y)
        if kind == "scatter":
            return _ex_scatter(df, theme, title, x, y, color)
        if kind == "line over time":
            return _ex_line(df, theme, title, x, y, color, agg)
        if kind == "heatmap":
            return _ex_heat(df, theme, title, x, y)
    except _NeedMore as exc:
        return message_figure(theme, title, str(exc))
    return message_figure(theme, title, "Unknown chart type.")


class _NeedMore(Exception):
    pass


def _explore_title(kind, x, y, color, agg) -> str:
    if not x:
        return "Explore"
    by = f", split by {color}" if color else ""
    if kind == "bar":
        return f"{'Count' if (agg == 'count' or not y) else agg.capitalize() + ' of ' + str(y)} by {x}{by}"
    if kind == "histogram":
        return f"Distribution of {x}{by}"
    if kind == "box":
        return f"{y} by {x}" if y else f"{x}"
    if kind == "scatter":
        return f"{y} against {x}{by}"
    if kind == "line over time":
        return f"{'Count' if (agg == 'count' or not y) else agg.capitalize() + ' of ' + str(y)} over {x}{by}"
    return f"{x} × {y}" if y else x


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise _NeedMore(msg)


def _ex_bar(df, theme, title, x, y, color, agg):
    d = df.copy()
    if color:
        _need(color != x, "Pick a different column for the split.")
        cats = d[color].astype(str).value_counts().head(8).index
        d = d[d[color].astype(str).isin(cats)]
        tab = pd.crosstab(d[x].astype(str), d[color].astype(str))
        tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index].head(25)
        cmap = _cat_colors(list(tab.columns), theme, SPLIT_SLOT if set(tab.columns) <= set(SPLIT_SLOT) else None)
        fig = new_figure(theme, 7.4, _height_for(len(tab)))
        ax = fig.add_subplot(111)
        left = np.zeros(len(tab))
        yy = np.arange(len(tab))
        for c in tab.columns:
            vals = tab[c].values.astype(float)
            bars = ax.barh(yy, vals, left=left, height=0.62, color=cmap[c], edgecolor=theme.surface, linewidth=1.5)
            for bar, lab, v in zip(bars, tab.index, vals):
                _tip(bar, f"{lab} · {c}: {_fmt_int(v)}")
            left += vals
        ax.set_yticks(yy, [_short(l) for l in tab.index])
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(FuncFormatter(_fmt_int))
        _style(ax, theme, "x")
        ax.tick_params(axis="y", length=0, labelcolor=theme.text)
        _legend(ax, theme, [(c, cmap[c]) for c in tab.columns], loc="lower right")
        _title(fig, ax, title, theme, "Counts of rows." + (f" Only the 8 most common '{color}' values are coloured." if df[color].nunique() > 8 else ""))
        _adjust(fig, 0.3, 0.96, 0.14)
        return fig
    if y and agg != "count":
        d[y] = pd.to_numeric(d[y], errors="coerce")
        _need(d[y].notna().any(), f"'{y}' has no numbers.")
        s = d.groupby(d[x].astype(str))[y].agg(agg).dropna().sort_values(ascending=False)
        unit = f"{agg} of {y}"
    else:
        s = d[x].dropna().astype(str).value_counts()
        unit = "rows"
    s = _top_with_other(s, 25) if agg in ("count", "sum") else s.head(25)
    fig = new_figure(theme, 7.4, _height_for(len(s)))
    ax = fig.add_subplot(111)
    _hbar(fig, ax, theme, list(s.index), s.values, [theme.main] * len(s), title, unit)
    return fig


def _ex_hist(df, theme, title, x, color):
    s = pd.to_numeric(df[x], errors="coerce")
    _need(s.notna().any(), f"'{x}' has no numbers; try a bar chart.")
    if not color:
        return _hist(s.dropna(), theme, title, x, "rows")
    cats = df[color].astype(str).value_counts().head(4).index.tolist()
    cmap = _cat_colors(cats, theme, SPLIT_SLOT if set(cats) <= set(SPLIT_SLOT) else None)
    edges = np.histogram_bin_edges(s.dropna(), bins=30)
    fig = new_figure(theme, 7.4, 3.9)
    ax = fig.add_subplot(111)
    bottom = np.zeros(len(edges) - 1)
    for c in cats:
        cnt, _ = np.histogram(s[df[color].astype(str) == c].dropna(), bins=edges)
        bars = ax.bar((edges[:-1] + edges[1:]) / 2, cnt, bottom=bottom, width=np.diff(edges) * 0.94, color=cmap[c], edgecolor=theme.surface, linewidth=0.8)
        for bar, lo, hi, v in zip(bars, edges[:-1], edges[1:], cnt):
            _tip(bar, f"{c}, {lo:.3g} – {hi:.3g}: {int(v)}")
        bottom += cnt
    ax.set_xlabel(x)
    ax.set_ylabel("rows")
    _style(ax, theme, "y")
    _legend(ax, theme, [(c, cmap[c]) for c in cats], loc="upper right")
    _title(fig, ax, title, theme, "Stacked by group; the 4 most common groups are shown." if df[color].nunique() > 4 else None)
    _adjust(fig, 0.09, 0.97, 0.17)
    return fig


def _ex_box(df, theme, title, x, y):
    _need(bool(y), "Pick a numeric column for the vertical measure.")
    d = df[[x, y]].copy()
    d[y] = pd.to_numeric(d[y], errors="coerce")
    d = d.dropna()
    _need(not d.empty, f"No rows have both '{x}' and a number in '{y}'.")
    cats = d[x].astype(str).value_counts().head(15).index
    groups = [d.loc[d[x].astype(str) == c, y].values for c in cats]
    order = np.argsort([np.median(g) for g in groups])
    fig = new_figure(theme, 7.4, _height_for(len(cats), 0.34, 1.5))
    ax = fig.add_subplot(111)
    _boxplot(ax, theme, [groups[i] for i in order], [cats[i] for i in order])
    ax.set_xlabel(y)
    _style(ax, theme, "x")
    ax.tick_params(axis="y", length=0, labelcolor=theme.text)
    _title(fig, ax, title, theme, "Box = middle half of values, line = median.")
    _adjust(fig, 0.3, 0.96, 0.17)
    return fig


def _ex_scatter(df, theme, title, x, y, color, limit: int = 6000):
    _need(bool(y), "Pick a numeric column for the vertical axis.")
    d = df.copy()
    d[x] = pd.to_numeric(d[x], errors="coerce")
    d[y] = pd.to_numeric(d[y], errors="coerce")
    d = d.dropna(subset=[x, y])
    _need(not d.empty, "Both columns need numbers.")
    caveat = None
    if len(d) > limit:
        d = d.sample(limit, random_state=0)
        caveat = f"Random {limit:,} points shown."
    fig = new_figure(theme, 7.4, 4.4)
    ax = fig.add_subplot(111)
    if color and color in d:
        cats = d[color].astype(str).value_counts().head(3).index.tolist()
        cmap = _cat_colors(cats, theme, SPLIT_SLOT if set(cats) <= set(SPLIT_SLOT) else None)
        for c in cats:
            sub = d[d[color].astype(str) == c]
            ax.scatter(sub[x], sub[y], s=16, color=cmap[c], alpha=0.65, linewidths=0)
        _legend(ax, theme, [(c, cmap[c]) for c in cats], loc="upper right")
        note = "Only the 3 most common groups are coloured (more would be hard to tell apart)." if df[color].nunique() > 3 else None
        caveat = " ".join(filter(None, [caveat, note])) or None
    else:
        ax.scatter(d[x], d[y], s=16, color=theme.main, alpha=0.6, linewidths=0)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    _style(ax, theme, "both")
    _title(fig, ax, title, theme, caveat)
    _adjust(fig, 0.1, 0.97, 0.17 if caveat else 0.13)
    return fig


def _ex_line(df, theme, title, x, y, color, agg):
    t = pd.to_datetime(df[x], errors="coerce")
    _need(t.notna().any(), f"'{x}' has no dates; pick a date column.")
    d = df.assign(_t=t).dropna(subset=["_t"])
    span = d["_t"].max() - d["_t"].min()
    unit = "h" if span <= pd.Timedelta(days=1) else "D" if span <= pd.Timedelta(days=120) else "W" if span <= pd.Timedelta(days=900) else "M"
    d["_p"] = d["_t"].dt.floor("h") if unit == "h" else d["_t"].dt.to_period(unit).dt.start_time
    use_y = bool(y) and agg != "count"
    if use_y:
        d[y] = pd.to_numeric(d[y], errors="coerce")
        _need(d[y].notna().any(), f"'{y}' has no numbers.")
    fig = new_figure(theme, 7.4, 3.8)
    ax = fig.add_subplot(111)
    groups = [(None, d)]
    cmap = {}
    if color:
        cats = d[color].astype(str).value_counts().head(5).index.tolist()
        cmap = _cat_colors(cats, theme)
        groups = [(c, d[d[color].astype(str) == c]) for c in cats]
    for name, g in groups:
        s = g.groupby("_p")[y].agg(agg) if use_y else g.groupby("_p").size()
        ax.plot(s.index, s.values, color=cmap.get(name, theme.main), linewidth=2, marker="o" if len(s) <= 40 else None, markersize=4.5,
                markerfacecolor=cmap.get(name, theme.main), markeredgecolor=theme.surface, markeredgewidth=1.5)
    if color:
        _legend(ax, theme, [(c, cmap[c]) for c in cmap], loc="upper right")
    ax.set_ylabel(f"{agg} of {y}" if use_y else "rows")
    fig.autofmt_xdate(rotation=30, ha="right")
    _style(ax, theme, "y")
    _title(fig, ax, title, theme)
    _adjust(fig, 0.09, 0.97, 0.26)
    return fig


def _ex_heat(df, theme, title, x, y):
    _need(bool(y), "Pick a second column for the vertical side.")
    d = df[[x, y]].dropna()
    _need(not d.empty, "No rows have both values.")
    xs = d[x].astype(str).value_counts().head(20).index
    ys = d[y].astype(str).value_counts().head(20).index
    d = d[d[x].astype(str).isin(xs) & d[y].astype(str).isin(ys)]
    tab = pd.crosstab(d[y].astype(str), d[x].astype(str))
    tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index, tab.sum(axis=0).sort_values(ascending=False).index]
    return _heat_table(tab, theme, title, "rows", "Up to 20 most common values per side.")


def tip_for(fig: Figure, event) -> str | None:
    """Text to show when the pointer is over a mark (bars, boxes, heatmap cells, line points)."""
    if getattr(fig, "tip_lookup", None):
        t = fig.tip_lookup(event)
        if t:
            return t
    if event.inaxes is None:
        return None
    for patch in event.inaxes.patches:
        gid = patch.get_gid()
        if gid and patch.contains(event)[0]:
            return gid
    return None


# ---------------------------------------------------------------- gallery ---

@dataclass
class ChartSpec:
    id: str
    title: str
    group: str  # overview | classes | boxes | attributes
    build: Callable[[Dataset, Theme], Figure]
    section: str = ""
    hint: str = ""


def build_safely(spec: ChartSpec, ds: Dataset, theme: Theme) -> Figure:
    try:
        return spec.build(ds, theme)
    except Exception as exc:  # noqa: BLE001 - one broken chart must not take the app down
        return message_figure(theme, spec.title, f"This chart could not be drawn: {type(exc).__name__}: {exc}")


def gallery(ds: Dataset) -> list[ChartSpec]:
    out: list[ChartSpec] = []
    has_boxes = ds.has_boxes
    has_geo = has_boxes and (ds.boxes["w"].notna().any() or ds.boxes["nw"].notna().any())

    if not ds.images.empty and ds.images["split"].notna().any():
        out.append(ChartSpec("split_balance", "Images and boxes per split", "overview", split_balance,
                             hint="A healthy split is roughly 70 / 20 / 10."))
    if has_boxes:
        out.append(ChartSpec("boxes_per_image", "How many boxes each image has", "overview", boxes_per_image))
    if not ds.images.empty and ds.images["width"].notna().any():
        out.append(ChartSpec("image_sizes", "Image sizes", "overview", image_sizes))
    if has_boxes:
        out.append(ChartSpec("class_counts", "Boxes per class", "classes", class_counts,
                             hint="Classes with very few boxes are hard to learn or test."))
        if ds.boxes["split"].nunique() >= 2:
            out.append(ChartSpec("class_by_split", "Boxes per class, by split", "classes", class_by_split,
                                 hint="Every class should appear in every split."))
        if ds.boxes["class_name"].nunique() >= 2:
            out.append(ChartSpec("cooccurrence", "Which classes appear together", "classes", class_cooccurrence))
    if has_geo:
        out += [
            ChartSpec("box_scatter", "Box width and height", "boxes", box_size_scatter),
            ChartSpec("box_size_class", "Box size by class", "boxes", box_size_by_class),
            ChartSpec("center_heat", "Where boxes sit in the image", "boxes", center_heatmap),
        ]
    if has_boxes:
        for attr in ("object", "material", "color", "incidence", "event", "component"):
            if attr in ds.boxes and ds.boxes[attr].notna().any() and ds.boxes[attr].nunique() >= 1:
                out.append(ChartSpec(f"attr_{attr}", ATTR_TITLES[attr], "attributes",
                                     lambda d, t, a=attr: attribute_counts(d, t, a), "Read from class names"))
        if {"object", "material"} <= set(ds.boxes.columns) and ds.boxes[["object", "material"]].dropna().shape[0]:
            out.append(ChartSpec("obj_mat", "Object × material", "attributes", object_by_material, "Read from class names"))
    metrics = [c for c in ds.metric_columns if ds.boxes[c].notna().sum() >= 3]
    for c in metrics:
        out.append(ChartSpec(f"mh_{c}", f"Distribution of {_metric_label(c)}", "attributes",
                             lambda d, t, c=c: metric_hist(d, t, c), "Measurements"))
    for c in metrics[:8]:
        out.append(ChartSpec(f"mc_{c}", f"{_metric_label(c).capitalize()} by class", "attributes",
                             lambda d, t, c=c: metric_by_class(d, t, c), "Measurements"))
    if len(metrics) >= 2:
        out.append(ChartSpec("mcorr", "Measurements that move together", "attributes", metric_correlation, "Measurements"))

    if not ds.images.empty:
        kinds = column_kinds(ds.images[ds.meta_columns]) if ds.meta_columns else {"category": [], "numeric": [], "date": []}
        sec = "From your metadata (Excel / CSV / manifest)"
        for c in kinds["category"][:10]:
            if ds.images[c].nunique() >= 2:
                out.append(ChartSpec(f"mcat_{c}", f"Images per {c}", "attributes",
                                     lambda d, t, c=c: category_counts(d.images, t, c, "images"), sec))
                if "n_boxes" in ds.images and has_boxes:
                    out.append(ChartSpec(f"mbpi_{c}", f"Boxes per image by {c}", "attributes",
                                         lambda d, t, c=c: boxes_per_image_by(d, t, c), sec))
        for c in kinds["numeric"][:8]:
            if c not in kinds["category"] and ds.images[c].nunique() > 3:
                out.append(ChartSpec(f"mnum_{c}", f"Distribution of {c}", "attributes",
                                     lambda d, t, c=c: numeric_hist(d.images, t, c, "images"), sec))
        for c in kinds["date"][:3]:
            out.append(ChartSpec(f"mtime_{c}", f"Images over time ({c})", "attributes",
                                 lambda d, t, c=c: over_time(d.images, t, c, "images"), sec))
    return out
