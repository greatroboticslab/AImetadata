"""The one data model every format is translated into."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

IMAGE_BASE_COLS = ["uid", "image_id", "file_name", "key", "width", "height", "split", "source"]
BOX_BASE_COLS = [
    "uid", "file_name", "key", "class_name", "x", "y", "w", "h",
    "nx", "ny", "nw", "nh", "split", "source", "confidence",
    "family", "object", "material", "color", "incidence", "event", "component",
]


@dataclass
class SourceReport:
    """What one input file turned out to be, in plain words."""

    name: str
    kind: str  # e.g. "COCO / Roboflow JSON"
    detail: str = ""
    images: int = 0
    boxes: int = 0
    rows: int = 0
    ok: bool = True
    notes: list[str] = field(default_factory=list)
    skipped: bool = False


@dataclass
class JoinReport:
    table: str
    on: str
    matched: int
    total: int
    mode: str  # "merged into images" | "kept as separate table"
    unmatched: list[str] = field(default_factory=list)
    columns_added: list[str] = field(default_factory=list)

    @property
    def fraction(self) -> float:
        return self.matched / self.total if self.total else 0.0


@dataclass
class Issue:
    level: str  # "error" | "warn" | "info"
    code: str
    message: str
    count: int = 0
    examples: list[str] = field(default_factory=list)


@dataclass
class Parsed:
    """What a parser hands back. Rows are plain dicts; the loader builds the frames."""

    kind: str
    label: str
    images: list[dict] = field(default_factory=list)
    boxes: list[dict] = field(default_factory=list)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    class_names: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    detail: str = ""
    # Tables carry how they should be joined: {"file_col": str|None, "id_col": str|None, "role": ...}
    table_meta: dict[str, dict] = field(default_factory=dict)


@dataclass
class ColumnProfile:
    name: str
    role: str
    dtype: str
    n_unique: int
    n_missing: int
    n_rows: int
    sample: list = field(default_factory=list)
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None

    @property
    def missing_fraction(self) -> float:
        return self.n_missing / self.n_rows if self.n_rows else 0.0


@dataclass
class Dataset:
    images: pd.DataFrame = field(default_factory=pd.DataFrame)
    boxes: pd.DataFrame = field(default_factory=pd.DataFrame)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    profiles: dict[str, list[ColumnProfile]] = field(default_factory=dict)
    sources: list[SourceReport] = field(default_factory=list)
    joins: list[JoinReport] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    info: dict = field(default_factory=dict)
    class_names: list[str] = field(default_factory=list)
    image_files: set[str] = field(default_factory=set)
    warnings: list[str] = field(default_factory=list)
    image_entries: dict = field(default_factory=dict, repr=False)
    _collection: object = field(default=None, repr=False)

    def close(self) -> None:
        if self._collection is not None:
            self._collection.close()
            self._collection = None
        self.image_entries = {}

    def image_bytes(self, file_name: str, split: str | None = None, limit: int = 40_000_000) -> bytes | None:
        base = str(file_name).replace("\\", "/").rsplit("/", 1)[-1]
        e = self.image_entries.get((split or "", base)) or self.image_entries.get(("", base))
        if e is None or e.size > limit:
            return None
        try:
            return e.read(limit)
        except Exception:  # noqa: BLE001
            return None

    @property
    def has_boxes(self) -> bool:
        return len(self.boxes) > 0

    @property
    def has_geometry(self) -> bool:
        return self.has_boxes and self.boxes["w"].notna().any()

    @property
    def is_empty(self) -> bool:
        return self.images.empty and self.boxes.empty and not self.tables

    @property
    def metric_columns(self) -> list[str]:
        return [c for c in self.boxes.columns if c.startswith("m_")]

    @property
    def meta_columns(self) -> list[str]:
        """Image-level columns that came from joined metadata (Excel, CSV, manifests...)."""
        return [c for c in self.images.columns if c not in IMAGE_BASE_COLS and c != "n_boxes" and not c.startswith("_")]

    def counts(self) -> dict[str, int]:
        return {
            "images": len(self.images),
            "boxes": len(self.boxes),
            "classes": int(self.boxes["class_name"].nunique()) if self.has_boxes else 0,
            "tables": len(self.tables),
        }
