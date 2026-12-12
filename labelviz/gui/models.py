"""A read-only Qt table model over a pandas DataFrame."""
from __future__ import annotations

import math

import pandas as pd
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt


def format_cell(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NaT:
        return ""
    if isinstance(v, float):
        return f"{v:.0f}" if v.is_integer() and abs(v) < 1e15 else f"{v:.4g}"
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d %H:%M")
    s = str(v)
    return s if len(s) <= 200 else s[:199] + "…"


class FrameModel(QAbstractTableModel):
    def __init__(self, df: pd.DataFrame, parent=None) -> None:
        super().__init__(parent)
        self._df = df.reset_index(drop=True)

    @property
    def frame(self) -> pd.DataFrame:
        return self._df

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._df)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._df.columns)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        v = self._df.iat[index.row(), index.column()]
        if role == Qt.ItemDataRole.DisplayRole:
            return format_cell(v)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            num = isinstance(v, (int, float)) and not isinstance(v, bool)
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter) if num else int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        return str(self._df.columns[section]) if orientation == Qt.Orientation.Horizontal else str(section + 1)

    def sort(self, column: int, order=Qt.SortOrder.AscendingOrder) -> None:
        self.layoutAboutToBeChanged.emit()
        name = self._df.columns[column]
        try:
            self._df = self._df.sort_values(name, ascending=order == Qt.SortOrder.AscendingOrder, kind="stable", na_position="last").reset_index(drop=True)
        except TypeError:
            self._df = self._df.sort_values(name, key=lambda s: s.astype(str), ascending=order == Qt.SortOrder.AscendingOrder).reset_index(drop=True)
        self.layoutChanged.emit()
