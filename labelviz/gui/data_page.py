"""Browse the tables behind the charts, with an image preview that draws the boxes."""
from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QHBoxLayout, QLabel, QLineEdit, QSplitter, QTableView,
                             QVBoxLayout, QWidget)

from .. import charts
from ..model import Dataset
from .models import FrameModel


def draw_boxes(img: QImage, boxes, colors: dict) -> QPixmap:
    pm = QPixmap.fromImage(img)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    thick = max(2, round(max(img.width(), img.height()) / 400))
    font = QFont()
    font.setPixelSize(max(11, round(max(img.width(), img.height()) / 45)))
    p.setFont(font)
    for b in boxes:
        if not (b["w"] == b["w"]):
            continue
        col = QColor(colors.get(b["class_name"], "#9aa0a6"))
        p.setPen(QPen(col, thick))
        p.drawRect(QRectF(b["x"], b["y"], b["w"], b["h"]))
        label = str(b["class_name"])
        fm = p.fontMetrics()
        tw, th = fm.horizontalAdvance(label) + 6, fm.height() + 2
        ty = b["y"] - th if b["y"] - th > 0 else b["y"]
        p.fillRect(QRectF(b["x"], ty, tw, th), col)
        p.setPen(QColor("white"))
        p.drawText(QRectF(b["x"] + 3, ty, tw, th), Qt.AlignmentFlag.AlignVCenter, label)
    p.end()
    return pm


class DataPage(QWidget):
    HIDDEN = ("uid", "key")

    def __init__(self) -> None:
        super().__init__()
        self.ds: Dataset | None = None
        self.theme = charts.LIGHT
        self.combo = QComboBox()
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter rows: type any text…")
        self.filter.setClearButtonEnabled(True)
        self.count = QLabel()
        top = QHBoxLayout()
        top.addWidget(self.combo)
        top.addWidget(self.filter, 1)
        top.addWidget(self.count)
        self.view = QTableView()
        self.view.setSortingEnabled(True)
        self.view.setAlternatingRowColors(True)
        self.view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.view.verticalHeader().setDefaultSectionSize(22)
        self.preview = QLabel("Select an image or box row to preview it here.")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setWordWrap(True)
        self.preview.setMinimumWidth(320)
        self.preview.setStyleSheet("color: palette(placeholder-text);")
        self._pix: QPixmap | None = None

        split = QSplitter()
        left = QWidget()
        lay = QVBoxLayout(left)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(self.view, 1)
        split.addWidget(left)
        split.addWidget(self.preview)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        root = QVBoxLayout(self)
        root.addWidget(split)

        self._full = None
        self._search = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._apply_filter)
        self.combo.currentTextChanged.connect(self._load_table)
        self.filter.textChanged.connect(lambda *_: self._timer.start())

    def stop(self) -> None:
        self._timer.stop()

    def set_dataset(self, ds: Dataset | None, theme: charts.Theme) -> None:
        self.ds, self.theme = ds, theme
        self.combo.blockSignals(True)
        self.combo.clear()
        if ds is not None:
            self.combo.addItems(charts.frame_names(ds))
        self.combo.blockSignals(False)
        self._load_table(self.combo.currentText())

    def _source_frame(self, name: str):
        if self.ds is None:
            return None
        if name == "Images":
            return self.ds.images
        if name == "Boxes":
            return self.ds.boxes
        return self.ds.tables.get(name)

    def _load_table(self, name: str) -> None:
        df = self._source_frame(name)
        self._full, self._search = df, None
        self.filter.blockSignals(True)
        self.filter.clear()
        self.filter.blockSignals(False)
        self._set_model(df)

    def _set_model(self, df) -> None:
        model = FrameModel(df if df is not None else __import__("pandas").DataFrame())
        self.view.setModel(model)
        sel = self.view.selectionModel()
        if sel:
            sel.currentRowChanged.connect(self._row_changed)
        for i, c in enumerate(model.frame.columns):
            self.view.setColumnHidden(i, c in self.HIDDEN)
        self.view.resizeColumnsToContents()
        for i in range(model.columnCount()):
            if self.view.columnWidth(i) > 260:
                self.view.setColumnWidth(i, 260)
        total = 0 if self._full is None else len(self._full)
        self.count.setText(f"{model.rowCount():,}" + (f" of {total:,}" if model.rowCount() != total else "") + " rows")
        self._clear_preview()

    def _apply_filter(self) -> None:
        if self._full is None or self.ds is None:
            return
        text = self.filter.text().strip().lower()
        if not text:
            self._set_model(self._full)
            return
        if self._search is None:
            show = self._full.drop(columns=[c for c in self.HIDDEN if c in self._full.columns])
            self._search = show.astype(str).agg(" ".join, axis=1).str.lower()
        self._set_model(self._full[self._search.str.contains(text, regex=False).values])

    # -- preview ------------------------------------------------------------
    def _clear_preview(self, msg: str | None = None) -> None:
        self._pix = None
        self.preview.setPixmap(QPixmap())
        self.preview.setText(msg or "Select an image or box row to preview it here.")

    def _row_changed(self, cur, _prev) -> None:
        model = self.view.model()
        if self.ds is None or not cur.isValid() or model is None:
            return
        row = model.frame.iloc[cur.row()]
        if "file_name" not in row.index or "uid" not in row.index:
            return
        if not self.ds.image_entries:
            return self._clear_preview("Image previews need the image files; open the export folder or zip, not just its labels.")
        data = self.ds.image_bytes(row["file_name"], row.get("split") if isinstance(row.get("split"), str) else None)
        if data is None:
            return self._clear_preview(f"{row['file_name']}\n\nThis image is not among the opened files.")
        img = QImage.fromData(data)
        if img.isNull():
            return self._clear_preview("The image could not be decoded.")
        boxes = self.ds.boxes[self.ds.boxes["uid"] == row["uid"]]
        classes = sorted(self.ds.boxes["class_name"].unique())
        colors = charts._cat_colors(classes, self.theme)
        self._pix = draw_boxes(img.convertToFormat(QImage.Format.Format_RGB32), boxes.to_dict("records"), colors)
        self._fit()

    def _fit(self) -> None:
        if self._pix is not None:
            self.preview.setPixmap(self._pix.scaled(self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._fit()
