"""Build any chart from any table: pick a table, a chart type and columns."""
from __future__ import annotations

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QComboBox, QFormLayout, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                             QVBoxLayout, QWidget)

from .. import charts
from ..model import Dataset
from .chart_page import ChartCanvas, save_figure_dialog

NONE = "(none)"
KIND_HELP = {
    "bar": "Counts rows per value of X. Choose a number for Y and an aggregate to compare averages or totals instead. 'Split by' stacks the bars.",
    "histogram": "How a number is spread out. 'Split by' stacks groups.",
    "box": "Compare a number (Y) across the values of X: median, middle half, outliers.",
    "scatter": "Two numbers against each other; 'Split by' colours points (first 3 groups).",
    "line over time": "Rows (or an aggregate of Y) per hour / day / week / month of a date column X.",
    "heatmap": "How often each pair of X and Y values occurs together.",
}


class ExplorePage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.ds: Dataset | None = None
        self.theme = charts.LIGHT
        self._frames: dict = {}
        self._fig = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._draw)

        self.table = QComboBox()
        self.kind = QComboBox()
        self.kind.addItems(charts.KINDS)
        self.x, self.y, self.color = QComboBox(), QComboBox(), QComboBox()
        self.agg = QComboBox()
        self.agg.addItems(["count", "mean", "median", "sum", "max", "min"])
        for c in (self.x, self.y, self.color):
            c.setMinimumWidth(180)
            c.setMaxVisibleItems(25)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        form.addRow("Table", self.table)
        form.addRow("Chart", self.kind)
        form.addRow("X", self.x)
        form.addRow("Y", self.y)
        form.addRow("Split by", self.color)
        form.addRow("Aggregate", self.agg)
        side = QVBoxLayout()
        side.addLayout(form)
        self.help = QLabel()
        self.help.setWordWrap(True)
        self.help.setStyleSheet("color: palette(placeholder-text);")
        self.help.setText(KIND_HELP["bar"])
        side.addWidget(self.help)
        save = QPushButton("Save image…")
        save.clicked.connect(lambda: self._fig and save_figure_dialog(self, self._fig, "explore.png"))
        side.addWidget(save)
        side.addStretch(1)
        panel = QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(320)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.holder = QWidget()
        self.holder_lay = QVBoxLayout(self.holder)
        self.holder_lay.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.scroll.setWidget(self.holder)

        root = QHBoxLayout(self)
        root.addWidget(panel)
        root.addWidget(self.scroll, 1)

        self.table.currentTextChanged.connect(self._table_changed)
        self.kind.currentTextChanged.connect(self._kind_changed)
        for c in (self.x, self.y, self.color, self.agg):
            c.currentTextChanged.connect(lambda *_: self._timer.start())

    # -- data ---------------------------------------------------------------
    def set_dataset(self, ds: Dataset | None, theme: charts.Theme) -> None:
        self.ds, self.theme = ds, theme
        self._frames.clear()
        for c in (self.table,):
            c.blockSignals(True)
            c.clear()
            if ds is not None:
                c.addItems(charts.frame_names(ds))
            c.blockSignals(False)
        if ds is not None and self.table.count():
            self._table_changed(self.table.currentText())
        else:
            self._show(charts.message_figure(theme, "Explore", "Open some files to start."))

    def _frame(self):
        name = self.table.currentText()
        if name not in self._frames and self.ds is not None:
            self._frames[name] = charts.explore_frame(self.ds, name)
        return self._frames.get(name)

    def _table_changed(self, _name: str) -> None:
        df = self._frame()
        if df is None or df.empty:
            return
        kinds = charts.column_kinds(df)
        self._kinds = kinds
        allcols = list(dict.fromkeys(kinds["category"] + kinds["numeric"] + kinds["date"] + [c for c in df.columns]))
        for combo, none in ((self.x, False), (self.y, True), (self.color, True)):
            combo.blockSignals(True)
            combo.clear()
            if none:
                combo.addItem(NONE)
            combo.addItems([str(c) for c in allcols])
            combo.blockSignals(False)
        self._defaults()
        self._timer.start()

    def _kind_changed(self, kind: str) -> None:
        self.help.setText(KIND_HELP.get(kind, ""))
        self._defaults()
        self._timer.start()

    def _defaults(self) -> None:
        """Sensible starting columns for the chosen chart type."""
        k = getattr(self, "_kinds", None)
        if not k:
            return
        kind = self.kind.currentText()
        cat, num, date = k["category"], k["numeric"], k["date"]
        pref_cat = next((c for c in ("class_name", "split") if c in cat), cat[0] if cat else None)
        meta_cat = next((c for c in cat if c not in ("class_name", "split", "family", "file_name", "source", "image_id")), pref_cat)
        pick = {
            "bar": (pref_cat, None), "histogram": (num[0] if num else None, None),
            "box": (meta_cat, num[0] if num else None),
            "scatter": (num[0] if num else None, num[1] if len(num) > 1 else (num[0] if num else None)),
            "line over time": (date[0] if date else None, None),
            "heatmap": (pref_cat, meta_cat if meta_cat != pref_cat else (cat[1] if len(cat) > 1 else None)),
        }[kind]
        for combo, val in ((self.x, pick[0]), (self.y, pick[1])):
            combo.blockSignals(True)
            combo.setCurrentText(str(val) if val else NONE if combo is self.y else combo.itemText(0))
            combo.blockSignals(False)
        self.color.blockSignals(True)
        self.color.setCurrentText(NONE)
        self.color.blockSignals(False)

    def stop(self) -> None:
        self._timer.stop()

    def _draw(self) -> None:
        try:
            df = self._frame()
            if df is None:
                return
            val = lambda c: None if c.currentText() in ("", NONE) else c.currentText()  # noqa: E731
            fig = charts.explore(df, self.theme, self.kind.currentText(), val(self.x), val(self.y), val(self.color), self.agg.currentText())
            self._show(fig)
        except RuntimeError:
            # the window was closed and its widgets deleted while the debounce timer was pending
            return

    def _show(self, fig) -> None:
        while self.holder_lay.count():
            item = self.holder_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._fig = fig
        self.holder_lay.addWidget(ChartCanvas(fig))
