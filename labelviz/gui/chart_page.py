"""A scrolling page of chart cards, built the first time it is shown."""
from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                             QToolTip, QVBoxLayout, QWidget)

from .. import charts
from ..model import Dataset


class ChartCanvas(FigureCanvasQTAgg):
    """Matplotlib canvas with hover tooltips and a fixed size (charts are laid out in inches)."""

    def __init__(self, fig) -> None:
        super().__init__(fig)
        self.setFixedSize(int(fig.get_figwidth() * fig.dpi), int(fig.get_figheight() * fig.dpi))
        self.setMouseTracking(True)
        self.mpl_connect("motion_notify_event", self._hover)
        self.mpl_connect("figure_leave_event", lambda e: QToolTip.hideText())

    def _hover(self, event) -> None:
        try:
            text = charts.tip_for(self.figure, event)
        except Exception:  # noqa: BLE001 - a tooltip must never raise into the event loop
            text = None
        if text:
            QToolTip.showText(QCursor.pos(), text, self)
        else:
            QToolTip.hideText()


def save_figure_dialog(parent, fig, default: str) -> None:
    path, _ = QFileDialog.getSaveFileName(parent, "Save chart as image", default, "PNG image (*.png);;SVG (*.svg);;PDF (*.pdf)")
    if path:
        fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())


class ChartCard(QFrame):
    def __init__(self, spec: charts.ChartSpec, fig) -> None:
        super().__init__()
        self.spec, self.fig = spec, fig
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 8)
        self.canvas = ChartCanvas(fig)
        lay.addWidget(self.canvas)
        row = QHBoxLayout()
        if spec.hint:
            hint = QLabel(spec.hint)
            hint.setWordWrap(True)
            hint.setStyleSheet("color: palette(placeholder-text);")
            row.addWidget(hint, 1)
        else:
            row.addStretch(1)
        save = QPushButton("Save image…")
        save.setFlat(True)
        save.clicked.connect(lambda: save_figure_dialog(self, fig, f"{spec.id}.png"))
        row.addWidget(save)
        row.setContentsMargins(4, 0, 4, 0)
        lay.addLayout(row)
        self.setFrameShape(QFrame.Shape.NoFrame)


class ChartPage(QScrollArea):
    def __init__(self, group: str, empty_text: str) -> None:
        super().__init__()
        self.group, self.empty_text = group, empty_text
        self.ds: Dataset | None = None
        self.theme = charts.LIGHT
        self._dirty = False
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._body = QWidget()
        self._lay = QVBoxLayout(self._body)
        self._lay.setContentsMargins(16, 12, 16, 24)
        self._lay.setSpacing(6)
        self._lay.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.setWidget(self._body)
        self.cards: list[ChartCard] = []

    def set_dataset(self, ds: Dataset | None, theme: charts.Theme) -> None:
        self.ds, self.theme = ds, theme
        self._dirty = True
        self._clear()
        if self.isVisible():
            self.ensure_built()

    def _clear(self) -> None:
        self.cards.clear()
        while self._lay.count():
            item = self._lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def ensure_built(self) -> None:
        if not self._dirty or self.ds is None:
            return
        self._dirty = False
        self.setCursor(Qt.CursorShape.WaitCursor)
        try:
            specs = [s for s in charts.gallery(self.ds) if s.group == self.group]
            if not specs:
                lab = QLabel(self.empty_text)
                lab.setWordWrap(True)
                lab.setStyleSheet("color: palette(placeholder-text); padding: 24px;")
                self._lay.addWidget(lab)
            last = None
            for sp in specs:
                if sp.section and sp.section != last:
                    head = QLabel(sp.section)
                    head.setStyleSheet("font-weight: 600; font-size: 14px; padding: 14px 4px 2px 4px;")
                    self._lay.addWidget(head)
                    last = sp.section
                fig = charts.build_safely(sp, self.ds, self.theme)
                card = ChartCard(sp, fig)
                self.cards.append(card)
                self._lay.addWidget(card)
        finally:
            self.unsetCursor()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.ensure_built()
