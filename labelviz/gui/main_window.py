"""The application window."""
from __future__ import annotations

import tempfile
from pathlib import Path

from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMenu, QMessageBox,
                             QProgressBar, QPushButton, QStackedWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from .. import charts, report
from ..loader import load_paths
from ..model import Dataset
from .chart_page import ChartPage
from .data_page import DataPage
from .explore_page import ExplorePage
from .understanding_page import UnderstandingPage

FILE_FILTER = ("Label and metadata files (*.zip *.tar *.tgz *.json *.jsonl *.csv *.tsv *.xlsx *.xlsm *.xml *.txt *.yaml *.yml);;All files (*)")

WELCOME = """
<h1 style='margin-bottom:0'>Label Data Visualizer</h1>
<p style='font-size:15px'>Drop files or folders anywhere in this window, or use the buttons below.</p>
<p>It reads, and works out what each file is:</p>
<ul>
<li><b>Roboflow exports</b>: COCO JSON, YOLO, Pascal VOC, CreateML, CSV, as a zip or an unpacked folder</li>
<li><b>Excel and CSV</b>: image metadata (lighting, operator, dates…) joined to the images by file name, or boxes kept in a sheet</li>
<li><b>Laser Labeler</b> files: sidecar JSON, measurements.csv, manifest.csv, and 4DAI samples</li>
<li>Any JSON or JSONL list of records</li>
</ul>
<p>Nothing is uploaded or unpacked to disk; files are only read.</p>
"""


class _Worker(QObject):
    progress = pyqtSignal(str, float)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, paths: list[str], dedupe: bool = True) -> None:
        super().__init__()
        self.paths = paths
        self.dedupe = dedupe

    def run(self) -> None:
        try:
            ds = load_paths(self.paths, lambda m, f: self.progress.emit(m, f), keep_open=True, dedupe=self.dedupe)
            self.done.emit(ds)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Label Data Visualizer")
        self.resize(1280, 860)
        self.setAcceptDrops(True)
        self.ds: Dataset | None = None
        self.paths: list[str] = []
        self.dedupe = True
        self._jobs: dict[int, tuple] = {}  # job id -> (thread, worker); deliberately NOT parented to any widget
        self._job_id = 0
        self._demo_dir: tempfile.TemporaryDirectory | None = None
        self.theme = self._theme_from_palette()

        # ---- welcome page
        text = QLabel(WELCOME)
        text.setTextFormat(Qt.TextFormat.RichText)
        text.setWordWrap(True)
        text.setMaximumWidth(700)
        text.setMinimumHeight(340)
        text.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.btn_files = QPushButton("Open files…")
        self.btn_folder = QPushButton("Open folder…")
        self.btn_demo = QPushButton("Try demo data")
        for b in (self.btn_files, self.btn_folder, self.btn_demo):
            b.setMinimumHeight(36)
        row = QHBoxLayout()
        row.addStretch(1)
        for b in (self.btn_files, self.btn_folder, self.btn_demo):
            row.addWidget(b)
        row.addStretch(1)
        welcome = QWidget()
        wl = QVBoxLayout(welcome)
        wl.addStretch(1)
        wl.addWidget(text, 0, Qt.AlignmentFlag.AlignHCenter)
        wl.addLayout(row)
        wl.addStretch(2)

        # ---- results
        self.understanding = UnderstandingPage()
        self.pages = {
            "overview": ChartPage("overview", "Open files with images or boxes to see an overview."),
            "classes": ChartPage("classes", "No classes found. This needs boxes or per-box rows with a class column."),
            "boxes": ChartPage("boxes", "No box coordinates found, so there are no size or position charts."),
            "attributes": ChartPage("attributes", "Nothing to show here yet. This page charts attributes read from class names, laser measurements, and your Excel / CSV metadata columns."),
        }
        self.explore = ExplorePage()
        self.data = DataPage()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.understanding, "What was found")
        self.tabs.addTab(self.pages["overview"], "Overview")
        self.tabs.addTab(self.pages["classes"], "Classes")
        self.tabs.addTab(self.pages["boxes"], "Boxes")
        self.tabs.addTab(self.pages["attributes"], "Attributes and metadata")
        self.tabs.addTab(self.explore, "Explore")
        self.tabs.addTab(self.data, "Data")

        self.stack = QStackedWidget()
        self.stack.addWidget(welcome)
        self.stack.addWidget(self.tabs)
        self.setCentralWidget(self.stack)

        # ---- toolbar
        bar = self.addToolBar("Main")
        bar.setMovable(False)
        for label, fn in (("Open files…", self.choose_files), ("Open folder…", self.choose_folder), ("Add files…", self.add_files)):
            act = QAction(label, self)
            act.triggered.connect(fn)
            bar.addAction(act)
        self.act_add = bar.actions()[-1]
        self.act_add.setEnabled(False)
        self.act_dedupe = QAction("Skip repeated data", self)
        self.act_dedupe.setCheckable(True)
        self.act_dedupe.setChecked(True)
        self.act_dedupe.setToolTip("When several files describe the same images (sidecars + COCO + measurements.csv), use only the richest one so nothing is counted twice.")
        self.act_dedupe.toggled.connect(self._dedupe_toggled)
        bar.addAction(self.act_dedupe)
        export = QToolButton()
        export.setText("Export ▾")
        export.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(export)
        self.export_actions = []
        for label, fn in (("HTML report…", self.export_html), ("Excel workbook…", self.export_excel), ("CSV files…", self.export_csv)):
            a = menu.addAction(label)
            a.triggered.connect(fn)
            a.setEnabled(False)
            self.export_actions.append(a)
        export.setMenu(menu)
        bar.addWidget(export)

        self.status = QLabel("")
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setRange(0, 100)
        self.progress.hide()
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().addPermanentWidget(self.progress)

        self.btn_files.clicked.connect(self.choose_files)
        self.btn_folder.clicked.connect(self.choose_folder)
        self.btn_demo.clicked.connect(self.load_demo)
        self.tabs.currentChanged.connect(lambda i: getattr(self.tabs.widget(i), "ensure_built", lambda: None)())

    # ------------------------------------------------------------------ theme
    @staticmethod
    def _theme_from_palette() -> charts.Theme:
        app = QApplication.instance()
        dark = app is not None and app.palette().window().color().lightness() < 128
        return charts.DARK if dark else charts.LIGHT

    # ------------------------------------------------------------------ input
    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.open_paths(paths, add=self.ds is not None and bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier))

    def choose_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Open label and metadata files", "", FILE_FILTER)
        if paths:
            self.open_paths(paths)

    def add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add files to what is loaded", "", FILE_FILTER)
        if paths:
            self.open_paths(paths, add=True)

    def choose_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Open a folder")
        if d:
            self.open_paths([d])

    def load_demo(self) -> None:
        from ..demo import make_demo

        self._demo_dir = tempfile.TemporaryDirectory(prefix="labelviz_demo_")
        p = make_demo(self._demo_dir.name)
        self.open_paths([str(p["coco_zip"]), str(p["excel"])])

    def open_paths(self, paths: list[str], add: bool = False) -> None:
        self.paths = (self.paths + [p for p in paths if p not in self.paths]) if add else list(paths)
        self._start(self.paths)

    # ---------------------------------------------------------------- loading
    def _start(self, paths: list[str]) -> None:
        self._job_id += 1
        job_id = self._job_id
        worker = _Worker(paths, self.dedupe)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(lambda m, f, j=job_id: self._on_progress(j, m, f))
        worker.done.connect(lambda ds, j=job_id: self._on_done(j, ds))
        worker.failed.connect(lambda msg, j=job_id: self._on_failed(j, msg))
        # each job ends its own thread; the reference is kept until the thread has really stopped,
        # so replacing a load that is still running can never destroy a running QThread
        worker.done.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(lambda j=job_id: self._jobs.pop(j, None))
        self._jobs[job_id] = (thread, worker)
        self.progress.setValue(0)
        self.progress.show()
        self.status.setText("Reading…")
        thread.start()

    def _finish_job(self) -> None:
        self.progress.hide()

    def _wait_all(self) -> None:
        for thread, _ in list(self._jobs.values()):
            thread.quit()
            thread.wait(30000)

    def _on_progress(self, job: int, msg: str, frac: float) -> None:
        if job == self._job_id:
            self.status.setText(msg)
            self.progress.setValue(int(frac * 100))

    def _on_failed(self, job: int, msg: str) -> None:
        if job != self._job_id:
            return
        self._finish_job()
        self.status.setText("Could not read those files.")
        QMessageBox.warning(self, "Could not read the files", msg)

    def _on_done(self, job: int, ds: Dataset) -> None:
        if job != self._job_id:
            ds.close()
            return
        self._finish_job()
        self.set_dataset(ds)

    def set_dataset(self, ds: Dataset | None) -> None:
        old, self.ds = self.ds, ds
        self.understanding.set_dataset(ds)
        for page in self.pages.values():
            page.set_dataset(ds, self.theme)
        self.explore.set_dataset(ds, self.theme)
        self.data.set_dataset(ds, self.theme)
        if old is not None:
            old.close()
        ok = ds is not None and not ds.is_empty
        for a in self.export_actions:
            a.setEnabled(ok)
        self.act_add.setEnabled(ds is not None)
        self.stack.setCurrentIndex(1 if ds is not None else 0)
        if ds is not None:
            self.tabs.setCurrentIndex(0)
            self.status.setText(report.headline(ds))
            self.setWindowTitle(f"Label Data Visualizer: {', '.join(Path(p).name for p in self.paths[:2])}{'…' if len(self.paths) > 2 else ''}")

    def _dedupe_toggled(self, on: bool) -> None:
        self.dedupe = on
        if self.paths and self.ds is not None:
            self._start(self.paths)

    # ----------------------------------------------------------------- export
    def _need_ds(self) -> bool:
        return self.ds is not None and not self.ds.is_empty

    def export_html(self) -> None:
        if not self._need_ds():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save report", "label_data_report.html", "HTML (*.html)")
        if path:
            self.setCursor(Qt.CursorShape.WaitCursor)
            try:
                Path(path).write_text(report.html_report(self.ds), encoding="utf-8")
            finally:
                self.unsetCursor()
            self.status.setText(f"Saved {path}")

    def export_excel(self) -> None:
        if not self._need_ds():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save workbook", "label_data.xlsx", "Excel (*.xlsx)")
        if path:
            report.export_excel(self.ds, path)
            self.status.setText(f"Saved {path}")

    def export_csv(self) -> None:
        if not self._need_ds():
            return
        d = QFileDialog.getExistingDirectory(self, "Save images.csv and boxes.csv into…")
        if d:
            files = report.export_csvs(self.ds, d)
            self.status.setText("Saved " + ", ".join(f.name for f in files))

    def closeEvent(self, e) -> None:
        self._job_id += 1
        self.explore.stop()
        self.data.stop()
        self._wait_all()
        if self.ds is not None:
            self.ds.close()
        if self._demo_dir is not None:
            self._demo_dir.cleanup()
        super().closeEvent(e)
