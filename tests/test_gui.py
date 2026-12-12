import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtWidgets import QApplication

from labelviz.demo import make_demo
from labelviz.gui.main_window import MainWindow
from labelviz.loader import load_paths


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def loaded(app, tmp_path):
    p = make_demo(tmp_path)
    ds = load_paths([p["coco_zip"], p["excel"]], keep_open=True)
    win = MainWindow()
    win.paths = [str(p["coco_zip"]), str(p["excel"])]
    win.set_dataset(ds)
    win.show()
    yield win
    win.close()


def test_every_tab_builds_charts(loaded):
    win = loaded
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
        QApplication.processEvents()
    assert len(win.pages["overview"].cards) >= 2
    assert len(win.pages["classes"].cards) >= 2
    assert len(win.pages["attributes"].cards) >= 5
    assert win.stack.currentIndex() == 1


def test_explore_changes_chart(loaded):
    ex = loaded.explore
    ex.table.setCurrentText("Boxes")
    ex.kind.setCurrentText("box")
    ex.x.setCurrentText("Lighting")
    ex.y.setCurrentText("w")
    ex._draw()
    assert ex._fig is not None and "w by Lighting" in ex._fig.axes[0].get_title("left")


def test_data_page_filter_and_preview(loaded):
    d = loaded.data
    d.combo.setCurrentText("Images")
    n = d.view.model().rowCount()
    d.filter.setText("daylight")
    d._apply_filter()
    assert 0 < d.view.model().rowCount() < n
    d.view.selectRow(0)
    d._row_changed(d.view.model().index(0, 0), None)
    assert d._pix is not None  # the jpg inside the zip was read and boxes drawn on it


def test_background_load_then_replace(app, tmp_path):
    import time

    p = make_demo(tmp_path)
    win = MainWindow()
    win.open_paths([str(p["coco_zip"])])
    t0 = time.time()
    while win.ds is None and time.time() - t0 < 20:
        app.processEvents()
        time.sleep(0.02)
    assert win.ds is not None and win.ds.counts()["images"] == 60
    win.open_paths([str(p["excel"])], add=True)
    t0 = time.time()
    while (win.ds is None or not win.ds.joins) and time.time() - t0 < 20:
        app.processEvents()
        time.sleep(0.02)
    assert win.ds.joins and win.ds.joins[0].matched == 60
    win.close()


def test_bad_file_shows_message_not_crash(app, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    bad = tmp_path / "junk.json"
    bad.write_text("{nope")
    win = MainWindow()
    win.open_paths([str(bad)])
    import time

    t0 = time.time()
    while win.ds is None and time.time() - t0 < 10:
        app.processEvents()
        time.sleep(0.02)
    assert win.ds is not None and win.ds.is_empty
    assert "Nothing readable" in win.understanding.toPlainText()
    win.close()
