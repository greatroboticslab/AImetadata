import pytest

from labelviz import charts, report
from labelviz.demo import make_demo
from labelviz.loader import load_paths


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    p = make_demo(tmp_path_factory.mktemp("demo"))
    return load_paths([p["coco_zip"], p["excel"]])


@pytest.mark.parametrize("theme", [charts.LIGHT, charts.DARK], ids=["light", "dark"])
def test_every_gallery_chart_draws(ds, theme):
    specs = charts.gallery(ds)
    assert len(specs) > 15
    for sp in specs:
        fig = charts.build_safely(sp, ds, theme)
        fig.canvas.draw()
        assert "could not be drawn" not in "".join(t.get_text() for t in fig.texts + fig.axes[0].texts), sp.id


@pytest.mark.parametrize("kind,x,y,c", [
    ("bar", "Lighting", None, "split"), ("bar", "Operator", "Exposure (ms)", None), ("box", "Lighting", "w", None),
    ("scatter", "w", "h", "family"), ("line over time", "Captured on", None, "Operator"),
    ("heatmap", "Lighting", "Operator", None), ("histogram", "Distance (cm)", None, "split")])
def test_explore_kinds(ds, kind, x, y, c):
    df = charts.explore_frame(ds, "Boxes")
    fig = charts.explore(df, charts.LIGHT, kind, x, y, c, "mean" if y else "count")
    fig.canvas.draw()
    assert len(fig.axes) >= 1 and "Pick" not in "".join(t.get_text() for t in fig.axes[0].texts)


def test_explore_asks_for_missing_choice(ds):
    fig = charts.explore(charts.explore_frame(ds, "Boxes"), charts.LIGHT, "scatter", "w", None, None, "count")
    assert any("Pick" in t.get_text() for t in fig.axes[0].texts)


def test_tooltips_find_bars(ds):
    from types import SimpleNamespace

    spec = next(s for s in charts.gallery(ds) if s.id == "class_counts")
    fig = charts.build_safely(spec, ds, charts.LIGHT)
    fig.canvas.draw()
    ax = fig.axes[0]
    bar = ax.patches[0]
    x, y = ax.transData.transform((bar.get_width() / 2, bar.get_y() + bar.get_height() / 2))
    ev = SimpleNamespace(inaxes=ax, x=x, y=y, xdata=0, ydata=0, canvas=fig.canvas, name="motion_notify_event", button=None, key=None, guiEvent=None)
    tip = charts.tip_for(fig, ev)
    assert tip and "las_first-incidence" in tip


def test_palette_passes_validator():
    import shutil
    import subprocess

    script = "/tmp/claude-0/bundled-skills/2.1.341/19d6b9aa8a7788437f6af206b1890cf0/dataviz/scripts/validate_palette.js"
    import os

    if not (shutil.which("node") and os.path.exists(script)):
        pytest.skip("validator not available")
    r = subprocess.run(["node", script, ",".join(charts.CAT_LIGHT), "--mode", "light"], capture_output=True, text=True)
    assert "FAIL" not in r.stdout.upper().replace("0 FAIL", "")


def test_html_report_escapes_untrusted_names(tmp_path):
    f = tmp_path / "<script>alert(1)<x>.csv"
    f.write_text("file,class,xmin,ymin,xmax,ymax\n\"<img src=x onerror=alert(1)>.jpg\",cat,1,1,20,20\n")
    ds = load_paths([f])
    out = report.html_report(ds)
    assert "<script>alert(1)" not in out and "&lt;script&gt;" in out and "<img src=x" not in out


def test_excel_export_neutralises_formulas(tmp_path):
    import openpyxl

    f = tmp_path / "m.csv"
    f.write_text("file,class,xmin,ymin,xmax,ymax\na.jpg,=HYPERLINK(\"http://x\"),1,1,20,20\n")
    ds = load_paths([f])
    out = report.export_excel(ds, tmp_path / "o.xlsx")
    wb = openpyxl.load_workbook(out)
    vals = [c.value for ws in wb for row in ws.iter_rows() for c in row if isinstance(c.value, str)]
    assert not any(v.startswith("=") for v in vals)


def test_cli_report(tmp_path, capsys):
    from labelviz.cli import main

    p = make_demo(tmp_path)
    out = tmp_path / "r.html"
    assert main([str(p["coco_zip"]), str(p["excel"]), "--report", str(out)]) == 0
    assert out.stat().st_size > 50_000
