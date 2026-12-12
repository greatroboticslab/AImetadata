"""'What was found': the plain-language read-out of everything that was opened."""
from __future__ import annotations

import html

from PyQt6.QtWidgets import QTextBrowser

from .. import report
from ..model import Dataset

TAG = {"error": "#c0292a", "warn": "#b25c00", "info": "#5f6b7a"}


def _e(s) -> str:
    return html.escape(str(s))


def render(ds: Dataset) -> str:
    c = ds.counts()
    out = [f"<h2 style='margin-bottom:2px'>{_e(report.headline(ds))}</h2>"]
    stats = "  ".join(f"<b style='font-size:18px'>{v:,}</b> {k}" for k, v in c.items() if v)
    out.append(f"<p>{stats}</p>")
    if ds.issues:
        out.append("<h3>Things to check</h3>")
        for i in ds.issues:
            ex = f" <i>e.g. {_e(', '.join(i.examples))}</i>" if i.examples else ""
            out.append(f"<p style='margin:3px 0'><b style='color:{TAG[i.level]}'>{i.level.upper()}</b>&nbsp; {_e(i.message)}{ex}</p>")
    else:
        out.append("<p><b style='color:#1b7a2f'>No problems found.</b></p>")
    for heading, lines in report.describe(ds):
        out.append(f"<h3>{_e(heading)}</h3><ul>" + "".join(f"<li>{_e(l)}</li>" for l in lines) + "</ul>")
    rows = report.column_rows(ds)
    if rows:
        out.append("<h3>Columns and what each was understood as</h3><table cellpadding='3' cellspacing='0' width='100%'>")
        out.append("<tr>" + "".join(f"<th align='left'>{_e(k)}</th>" for k in rows[0]) + "</tr>")
        for r in rows:
            out.append("<tr>" + "".join(f"<td>{_e(v)}</td>" for v in r.values()) + "</tr>")
        out.append("</table>")
    return "".join(out)


class UnderstandingPage(QTextBrowser):
    def __init__(self) -> None:
        super().__init__()
        self.setOpenExternalLinks(False)
        self.setStyleSheet("QTextBrowser { padding: 12px; }")

    def set_dataset(self, ds: Dataset | None) -> None:
        self.setHtml(render(ds) if ds is not None else "")
