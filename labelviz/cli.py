"""Command line: open the app, or make a report without opening a window."""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="labelviz", description="Read label and metadata files, understand them, chart them.")
    ap.add_argument("paths", nargs="*", help="files, folders or zips to open")
    ap.add_argument("--report", metavar="FILE.html", help="write an HTML report and exit (no window)")
    ap.add_argument("--excel", metavar="FILE.xlsx", help="write the combined tables to Excel and exit")
    ap.add_argument("--keep-repeats", action="store_true", help="count files that repeat the same images too (default: skip them)")
    ap.add_argument("--summary", action="store_true", help="print what was found and exit")
    args = ap.parse_args(argv)

    if args.report or args.excel or args.summary:
        from . import report
        from .loader import load_paths

        if not args.paths:
            ap.error("give at least one file, folder or zip")
        ds = load_paths(args.paths, dedupe=not args.keep_repeats)
        if args.summary or not (args.report or args.excel):
            print(report.headline(ds))
            for i in ds.issues:
                print(f"  [{i.level}] {i.message}")
            for heading, lines in report.describe(ds):
                print(f"\n{heading}")
                for l in lines:
                    print(f"  {l}")
        if args.report:
            open(args.report, "w", encoding="utf-8").write(report.html_report(ds))
            print(f"wrote {args.report}")
        if args.excel:
            report.export_excel(ds, args.excel)
            print(f"wrote {args.excel}")
        return 0 if not ds.is_empty else 1

    from PyQt6.QtWidgets import QApplication

    from .gui.main_window import MainWindow

    app = QApplication(sys.argv[:1])
    app.setApplicationName("Label Data Visualizer")
    app.setStyle("Fusion")
    win = MainWindow()
    win.dedupe = not args.keep_repeats
    win.show()
    if args.paths:
        win.open_paths(args.paths)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
