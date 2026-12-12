# Label Data Visualizer

A desktop app (PyQt6) that opens label and metadata files, works out what they are, joins them
together, and charts the result. It is a separate project from Laser Labeler: it shares no code with
it and reads its files only by format.

## Run it

```
pip install -r requirements.txt
python app.py                      # open the app, then drop files or folders on it
python app.py export.zip log.xlsx  # open straight away
```

No window needed:

```
python -m labelviz export.zip log.xlsx --report report.html   # standalone HTML report
python -m labelviz export.zip --excel tables.xlsx              # everything as one workbook
python -m labelviz folder --summary                            # print what was found
```

`Try demo data` on the welcome screen builds a small Roboflow-style export plus an Excel log so you can
look around first.

## What it reads

| Format | Notes |
|---|---|
| **Roboflow COCO JSON** (`_annotations.coco.json`) | The project-name "category 0" is recognised and not counted as a class. Polygons fall back to their bounding box. |
| **Roboflow YOLO** (`data.yaml`, `images/`, `labels/`) | Class names from `data.yaml`, `classes.txt` or `obj.names`. Image sizes read from the image headers. Images with no label file count as images with zero boxes. |
| **Pascal VOC XML**, **CreateML JSON**, **Roboflow CSV** | Roboflow's "Multi-label classification" CSV and class-folder exports are read as image information. |
| **Excel** (`.xlsx`, `.xlsm`) and **CSV / TSV** | Every sheet. The header row is found even under a title block. Comma, semicolon, tab or pipe separated. Old `.xls` files must be re-saved as `.xlsx`. |
| **Laser Labeler** | Sidecar JSON, `measurements.csv`, `manifest.csv`, its COCO export. |
| **4DAI samples** (JSON) | `data` fields become image information; the `Annotations (COCO JSON)` field becomes boxes. |
| Any **JSON / JSONL** list of records | Including model output such as `{"image": ..., "predictions": [...]}` (Roboflow inference). |
| Zips, tars and folders | Read in memory. Nothing is ever extracted to disk. |

### How it decides what a table is

For each CSV or Excel sheet it looks at the columns, by name *and* by value:

* a file column + a class column + box coordinates → **boxes** (pixel or fractional; corner, width/height or centre form)
* a file column + a class column, no coordinates, one row per box → **per-box rows** (measurements)
* a file column only → **image information**, joined to the images by file name
* nothing that names an image → a plain table, kept for the Explore tab

File names are matched forgivingly: `IMG_0012_jpg.rf.<hash>.jpg` (what Roboflow writes), `IMG_0012.JPG`
and `img 0012` are the same image, so a spreadsheet that lists your *original* names still joins to a
Roboflow export. **What was found** shows how many rows matched and gives examples of those that did not.

### Class names

Laser Labeler's naming pattern is read by grammar, not a fixed list, so new objects and materials work
without changes: `las_<event>`, `obj_<object>_<material>_<colour>_<incidence>`, `component1/2`, and
`<class>__componentN`. Ordinary names (`cat`, `stop-sign`) pass through untouched.

### Several files describing the same images

A labeler output folder holds the same images as sidecars, COCO and `measurements.csv`. Counting all of
them would triple everything, so the app keeps the richest description (sidecars, then box files, then
per-box rows), skips the rest, and says which it skipped and why. Train/valid/test files of one export
are never skipped (they are meant to be added together). Switch **Skip repeated data** off in the toolbar
(or pass `--keep-repeats`) to count everything.

## The tabs

* **What was found**: a plain-language read-out: what each file was taken to be, how tables were joined,
  every column and what it was understood as, and the checks below.
* **Overview / Classes / Boxes / Attributes and metadata**: charts. Hover a mark for its exact value.
  Attributes covers things read from class names, laser measurements, and every column of your Excel/CSV
  metadata (counts, distributions, dates, boxes per image by category).
* **Explore**: pick a table, a chart type and columns, for example *Boxes* → *box* → X `Lighting`, Y `w`.
  The *Boxes* table already carries your image metadata.
* **Data**: any table, sortable and filterable. Select an image or box row to see the image with its boxes
  drawn on it (needs the image files to have been opened too).

Export: **HTML report** (one self-contained file), **Excel workbook**, **CSV files**; every chart has *Save image*.

## Checks it makes

Images with no boxes, images named in the labels but missing, zero-size or out-of-bounds boxes, exact
duplicate boxes, very small boxes, classes with fewer than 10 boxes, a 10× class imbalance, classes
defined but unused, the same picture in train and test, Excel rows that did not match any image, and
files that could not be read.

## Safety

Everything opened is treated as untrusted: archives are read member by member with a size cap, path
tricks in zip names are ignored, XML containing a `DOCTYPE`/`ENTITY` is refused, YAML is read with
`safe_load`, exports neutralise cells that start with `=`, and the HTML report escapes every name.

## Limits worth knowing

* Reads files; it does not edit labels or call Roboflow/4DAI.
* Roboflow TFRecord / binary formats are not read. Old `.xls` is not read.
* Image sizes for YOLO are read for up to 8,000 images; beyond that, box sizes are shown as fractions.
* Tested with pandas 2.3 and 3.0, matplotlib 3.9 and 3.11.

## Tests

```
pip install -r requirements-dev.txt
QT_QPA_PLATFORM=offscreen python -m pytest
```
