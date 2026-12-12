import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from labelviz.demo import make_demo
from labelviz.loader import load_paths
from labelviz.names import image_key


def jpg(w=100, h=50):
    b = io.BytesIO()
    Image.new("RGB", (w, h)).save(b, "JPEG")
    return b.getvalue()


def write(p: Path, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data if isinstance(data, bytes) else data.encode())
    return p


def issue_codes(ds):
    return {i.code for i in ds.issues}


# ------------------------------------------------------------------- keys ---
@pytest.mark.parametrize("a,b", [
    ("train/IMG_0012_jpg.rf.9fa1c3d4e5f60718293a4b5c6d7e8f90.jpg", "IMG_0012.JPG"),
    ("IMG 0012.jpg", "img-0012"),
    (12.0, "12.jpg"),
    ("C:\\pics\\Sample A.png", "sample_a"),
])
def test_image_key_equivalences(a, b):
    assert image_key(a) == image_key(b)


# ------------------------------------------------------------- roboflow ---
def test_demo_coco_zip_plus_excel(tmp_path):
    paths = make_demo(tmp_path)
    ds = load_paths([paths["coco_zip"], paths["excel"]])
    assert ds.counts()["images"] == 60
    assert set(ds.images["split"]) == {"train", "valid", "test"}
    assert "laser-demo" not in set(ds.boxes["class_name"])  # project-name category is not a class
    assert ds.info["project"] == "laser-demo"
    j = ds.joins[0]
    assert (j.matched, j.total) == (60, 60) and j.mode == "merged into images"
    assert {"Lighting", "Operator", "Captured on"} <= set(ds.images.columns)
    assert pd.api.types.is_datetime64_any_dtype(ds.images["Captured on"])
    assert "out_of_bounds" in issue_codes(ds)
    assert ds.boxes[ds.boxes.class_name.str.startswith("las_")]["family"].eq("laser").all()


def test_decoded_object_fields(tmp_path):
    ds = load_paths([make_demo(tmp_path)["coco_zip"]])
    pen = ds.boxes[ds.boxes.class_name == "obj_pen_rubber_red_first"].iloc[0]
    assert (pen["object"], pen["material"], pen["color"], pen["incidence"]) == ("pen", "rubber", "red", "first")


def test_roboflow_csv(tmp_path):
    f = write(tmp_path / "_annotations.csv",
              "filename,width,height,class,xmin,ymin,xmax,ymax\n"
              "a_jpg.rf.abcdef0123456789.jpg,640,480,cat,10,20,110,220\n"
              "a_jpg.rf.abcdef0123456789.jpg,640,480,dog,300,100,400,200\n"
              "b_jpg.rf.0123456789abcdef.jpg,640,480,cat,5,5,50,50\n")
    ds = load_paths([f])
    assert ds.counts()["images"] == 2 and ds.counts()["boxes"] == 3
    b = ds.boxes.iloc[0]
    assert (b.x, b.y, b.w, b.h) == (10, 20, 100, 200)
    assert b.nw == pytest.approx(100 / 640)
    assert ds.images.width.eq(640).all()


def test_roboflow_yolo_zip(tmp_path):
    z = tmp_path / "yolo.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("data.yaml", "names: ['cat', 'dog']\nnc: 2\nroboflow:\n  workspace: lab\n  project: pets\n  version: 4\n")
        zf.writestr("train/images/a.jpg", jpg(200, 100))
        zf.writestr("train/images/b.jpg", jpg(200, 100))
        zf.writestr("train/labels/a.txt", "0 0.5 0.5 0.2 0.4\n1 0.25 0.25 0.1 0.1\n")
        zf.writestr("valid/images/c.jpg", jpg(100, 100))
        zf.writestr("valid/labels/c.txt", "")
        zf.writestr("README.dataset.txt", "hello")
    ds = load_paths([z])
    assert ds.counts()["images"] == 3 and ds.counts()["boxes"] == 2
    assert set(ds.boxes.class_name) == {"cat", "dog"}
    first = ds.boxes[ds.boxes.class_name == "cat"].iloc[0]
    assert first.w == pytest.approx(40) and first.h == pytest.approx(40) and first.x == pytest.approx(80)
    assert ds.info["roboflow"]["project"] == "pets"
    assert sorted(ds.images.n_boxes) == [0, 0, 2]  # b.jpg has no label file, c.txt is empty
    assert set(ds.images.split) == {"train", "valid"}


def test_yolo_without_names_or_images(tmp_path):
    z = tmp_path / "labels_only.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("labels/a.txt", "3 0.5 0.5 0.2 0.2\n")
    ds = load_paths([z])
    assert ds.boxes.class_name.iloc[0] == "class 3"
    assert ds.boxes.w.isna().all() and ds.boxes.nw.notna().all()
    assert not ds.has_geometry


def test_voc_folder_and_entity_refusal(tmp_path):
    good = ("<annotation><filename>x.jpg</filename><size><width>100</width><height>80</height></size>"
            "<object><name>cat</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>51</xmax><ymax>42</ymax></bndbox></object></annotation>")
    write(tmp_path / "voc" / "x.xml", good)
    write(tmp_path / "voc" / "evil.xml", '<?xml version="1.0"?><!DOCTYPE a [<!ENTITY b "bbbb">]><annotation><filename>&b;</filename></annotation>')
    ds = load_paths([tmp_path / "voc"])
    assert ds.counts()["boxes"] == 1 and (ds.boxes.w.iloc[0], ds.boxes.h.iloc[0]) == (50, 40)
    assert any("DOCTYPE" in w for w in ds.warnings)


def test_createml_centre_coordinates(tmp_path):
    f = write(tmp_path / "_annotations.createml.json", json.dumps(
        [{"image": "a.jpg", "annotations": [{"label": "cat", "coordinates": {"x": 60, "y": 70, "width": 20, "height": 40}}]}]))
    ds = load_paths([f])
    b = ds.boxes.iloc[0]
    assert (b.x, b.y, b.w, b.h) == (50, 50, 20, 40)


# ------------------------------------------------------- excel and tables ---
def test_excel_boxes_with_normalised_coordinates(tmp_path):
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.append(["Image", "Label", "x_center", "y_center", "width", "height", "Image Width", "Image Height"])
    ws.append(["p1.jpg", "weld", 0.5, 0.5, 0.2, 0.1, 1000, 500])
    ws.append(["p1.jpg", "crack", 0.1, 0.1, 0.05, 0.05, 1000, 500])
    f = tmp_path / "labels.xlsx"
    wb.save(f)
    ds = load_paths([f])
    assert ds.counts()["boxes"] == 2
    b = ds.boxes[ds.boxes.class_name == "weld"].iloc[0]
    assert (b.w, b.h) == (200, 50) and (b.x, b.y) == (400, 225)


def test_excel_unmatched_names_are_reported(tmp_path):
    paths = make_demo(tmp_path)
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.append(["file", "note"])
    for i in range(1, 11):
        ws.append([f"IMG_{i:04d}.jpg" if i <= 3 else f"scan_{i}.jpg", "x"])
    f = tmp_path / "partial.xlsx"
    wb.save(f)
    ds = load_paths([paths["coco_zip"], f])
    j = ds.joins[0]
    assert (j.matched, j.total) == (3, 10) and "join_partial" in issue_codes(ds)


def test_one_to_many_table_is_kept_separate(tmp_path):
    paths = make_demo(tmp_path)
    f = write(tmp_path / "readings.csv", "image,reading\nIMG_0001.jpg,1\nIMG_0001.jpg,2\nIMG_0002.jpg,3\n")
    ds = load_paths([paths["coco_zip"], f])
    assert ds.joins[0].mode.startswith("kept")
    assert "reading" not in ds.images.columns and "readings.csv" in ds.tables


def test_semicolon_csv_and_zero_padded_ids(tmp_path):
    f = write(tmp_path / "m.csv", "file;batch;value\nIMG_1.jpg;0012;3,5\nIMG_2.jpg;0013;4,5\n")
    ds = load_paths([f])
    t = ds.tables["m.csv"]
    assert t["batch"].tolist() == ["0012", "0013"]


# ---------------------------------------------------- laser labeler files ---
def test_labeler_measurements_and_manifest(tmp_path):
    write(tmp_path / "measurements.csv",
          "image_id,image_name,camera_id,box_id,class,order,peak_intensity,core_area_px\n"
          "i1,a.jpg,c1,b1,las_first-incidence,0,200,30\n"
          "i1,a.jpg,c1,b2,las_second-incidence,1,150,25\n"
          "i2,b.jpg,c1,b1,las_first-incidence,0,180,28\n")
    write(tmp_path / "manifest.csv", "image_id,image_name,status,provider,model\ni1,a.jpg,approved,x,y\ni2,b.jpg,edited,x,y\n")
    ds = load_paths([tmp_path])
    assert ds.counts()["boxes"] == 3 and {"m_peak_intensity", "m_core_area_px"} <= set(ds.metric_columns)
    assert "m_order" not in ds.boxes.columns  # an index, not a measurement
    assert {"status", "provider"} <= set(ds.images.columns)
    assert ds.boxes[ds.boxes.family == "laser"].event.str.contains("incidence").all()


def test_fourdai_samples(tmp_path):
    coco = {"images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
            "categories": [{"id": 1, "name": "las_first-incidence"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 2, 3, 4]}]}
    f = write(tmp_path / "samples.json", json.dumps([
        {"category": "Laser", "date": "2025-03-01", "sample_id": "s1",
         "data": {"Camera": "cam1", "Exposure": 12, "Annotations (COCO JSON)": json.dumps(coco)}},
        {"category": "Laser", "date": "2025-03-02", "sample_id": "s2", "data": {"Camera": "cam2", "Exposure": 20}},
    ]))
    ds = load_paths([f])
    assert ds.counts()["images"] == 2 and ds.counts()["boxes"] == 1
    assert set(ds.images["Camera"]) == {"cam1", "cam2"}


def test_roboflow_inference_json(tmp_path):
    f = write(tmp_path / "preds.json", json.dumps([
        {"image": "a.jpg", "predictions": [{"x": 50, "y": 60, "width": 20, "height": 10, "confidence": 0.9, "class": "cat", "class_id": 0}]}]))
    ds = load_paths([f])
    b = ds.boxes.iloc[0]
    assert (b.x, b.y, b.w, b.h) == (40, 55, 20, 10) and b.confidence == 0.9


def test_classification_folders(tmp_path):
    z = tmp_path / "cls.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for sp in ("train", "valid"):
            for c in ("cat", "dog"):
                zf.writestr(f"{sp}/{c}/{c}1.jpg", jpg())
    ds = load_paths([z])
    assert ds.counts()["images"] == 4 and set(ds.images["image_class"]) == {"cat", "dog"}


# ------------------------------------------------------------ robustness ---
def test_garbage_files_never_crash(tmp_path):
    write(tmp_path / "bad.json", "{not json")
    write(tmp_path / "empty.csv", "")
    write(tmp_path / "weird.xlsx", b"PK\x03\x04 nope")
    write(tmp_path / "old.xls", b"\xd0\xcf")
    write(tmp_path / "notes.txt", "hi")
    ds = load_paths([tmp_path])
    assert ds.is_empty
    assert "empty" in issue_codes(ds) and sum(not s.ok for s in ds.sources) >= 3


def test_zip_traversal_names_are_ignored_and_nothing_is_written(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../../escape.csv", "file,class\na.jpg,cat\n")
        zf.writestr("ok/data.csv", "file,thing\na.jpg,1\n")
    before = set(tmp_path.parent.iterdir())
    ds = load_paths([z])
    assert set(tmp_path.parent.iterdir()) == before
    assert len(ds.tables) == 1


def test_oversized_member_refused(tmp_path, monkeypatch):
    import labelviz.sources as s

    monkeypatch.setattr(s, "MAX_MEMBER_BYTES", 50)
    f = write(tmp_path / "big.csv", "file,v\n" + "a.jpg,1\n" * 20)
    from labelviz.sources import open_paths

    e = open_paths([f]).entries[0]
    with pytest.raises(s.SourceError):
        e.read(50)


def test_roboflow_multilabel_classification_csv(tmp_path):
    f = write(tmp_path / "_classes.csv", "filename, cat, dog\na_jpg.rf.0123456789abcdef.jpg, 1, 0\nb_jpg.rf.0123456789abcdee.jpg, 0, 1\n")
    ds = load_paths([f])
    t = ds.tables["_classes.csv"]
    assert ds.counts()["images"] == 2 and set(ds.images.columns) >= {"cat", "dog"}
    assert not ds.has_boxes and len(t) == 2


def test_tar_archive_is_read_in_memory(tmp_path):
    import tarfile

    src = write(tmp_path / "src" / "labels.csv", "filename,class,xmin,ymin,xmax,ymax\na.jpg,cat,1,1,11,11\n")
    t = tmp_path / "export.tar.gz"
    with tarfile.open(t, "w:gz") as tf:
        tf.add(src, arcname="export/labels.csv")
    ds = load_paths([t])
    assert ds.counts()["boxes"] == 1
