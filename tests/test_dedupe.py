import json
import zipfile

from labelviz.demo import make_demo
from labelviz.loader import load_paths


def labeler_folder(root):
    (root / "sidecars").mkdir(parents=True)
    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "las_first-incidence"}]}
    rows = ["image_id,image_name,camera_id,box_id,class,order,peak_intensity"]
    for i in range(10):
        name = f"cap_{i}.png"
        (root / "sidecars" / f"img{i}.json").write_text(json.dumps({
            "image_id": f"img{i}", "image_name": name, "image_width": 100, "image_height": 80, "scheme": "full",
            "laser_boxes": [{"id": "l1", "kind": "first_incidence", "box": [5, 5, 10, 10], "order": 0, "metrics": {"peak_intensity": 100 + i}}],
            "object_boxes": []}))
        coco["images"].append({"id": i, "file_name": name, "width": 100, "height": 80})
        coco["annotations"].append({"id": i, "image_id": i, "category_id": 1, "bbox": [5, 5, 10, 10]})
        rows.append(f"img{i},{name},cam,l1,las_first-incidence,0,{100 + i}")
    (root / "coco.json").write_text(json.dumps(coco))
    (root / "measurements.csv").write_text("\n".join(rows) + "\n")
    return root


def test_labeler_folder_is_not_triple_counted(tmp_path):
    ds = load_paths([labeler_folder(tmp_path / "out")])
    assert ds.counts()["images"] == 10 and ds.counts()["boxes"] == 10
    skipped = {s.name for s in ds.sources if s.skipped}
    assert skipped == {"coco.json", "measurements.csv"}
    assert "m_peak_intensity" in ds.metric_columns  # the richest source (sidecars) keeps the measurements
    assert any(i.code == "skipped_repeat" for i in ds.issues)


def test_repeats_can_be_kept(tmp_path):
    ds = load_paths([labeler_folder(tmp_path / "out")], dedupe=False)
    assert ds.counts()["boxes"] == 30 and any(i.code == "same_data_twice" for i in ds.issues)


def test_a_skipped_file_opened_alone_is_used(tmp_path):
    root = labeler_folder(tmp_path / "out")
    ds = load_paths([root / "coco.json"])
    assert ds.counts()["boxes"] == 10 and not any(s.skipped for s in ds.sources)


def test_split_files_of_one_kind_are_never_skipped(tmp_path):
    # the same picture appearing in train and valid is a leak to report, not a repeat to drop
    ds = load_paths([make_demo(tmp_path)["coco_zip"]])
    assert not any(s.skipped for s in ds.sources) and ds.counts()["images"] == 60


def test_coco_and_yolo_of_one_export(tmp_path):
    z = tmp_path / "both.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("data.yaml", "names: ['cat']\n")
        zf.writestr("train/labels/a.txt", "0 0.5 0.5 0.2 0.2\n")
        zf.writestr("train/images/a.jpg", b"\xff\xd8\xff")
        zf.writestr("train/_annotations.coco.json", json.dumps({
            "images": [{"id": 0, "file_name": "a.jpg", "width": 100, "height": 100}],
            "categories": [{"id": 0, "name": "cat"}],
            "annotations": [{"id": 0, "image_id": 0, "category_id": 0, "bbox": [40, 40, 20, 20]}]}))
    ds = load_paths([z])
    assert ds.counts()["boxes"] == 1 and sum(s.skipped for s in ds.sources) == 1
