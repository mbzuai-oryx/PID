import json
from pathlib import Path
import re
import sys

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_preparation"))
import pid_records  # noqa: E402
import prepare_detection  # noqa: E402
import prepare_grounding  # noqa: E402

from refwave.episode import SCHEMA  # noqa: E402
from refwave.messages import image_messages  # noqa: E402


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def boxes_in(answer):
    return [list(map(int, re.findall(r"<(\d+)>", b))) for b in re.findall(r"<box>(.*?)</box>", answer) if b != "None"]


def check(row, root):
    """The invariants the trainer relies on."""
    assert row["schema_version"] == SCHEMA
    image_messages(row["image"], row["direct"]["conversations"], root)
    positives = [b for b in row["round2"]["branches"] if b["polarity"] == "positive"]
    assert len(positives) == row["direct"]["target_count"] == len(boxes_in(row["direct"]["conversations"][1]["value"]))
    for branch in row["round2"]["branches"]:
        x, y = branch["point"]
        if branch["polarity"] == "positive":
            x1, y1, x2, y2 = branch["target_hbb"]
            assert 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000 and x1 <= x <= x2 and y1 <= y <= y2
        else:
            assert branch["target_hbb"] is None
            same = [b["target_hbb"] for b in positives if b["reference"] == branch["reference"]]
            assert not any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in same)
    for branch in row["round1"]["branches"]:
        assert (branch["polarity"] == "positive") == bool(branch["target_points"])
        assert branch["conversations"][0]["value"].startswith("<image>\nPoint to")
    addresses = [(b["reference"], *b["point"]) for b in row["round2"]["branches"]]
    assert len(addresses) == len(set(addresses))


def test_normalized_boxes_keep_one_unit_and_stay_in_range():
    assert pid_records.normalize_box([382, 467, 488, 559], 992, 600) == [385, 778, 492, 932]
    assert pid_records.normalize_box([10, 10, 10.2, 10.2], 1000, 1000) == [10, 10, 11, 11]
    assert pid_records.normalize_box([999.9, 5, 1000, 1200], 1000, 1000) == [999, 5, 1000, 1000]


def test_detection_episodes_are_target_complete(tmp_path):
    root = tmp_path / "data"
    (root / "SET").mkdir(parents=True)
    names = [f"{i}.jpg" for i in range(40)]
    for name in names:
        Image.new("RGB", (200, 100)).save(root / "SET" / name)
    categories = [dict(id=i, name=f"class {i}") for i in range(1, 15)]
    annotations = []
    for i, _ in enumerate(names):
        for k in range(i % 5):  # image 0, 5, ... have no object
            annotations.append(dict(image_id=i, category_id=1 + (i + k) % 3, bbox=[10 + 30 * k, 5 + 3 * k, 20, 30 + k]))
    annotations.append(dict(image_id=39, category_id=1, bbox=[0, 0, 5, 5], iscrowd=1))
    coco = dict(images=[dict(id=i, file_name=n, width=200, height=100) for i, n in enumerate(names)],
                annotations=annotations, categories=categories)
    (tmp_path / "coco.json").write_text(json.dumps(coco))
    output = root / "records/stage1.jsonl"
    arguments = ["--annotations", str(tmp_path / "coco.json"), "--image-root", str(root / "SET"),
                 "--image-prefix", "SET", "--dataset", "SET", "--output", str(output)]
    prepare_detection.main(arguments + ["--stage", "stage1"])
    written = rows(output)
    assert len(written) == 40
    sizes = set()
    for row in written:
        check(row, root)
        index = int(Path(row["image"]).stem)
        truth = {}
        for a in annotations:
            if a["image_id"] == index and not a.get("iscrowd"):
                x, y, w, h = a["bbox"]
                truth.setdefault(f"class {a['category_id']}", []).append(
                    pid_records.normalize_box([x, y, x + w, y + h], 200, 100))
        sizes.add(len(row["round1"]["branches"]))
        for group in row["target_groups"]:  # every box of a queried class is a target; absent classes have none
            assert sorted(i["geometry_global"] for i in group["instances"]) in (sorted(truth.get(group["reference"], [])), [])
            if group["instances"]:
                assert len(group["instances"]) == len(truth[group["reference"]])
    assert max(sizes) <= 12 and len(sizes) > 2
    with pytest.raises(SystemExit):
        prepare_detection.main(arguments + ["--stage", "stage1"])
    prepare_detection.main(arguments + ["--stage", "stage2", "--min-targets", "3", "--append"])
    assert len(rows(output)) == 40 + sum(1 for i in range(40) if i % 5 >= 3)


def test_grounding_from_dior_rsvg_and_json_lines(tmp_path):
    root = tmp_path / "data"
    (root / "RSVG").mkdir(parents=True)
    Image.new("RGB", (800, 800)).save(root / "RSVG/06470.jpg")
    xml = tmp_path / "xml"
    xml.mkdir()
    (xml / "06470.xml").write_text(
        "<annotation><filename>06470.jpg</filename><size><width>800</width><height>800</height></size>"
        "<object><name>storagetank</name><bndbox><xmin>284</xmin><ymin>239</ymin><xmax>400</xmax><ymax>353</ymax></bndbox>"
        "<description>A rounded white and gray storage tank</description></object>"
        "<object><name>chimney</name><bndbox><xmin>150</xmin><ymin>312</ymin><xmax>411</xmax><ymax>652</ymax></bndbox>"
        "<description>The chimney in the middle.</description></object></annotation>")
    (tmp_path / "train.txt").write_text("1\n")
    output = root / "records/stage1.jsonl"
    common = ["--image-root", str(root / "RSVG"), "--image-prefix", "RSVG", "--dataset", "DIOR-RSVG",
              "--stage", "stage1", "--output", str(output)]
    prepare_grounding.main(["--format", "dior-rsvg", "--annotations", str(xml),
                            "--split-file", str(tmp_path / "train.txt")] + common)
    (row,) = rows(output)
    check(row, root)
    assert row["direct"]["conversations"] == [
        {"from": "human", "value": "<image>\nLocate a single instance that matches the following description: "
                                   "The chimney in the middle."},
        {"from": "gpt", "value": "<ref>The chimney in the middle</ref><box><188><390><514><815></box>"}]
    assert row["round1"]["branches"][0]["conversations"][1]["value"] == (
        "<ref>The chimney in the middle</ref><box><351><602></box>")
    (tmp_path / "extra.jsonl").write_text(
        json.dumps(dict(image="06470.jpg", expression="the tank", box=[284, 239, 400, 353])) + "\n"
        + json.dumps(dict(image="absent.jpg", expression="x", box=[1, 1, 2, 2])) + "\n")
    prepare_grounding.main(["--format", "jsonl", "--annotations", str(tmp_path / "extra.jsonl"), "--append"] + common)
    written = rows(output)  # the expression whose image is absent is skipped
    assert [r["target_groups"][0]["reference"] for r in written] == ["The chimney in the middle", "the tank"]
    check(written[1], root)
