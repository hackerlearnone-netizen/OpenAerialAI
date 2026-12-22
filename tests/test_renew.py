import ast
import base64
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
import renew as r
from PIL import Image
from renew import data as d


def archive(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, value in files.items():
            z.writestr(name, value)
    return buf.getvalue()


def test_data():
    img = Image.new("RGB", (100, 100))
    z = archive({"test/images/1.jpg": b"", "test/labels/1.txt": "2 0.5 0.5 1 1"})
    with zipfile.ZipFile(io.BytesIO(z)) as f:
        _, boxes = next(d.songdo(f, "test"))
        assert d.convert(img, boxes, "songdo")[1] == [[3, 0, 0, 960, 544]]
    rec = {
        "images": [{"id": 7, "filename": "a.jpg"}],
        "categories": [{"name": "Person", "id": 0}],
        "annotation": [{"category_id": 0, "image_id": 7, "bbox": [1, 2, 3, 4]}],
    }
    z = archive(
        {
            "root/normal_json/annotations/train.json": json.dumps(rec),
            "root/normal_json/train/a.jpg": b"",
        }
    )
    with zipfile.ZipFile(io.BytesIO(z)) as f:
        assert next(d.hit(f, "train"))[1] == [[1, 1, 2, 4, 6]]


def test_nested_parking():
    buf = io.BytesIO()
    Image.new("RGB", (100, 100)).save(buf, format="JPEG")
    z = archive(
        {
            "40m-random-walking/DJI_20250326112630_0006_D.zip": archive(
                {"folder/frame_000000.jpg": buf.getvalue()}
            )
        }
    )
    xml = "<annotation><size><width>100</width><height>100</height></size><object><name>Human</name><bndbox><xmin>5</xmin><ymin>8</ymin><xmax>10</xmax><ymax>21</ymax></bndbox></object></annotation>"
    ann = archive({"PASCAL/06D/frame_000000.xml": xml})
    with (
        zipfile.ZipFile(io.BytesIO(z)) as frames,
        zipfile.ZipFile(io.BytesIO(ann)) as annotations,
    ):
        image, row = next(d.parking(frames, annotations, "train", float("inf")))
        assert image.shape == (3, 544, 960) and row["boxes"][0][0] == 1


@pytest.mark.parametrize("task", ["songdo", "songdo-context", "parking", "hit"])
def test_trainable(task):
    net = r.model(task)
    net.transform.min_size = (128,)
    net.transform.max_size = 128
    x = torch.rand(2, 1 if task == "hit" else 3, 128, 128)
    targets = [
        {"boxes": torch.tensor([[10.0, 10.0, 35.0, 35.0]]), "labels": torch.tensor([0])}
    ] * 2
    loss = sum(net(x, targets).values())
    assert torch.isfinite(loss)
    loss.backward()
    assert len(net.eval()(x)) == 2


def test_resume(tmp_path, monkeypatch):
    r.write(tmp_path / "ready.json", {"private": True})

    def tiny(*args):
        return torch.rand(2, 4, 16, 16), torch.zeros(2, 16, 16, dtype=torch.long)

    monkeypatch.setattr(r, "read", tiny)
    args = tmp_path, tmp_path, "worldcover", torch.device("cpu"), float("inf")
    with monkeypatch.context() as m:

        def stop(*args):
            raise r.Pause()

        m.setattr(r, "evaluate", stop)
        with pytest.raises(r.Pause):
            r.trial(*args)
    assert (tmp_path / "worldcover/resume.pt").exists()
    scores, hashes = r.trial(*args)
    assert "mean_iou" in scores and len(hashes) == 13
    (tmp_path / "worldcover/epoch-03.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError):
        r.verify(tmp_path / "worldcover")


def test_bundles():
    for prefix in ("renew", "kaggle_renew"):
        ids = []
        for mode in ("prepare", "queue"):
            nb = json.loads((ROOT / "notebooks" / f"{prefix}_{mode}.ipynb").read_text())
            assert all(not cell.get("outputs") for cell in nb["cells"])
            code = "".join(nb["cells"][-1]["source"])
            ns = {}
            for node in ast.parse(code).body:
                if isinstance(node, ast.Assign) and isinstance(
                    node.targets[0], ast.Name
                ):
                    key = node.targets[0].id
                    if key in ("WORKER", "RUNNER", "SOURCE", "PAYLOAD"):
                        ns[key] = ast.literal_eval(node.value)
            compile(ns.get("RUNNER", ns.get("WORKER")), "runner", "exec")
            ids.append(ns["SOURCE"])
            with zipfile.ZipFile(io.BytesIO(base64.b64decode(ns["PAYLOAD"]))) as z:
                assert all(name.endswith(".py") for name in z.namelist())
                assert "sensorsnext/data.py" not in z.namelist()
                assert (
                    z.read("renew/__init__.py").decode()
                    == (ROOT / "experiments/renew/__init__.py").read_text()
                )
        assert ids[0] == ids[1]
