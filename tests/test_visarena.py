import ast
import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
torch = pytest.importorskip("torch")
import visarena as v
from PIL import Image


def test_notebooks():
    hashes = set()
    for n in ("visarena", "kaggle_visarena"):
        for stage in ("prepare", "queue"):
            nb = json.loads((ROOT / f"notebooks/{n}_{stage}.ipynb").read_bytes())
            code = "".join(nb["cells"][-1]["source"])
            assert code.count("PAYLOAD=") == 1
            fields = {
                node.targets[0].id: ast.literal_eval(node.value)
                for node in ast.parse(code).body
                if isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", None)
                in ("SOURCE", "PAYLOAD", "TRAIN", "KAGGLE")
            }
            assert fields["TRAIN"] == (stage == "queue") and fields[
                "KAGGLE"
            ] == n.startswith("kaggle")
            raw = base64.b64decode(fields["PAYLOAD"])
            assert hashlib.sha256(raw).hexdigest() == fields["SOURCE"]
            hashes.add(fields["SOURCE"])
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                assert all(n.endswith(".py") for n in archive.namelist())
                assert (
                    archive.read("visarena.py").decode()
                    == (ROOT / "experiments/visarena.py").read_text()
                )
            assert not any(c.get("outputs") for c in nb["cells"])
    assert len(hashes) == 1


def test_no_restricted_training():
    assert set(v.jobs("open")) == {"songdo", "parking"}
    assert set(v.jobs("references")) == set(v.REFS)
    assert v.jobs("all") == v.jobs("open") + v.jobs("references")
    assert v.annotations(
        "1,2,3,4,1,2\n5,6,7,8,1,5\n0,0,8,8,0,0\n2,3,4,5,1,3", 50, 60
    ) == [[1, 1, 2, 3, 4], [2, 5, 6, 7, 8], [0, 0, 0, 8, 8]]


def test_decode():
    raw = v.np.zeros((1, 14, 21168), dtype=v.np.float32)
    raw[0, [0, 1, 2, 3, 9], 0] = [0.5, 0.5, 0.5, 0.5, 0.9]
    boxes, s, c = v.decode(raw)
    assert c[0] == 6 and s[0] > 0.8
    assert boxes[0].tolist() == [336, 192, 1008, 576]
    with pytest.raises(ValueError):
        v.decode(raw[:, :10])
    raw[0, 2, 1] = -0.1
    raw[0, 3, 2] = 3.5
    raw[0, 5, 3] = 1.2
    boxes, s, c = v.decode(raw)
    assert len(boxes) == 21165
    assert c[0] == 6 and s[0] > 0.8
    raw[0, 2, :] = 99
    with pytest.raises(ValueError, match="normalized"):
        v.decode(raw)
    raw[0, 2, 1] = v.np.nan
    with pytest.raises(ValueError, match="ONNX output"):
        v.decode(raw)


def test_frame_coordinates():
    def infer(x):
        assert x.shape == (3, 768, 1344)
        return (
            torch.tensor([[288.0, 0.0, 1056.0, 768.0]]),
            torch.tensor([0.9]),
            torch.tensor([4]),
        )

    im = Image.new("RGB", (100, 100))
    assert v.frame(im, infer, False)[0][2:] == [0, 0, 100, 100]
    assert len(v.frame(im, infer, True)) == 4


def test_eval():
    pytest.importorskip("pycocotools")
    rows = [["a", 200, 200, [[1, 4, 4, 16, 16], [0, 60, 60, 20, 20]]]]
    a = v.evaluate(rows, [[[1, 0.95, 60, 60, 10, 10], [1, 0.8, 4, 4, 16, 16]]], [1])
    assert a["APsmall"] == pytest.approx(1)
    assert v.evaluate(rows, [[]], [1])["APsmall"] == 0
    with pytest.raises(ValueError):
        v.evaluate(rows, [], [1])


def test_resume(tmp_path, monkeypatch):
    rows = []
    with zipfile.ZipFile(tmp_path / "test.zip", "w") as z:
        b = io.BytesIO()
        Image.new("RGB", (16, 16)).save(b, "JPEG")
        for i in range(17):
            rows.append([str(i), 16, 16, []])
            z.writestr(str(i), b.getvalue())
    v.write(tmp_path / "frames.json", {"rows": rows})
    calls = []

    def fake(im, infer, tiled):
        calls.append(tiled)
        if len(calls) == 17:
            raise v.Pause()
        return []

    monkeypatch.setattr(v, "frame", fake)
    monkeypatch.setattr(v, "evaluate", lambda rows, preds, cats: len(preds))
    args = (tmp_path, tmp_path, "songdo", "tiny19", None, float("inf"))
    with pytest.raises(v.Pause):
        v.benchmark(*args)
    v.benchmark(*args)
    assert len(calls) == 35
    assert v.load(tmp_path / "tiny19/tiles/scores.json") == {"vehicles": 17}


def test_compare():
    sys.path.insert(0, str(ROOT / "tools"))
    from compare_visarena import compare

    stats = dict.fromkeys(("AP", "APsmall", "AP50", "AP75", "AR100", "ARsmall"), 0.4)
    stats["frames"] = 1610
    panels = dict.fromkeys(("people_car", "vehicles"), stats)
    table = dict.fromkeys(("full", "tiles"), panels)

    def report(names):
        return {
            "protocol": "v1",
            "frames": "abc",
            "scores": dict.fromkeys(names, table),
        }

    a, b = report(["tiny19", "person18", "songdo", "parking"]), report(v.REFS)
    assert len(compare([a, b])) == 4
    with pytest.raises(ValueError):
        compare([a, a])
    with pytest.raises(ValueError):
        compare([a, {**b, "frames": "def"}])


@pytest.mark.parametrize("domain", ["parking", "songdo"])
def test_fit_private(tmp_path, monkeypatch, domain):
    class Demo(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def forward(self, x, t=None):
            if t is not None:
                return {"loss": self.w.square().mean()}
            return [
                {
                    "boxes": torch.tensor([[1.0, 1.0, 5.0, 5.0]]),
                    "scores": torch.tensor([0.8]),
                    "labels": torch.tensor([0]),
                }
                for _ in x
            ]

    def read(bank, task, split):
        assert task == domain and split in ("train", "validation", "test")
        n = len(v.renew.LABELS[task])
        return torch.zeros(n, 3, 32, 32, dtype=torch.uint8), [
            {"boxes": [[i + 1, 1, 1, 5, 5]]} for i in range(n)
        ]

    monkeypatch.setattr(v.renew, "read", read)
    monkeypatch.setattr(
        v, "detector", lambda *args: torch.nn.ModuleDict({domain: Demo()})
    )
    (tmp_path / (v.DOMAINS[domain][1] + ".safetensors")).touch()
    folder = tmp_path / "run"
    orig = v.predictions

    def pause(*args):
        raise v.Pause()

    monkeypatch.setattr(v, "predictions", pause)
    with pytest.raises(v.Pause):
        v.adapt(folder, tmp_path, domain, torch.device("cpu"), float("inf"))
    assert (folder / "resume.pt").exists()
    monkeypatch.setattr(v, "predictions", orig)
    metrics, weights = v.adapt(
        folder, tmp_path, domain, torch.device("cpu"), float("inf")
    )
    assert len(weights) == 5 and len(metrics["panels"]) == 2


@pytest.mark.parametrize("prefix", ["", "VisDrone2019-DET-test-dev/"])
def test_archive_layout(prefix):
    image = prefix + "images/abc.jpg"
    label = prefix + "annotations/abc.txt"
    assert list(v.test_pairs([image, label, "thumbs/abc.jpg"])) == [(image, label)]
    with pytest.raises(ValueError, match="Missing annotation"):
        list(v.test_pairs([image]))
