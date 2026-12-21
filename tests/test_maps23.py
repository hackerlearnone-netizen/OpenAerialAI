import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


def test_notebook_pair():
    from build_dg import build

    hashes = set()
    for train, mode in [(True, "queue"), (False, "prepare")]:
        nb = json.loads((ROOT / f"notebooks/maps23_{mode}.ipynb").read_text(encoding="utf8"))
        assert nb == build(train, maps23=True)
        settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
        env = {}
        exec(settings, env)
        with pytest.raises(PermissionError):
            exec(code, env)
        assert "from maps23 import run" in code
        hashes.add(next(l for l in code.splitlines() if l.startswith("SOURCE_SHA=")))
        if train:
            assert env["GPU"] == ("L4", "A100") and env["MINUTES"] == 90
            assert env["RUN_ID"] == "maps23" and "HL_PAUSE" in code and "runtime.unassign()" in code
        else:
            assert "prepare-maps23" in code
    assert len(hashes) == 1


@pytest.fixture
def m():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    import maps23

    return maps23


def test_record(m):
    summary = m.load(ROOT / "results/maps01_summary.json")
    assert m.PARENTS == {k: v["fit"]["sha"] for k, v in summary.items()}
    for k in ("land", "burn"):
        t = summary[k]["test"]
        cm = m.torch.tensor(t["confusion"]).double()
        assert cm.sum() == (t["images"] * 320**2 if k == "land" else 5934801)  # Excludes burn label 255.
        assert t["mean_iou"] == pytest.approx(
            (cm.diag() / (cm.sum(0) + cm.sum(1) - cm.diag())).mean().item()
        )


def test_crop_overlay(m, tmp_path):
    from PIL import Image
    from maps23.data import crop, overlay

    t = m.torch
    im = Image.new("RGB", (1800, 900), "white")
    tile, boxes, shape = crop(im, "100,100,8,8,1,1\n1510,491,30,50,1,6", 4)
    assert len(boxes) == 1 and boxes[0][0] == 6
    _, a, b, c, d = boxes[0]
    assert (c - a, d - b) == (30, 50)
    path = tmp_path / "tiles.bin"
    path.write_bytes(tile.contiguous().numpy().tobytes())
    manifest = tmp_path / "tiles.json"
    m.write(manifest, [dict(rows=[["a", boxes, shape]], sha=m.digest(path), file=path.name)])
    ready = dict(tiles=m.digest(manifest))
    x = t.zeros((2, *tile.shape), dtype=t.uint8)
    rows = [["a"], ["b"]]
    overlay(tmp_path, ready, (x, rows), float("inf"))
    assert t.equal(tile, x[0]) and not x[1].any() and rows[1] == ["b"]
    path.write_bytes(b"")
    with pytest.raises(EOFError):
        overlay(tmp_path, ready, (x, rows), float("inf"))


def test_resume_and_verify(m, tmp_path):
    seen = []

    def stage(task, folder):
        if seen == ["drone"]:
            seen.append("pause")
            raise m.Pause()
        seen.append(task)
        path = folder / "best.safetensors"
        path.write_bytes(task.encode())
        return dict(fit=dict(sha=m.digest(path), history=[]))

    with pytest.raises(m.Pause):
        m.execute(tmp_path, float("inf"), stage)
    m.execute(tmp_path, float("inf"), stage)
    assert seen == ["drone", "pause", "land", "burn"]
    (tmp_path / "land/best.safetensors").write_bytes(b"")
    with pytest.raises(ValueError):
        m.execute(tmp_path, float("inf"), stage)


def test_segmentation_resume(m, tmp_path, monkeypatch):
    from maps23 import runner

    t = m.torch

    class Auto:
        report = {}

        def select(self, *args):
            pass

        def backward(self, model, x, y, ids, loss, dense):
            value = loss(model(x), y)
            value.backward()
            return value.detach()

    class Net(t.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = t.nn.Conv2d(3, 5, 1)

        def forward(self, x):
            return self.encoder(x)

    data = dict(train=(t.randn(4, 3, 8, 8), t.randint(0, 5, (4, 8, 8))))
    data["validation"] = data["train"]

    def fit():
        t.manual_seed(123)
        return runner.fit(Net(), data, list("abcde"), "land", tmp_path, Auto(), float("inf"))

    original = runner.segment

    def pause(*args):
        if (tmp_path / "epoch-01.json").exists():
            raise m.Pause()
        return original(*args)

    with monkeypatch.context() as ctx:
        ctx.setattr(runner, "segment", pause)
        with pytest.raises(m.Pause):
            fit()
    assert (tmp_path / "resume.pt").exists()
    result = fit()
    assert len(result["history"]) == len(list(tmp_path.glob("epoch*.safetensors"))) == 6


def test_cpu_archive_reuse(m, tmp_path, monkeypatch):
    import io
    from zipfile import ZipFile
    from PIL import Image
    from maps23 import data

    local = tmp_path / "scratch"
    local.mkdir()
    buf = io.BytesIO()
    Image.new("RGB", (900, 700), "white").save(buf, "JPEG")
    with ZipFile(local / "train.zip", "w") as z:
        for key in ("a", "c"):
            z.writestr(f"train/images/{key}.jpg", buf.getvalue())
            z.writestr(f"train/annotations/{key}.txt", "470,376,21,30,1,6,0,0")
    downloads = []
    monkeypatch.setattr(data, "fetch", lambda *args: downloads.append(1))
    for _ in range(2):
        data.pack(local, tmp_path, [["a"], ["b"], ["c"]], float("inf"))
    assert len(downloads) == 1
    part = m.load(tmp_path / "tiles.json")[0]
    assert [r[0] for r in part["rows"]] == ["a", "c"]
    assert m.digest(tmp_path / part["file"]) == part["sha"]
