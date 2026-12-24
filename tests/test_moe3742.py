import ast
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import moe3742 as r

CPU = torch.device("cpu")
END = float("inf")


@pytest.mark.parametrize("stage", ["prepare", "queue"])
def test_embedded(tmp_path, stage):
    nb = json.loads((ROOT / f"notebooks/kaggle_moe3742_{stage}.ipynb").read_bytes())
    code = "".join(nb["cells"][-1]["source"])
    args = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in ast.parse(code).body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "")
        in {"PAYLOAD", "RUNNER", "VERSION", "SOURCE"}
    }
    compile(args["RUNNER"], "runner", "exec")
    raw = base64.b64decode(args["PAYLOAD"], validate=True)
    assert (
        hashlib.sha256(
            raw + args["RUNNER"].encode() + args["VERSION"].encode()
        ).hexdigest()
        == args["SOURCE"]
    )
    assert "from moe3742 import prepare,run" in args["RUNNER"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for f in ("renew1819.py", "moe3742.py", "moe3136.py"):
            assert z.read(f).decode() == (ROOT / "experiments" / f).read_text()
    archive = tmp_path / "src.zip"
    archive.write_bytes(raw)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import moe3742 as r; assert 'src.zip' in r.__file__; assert r.EPOCHS==8",
        ],
        env=dict(
            os.environ,
            PYTHONPATH=str(archive) + os.pathsep + str(ROOT / "artifacts/ow2/lib"),
        ),
        cwd=tmp_path,
        check=True,
        timeout=120,
    )


def test_guardrails():
    gt = [{"boxes": [[1, 0, 0, 6, 6]]}]
    det = [{"boxes": [[0, 0, 6, 6]] * 3, "scores": [0.6, 0.99, 0.4]}]
    stats = r.reliability(gt, det, END)
    assert stats["count"] == 2 and stats["bins"][4]["hits"] == 1
    assert stats["brier"] == pytest.approx((0.01**2 + 0.6**2) / 2)
    p = {"boxes": [[1, 1, 5, 5]], "scores": [0.9], "labels": [1]}
    other = {
        "boxes": [[1, 1, 5, 5], [8, 8, 12, 12], [15, 15, 19, 19]],
        "scores": [0.99, 0.88, 0.1],
        "labels": [1, 1, 1],
    }
    y = {"boxes": [[1, 1, 1, 5, 5]]}
    assert r.benefit(y, p, other) < 0
    got, used = r.decide([p, other], (0, 0, 1), "filtered")
    assert used == [0, 1] and got["scores"] == [0.9, 0.88]
    scores = {k: {"AP50": 0.6, "small": 0.6} for k in r.POLICIES}
    paired = {k: {"review": []} for k in r.POLICIES}
    scores["dual"]["AP50"] = 0.99
    paired["dual"]["review"] = ["car/hits"]
    scores["switch"]["AP50"] = 0.9
    scores["switch"]["small"] = 0.5
    assert (
        r.select({"road": {"scores": scores, "paired": paired}})["policy"] == "default"
    )
    im, t = r.augment(
        torch.ones(3, 48, 60), {"boxes": torch.tensor([[0.0, 0.0, 60.0, 48.0]])}, True
    )
    assert im.shape == (3, 48, 60) and (
        t["boxes"][0, 2:] - t["boxes"][0, :2]
    ).tolist() == [30, 24]


class ToyDetector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.7))

    def forward(self, images, targets=None):
        if targets is not None:
            assert all(t["labels"].min() == 1 for t in targets)
            return {"loss": (1 - self.weight).square()}
        return [
            {
                "boxes": torch.tensor([[5.0, 5.0, 15.0, 15.0]]),
                "scores": self.weight[None],
                "labels": torch.tensor([1]),
            }
            for _ in images
        ]


def test_run(tmp_path, monkeypatch):
    from PIL import Image

    torch.set_num_threads(2)
    bank, prior, cache, vis, past, work = [
        tmp_path / n for n in ("bank", "prior", "cache", "vis", "past", "work")
    ]
    parts = (bank, prior, cache, vis, past)
    for path in (*parts, work):
        path.mkdir()
    monkeypatch.setattr(r, "inputs", lambda: parts)
    monkeypatch.setattr(r, "identity", lambda *args: {"source": "example"})
    monkeypatch.setattr(r.e2e, "WORK", work)
    monkeypatch.setattr(r.old, "pause", lambda *args: None)
    monkeypatch.setattr(r, "EPOCHS", 2)
    monkeypatch.setattr(r, "DET_EPOCHS", 1)
    monkeypatch.setattr(r, "SCALES", (1,))
    p = {"boxes": [[5.0, 5.0, 15.0, 15.0]], "scores": [0.9], "labels": [1]}
    empty = {"boxes": [], "labels": [], "scores": []}
    labels = {}
    for d in r.DOMAINS:
        (cache / d).mkdir()
        labels[d] = [{"boxes": [[1 if d == "songdo" else 2, 5, 5, 15, 15]]}] * 6
        for part in ("validation", "test"):
            rows = [
                {
                    "i": i,
                    "y": {"boxes": [[1, 5, 5, 15, 15]]},
                    "pred": [p, empty, p, empty],
                }
                for i in range(6)
            ]
            r.write(cache / d / f"{part}-1-0.json", {"rows": rows})
    r.write(
        past / "summary.json",
        {
            "source": {
                d + "-1": {
                    "historical_AP50": {"24": 0.7, "30": 0.6},
                    "scores": {"hierarchy": {"AP50": 0.75}},
                }
                for d in r.DOMAINS
            }
        },
    )
    (past / "32").mkdir()
    r.save_file(r.v.gate("32").state_dict(), str(past / "32/best.safetensors"))

    def read(bank, d, part):
        return torch.ones(6, 3, 96, 160, dtype=torch.uint8), labels[d]

    def stage(out, end):
        r.save_file(
            {"x": read(None, "songdo", "train")[0]}, str(out / "road.safetensors")
        )
        r.write(out / "road.json", {"rows": labels["songdo"]})
        return {"train": 6}

    monkeypatch.setattr(r.r.renew, "read", read)
    monkeypatch.setattr(r, "stage_road", stage)
    monkeypatch.setattr(r.old, "expert", lambda *args: ToyDetector())
    monkeypatch.setattr(r.r, "build", lambda *args: ToyDetector())
    r.prepare("example", END)
    r.prepare("example", END)
    prep = work / "moe3742-data"
    defaults = r.load(prep / "ready.json")["defaults"]
    assert defaults == {"songdo": "28", "parking": "person26"}
    out = work / "moe3742"
    out.mkdir()
    original = r.fit

    def pause(*args):
        def stop(*args):
            raise r.Pause()

        return original(*args[:-1], stop)

    monkeypatch.setattr(r, "fit", pause)
    with pytest.raises(r.Pause):
        r.train_gate(prep, out, "road", CPU, END)
    with pytest.raises(r.Pause):
        r.train_detector(bank, prior, prep, out, "D37", CPU, END)
    assert (out / "road/resume.pt").exists() and (out / "D37/resume.pt").exists()
    monkeypatch.setattr(r, "fit", original)
    for key in r.TASKS:
        if key in r.DETECTORS:
            assert len(r.train_detector(bank, prior, prep, out, key, CPU, END)[1]) == 2
        else:
            assert len(r.train_gate(prep, out, key, CPU, END)[1]) == 3
    nets = r.networks(parts, out, CPU)
    for d in r.DOMAINS:
        result = r.panel(parts, out, d, "validation", 1, nets, defaults, CPU, END)
        assert result["scores"]["D37"]["frames"] == 2
        assert "historical_AP50" not in result
        r.write(out / f"validation-{d}-1.json", result)
    r.lock(out)
    result = r.panel(parts, out, "songdo", "test", 1, nets, defaults, CPU, END)
    assert result["historical_AP50"]["36"] == 0.75
    assert result["scores"]["D38"]["frames"] == 6
    r.write(vis / "frames.json", {"rows": [["a.jpg", 960, 544, [[2, 5, 5, 10, 10]]]]})
    r.write(bank / "test.json", {"17": [{"xy": [40, 40], "id": 4}]})
    for file, name, size in [
        (vis / "test.zip", "a.jpg", (960, 544)),
        (bank / "frames.zip", "17.jpg", (3840, 2100)),
    ]:
        buf = io.BytesIO()
        Image.new("RGB", size).save(buf, "JPEG")
        with zipfile.ZipFile(file, "w") as z:
            z.writestr(name, buf.getvalue())
    for lane in range(2):
        r.external(parts, out, lane, CPU, END, nets, defaults)
    assert r.load(out / "visdrone.json")["scores"]["D37"]["matched_small"] == 1
    assert r.load(out / "pneuma.json")["scores"]["D38"]["TP"] == 1
