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
import renew3235 as r
from safetensors.torch import save_file

CPU = torch.device("cpu")
END = float("inf")


@pytest.mark.parametrize("stage", ["prepare", "queue"])
def test_embedded(tmp_path, stage):
    nb = json.loads((ROOT / f"notebooks/kaggle_renew3235_{stage}.ipynb").read_bytes())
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
    assert "from renew3235 import prepare,run" in args["RUNNER"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for f in ("renew1819.py", "renew3235.py", "vision4/retrieval.py"):
            assert z.read(f).decode() == (ROOT / "experiments" / f).read_text()
    archive = tmp_path / "src.zip"
    archive.write_bytes(raw)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import renew3235 as r; assert 'src.zip' in r.__file__; assert len(r.LANES)==2",
        ],
        env=dict(
            os.environ,
            PYTHONPATH=str(archive) + os.pathsep + str(ROOT / "artifacts/ow2/lib"),
        ),
        cwd=tmp_path,
        check=True,
        timeout=120,
    )


class Dummy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))

    def forward(self, x, t=None):
        if t is not None:
            assert all(im.shape[0] == 3 for im in x)
            return {"loss": self.w.square().mean()}
        return [
            {
                "boxes": torch.tensor([[1.0, 1.0, 4.0, 4.0]]),
                "labels": torch.tensor([0]),
                "scores": torch.tensor([0.8]),
            }
            for _ in x
        ]


@pytest.mark.parametrize("task", ["32", "33"])
def test_detect(tmp_path, monkeypatch, task):
    key, parent = r.BASE[task]

    def read(*args):
        return torch.zeros(4, 3, 16, 16, dtype=torch.uint8), [
            {"boxes": [[i % len(r.renew.LABELS[key]) + 1, 1, 1, 4, 4]]}
            for i in range(4)
        ]

    monkeypatch.setattr(r.renew, "read", read)
    monkeypatch.setattr(
        r,
        "detector",
        lambda paths, name, domain, device: torch.nn.ModuleDict({domain: Dummy()}),
    )
    (tmp_path / (parent + ".safetensors")).touch()
    r.write(tmp_path / (key + "-small.json"), {"ids": [0, 1]})
    folder = tmp_path / task
    folder.mkdir()
    result = r.detect(task, folder, tmp_path, CPU, END)
    assert len(result["panels"]) == 3 and "small_candidate" in result["panels"]["1"]
    assert len(r.renew.verify(folder)[1]) == 5


def test_air_resume_and_video(tmp_path, monkeypatch):
    from PIL import Image

    save_file(r.renew2.model("air").state_dict(), str(tmp_path / "air.safetensors"))
    monkeypatch.setattr(
        r.e2e, "SPLITS", {"validation": range(12), "test": range(12, 18)}
    )
    for i, part in enumerate(["train", "validation", "test"]):
        rows = [
            {"id": 2 * i + j, "frame": frame, "xy": [10, 10]}
            for frame in [0, 12]
            for j in [0, 1]
        ]
        r.write(tmp_path / f"air-{part}.json", {"rows": rows})
        save_file(
            {"x": torch.randint(0, 255, (4, 3, 64, 64), dtype=torch.uint8)},
            str(tmp_path / f"air-{part}.safetensors"),
        )
    folder = tmp_path / "34"
    original = r.retrieval

    def stop(*args):
        raise r.Pause()

    monkeypatch.setattr(r, "retrieval", stop)
    with pytest.raises(r.Pause):
        r.reid(folder, tmp_path, CPU, END)
    assert (folder / "resume.pt").exists()
    monkeypatch.setattr(r, "retrieval", original)
    assert r.reid(folder, tmp_path, CPU, END)["candidate"]["eligible"] == 2
    assert len(r.renew.verify(folder)[1]) == 6
    with zipfile.ZipFile(tmp_path / "frames.zip", "w") as z:
        buf = io.BytesIO()
        Image.new("RGB", (128, 128)).save(buf, "JPEG")
        for part, indices in r.e2e.SPLITS.items():
            r.write(
                tmp_path / (part + ".json"),
                {str(i): [{"xy": [60, 60], "id": 11}] for i in indices},
            )
            for i in indices:
                z.writestr(f"{i}.jpg", buf.getvalue())
                r.write(
                    tmp_path / f"pyramid-{i}.json",
                    {"rows": [{"xy": [60, 60], "feature": [1.0, 0.0], "score": 0.9}]},
                )
    (tmp_path / "35").mkdir()
    result = r.video(tmp_path / "35", tmp_path, tmp_path, CPU, END)
    assert result["chosen"] == "old-0"
    assert all(v["TP"] == 6 for v in result["panels"]["test"].values())


def test_stitch():
    rows = [
        {"track": i, "frame": j, "xy": [5.0, 5.0]}
        for i, j in [(1, 1), (1, 2), (2, 6), (2, 7), (3, 7)]
    ]
    frames = {j: [{"xy": [5.0, 5.0], "feature": [1.0, 0.0]}] for j in (1, 2, 6, 7)}
    out = r.stitch(rows, frames, 5, 0.9)
    assert [t["track"] for t in out] == [1, 1, 1, 1, 3]
    assert len(r.stitch(rows, frames, 2, 0.9)) == 5 and rows[2]["track"] == 2


def test_private_prepare(tmp_path, monkeypatch):
    source = tmp_path / "input"
    work = tmp_path / "working"
    work.mkdir()
    monkeypatch.setattr(r.e2e, "WORK", work)
    monkeypatch.setattr(r.e2e, "INPUT", source)
    monkeypatch.setattr(r.e2e, "SPLITS", {"validation": [8], "test": [9]})
    monkeypatch.setattr(r.signal, "signal", lambda *_: None)
    monkeypatch.setenv("HL_PAUSE", "")
    for name in r.WEIGHTS.values():
        parent = source / name
        parent.mkdir(parents=True)
        w = parent / "best.safetensors"
        w.write_bytes(b"test")
        r.write(parent / "fit.json", {"sha": r.digest(w)})
    for domain, name in [
        ("songdo", "renew-data"),
        ("parking", "renew711-data"),
        ("air", "vehicle-e2e-data"),
    ]:
        bank = source / name
        bank.mkdir()
        for i, part in enumerate(["train", "validation", "test"]):
            r.write(
                bank / f"{domain}-{part}.json",
                {"rows": [{"id": i, "boxes": [[1, 1, 1, 4, 4]]}]},
            )
            (bank / f"{domain}-{part}.safetensors").touch()
        if domain == "air":
            for k in ["validation.json", "test.json", "frames.zip"]:
                (bank / k).touch()
        r.write(
            bank / "ready.json",
            {"assets": {p.name: r.digest(p) for p in bank.iterdir()}},
        )
    cache = source / "renew2831-data"
    cache.mkdir()
    for i in (8, 9):
        (cache / f"pyramid-{i}.json").touch()
    r.write(
        cache / "ready.json",
        {
            "meta": {"data_video": r.digest(bank / "ready.json")},
            "assets": {p.name: r.digest(p) for p in cache.iterdir()},
        },
    )
    r.prepare("v", END)
    out = work / "renew3235-data"
    assert len(r.load(out / "ready.json")["assets"]) == 28
    assert r.load(out / "parking-small.json")["ids"] == [0]
    (out / "frames.zip").write_bytes(b"bad")
    r.prepare("v", END)
    assert (out / "frames.zip").read_bytes() == b""
