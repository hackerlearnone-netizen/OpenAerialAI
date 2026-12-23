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
import renew3641 as r

CPU = torch.device("cpu")
END = float("inf")


@pytest.mark.parametrize("stage", ["prepare", "queue"])
def test_embedded(tmp_path, stage):
    nb = json.loads((ROOT / f"notebooks/kaggle_renew3641_{stage}.ipynb").read_bytes())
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
    assert "from renew3641 import prepare,run" in args["RUNNER"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for f in ("renew1819.py", "renew3641.py", "vision4/retrieval.py"):
            assert z.read(f).decode() == (ROOT / "experiments" / f).read_text()
    archive = tmp_path / "src.zip"
    archive.write_bytes(raw)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import renew3641 as r; assert 'src.zip' in r.__file__; assert r.geometry(151,99)<.01",
        ],
        env=dict(
            os.environ,
            PYTHONPATH=str(archive) + os.pathsep + str(ROOT / "artifacts/ow2/lib"),
        ),
        cwd=tmp_path,
        check=True,
        timeout=120,
    )


def test_geometry_and_fusion():
    assert r.geometry(1279, 721) < 0.01
    p = {"boxes": [[1.0, 1.0, 10.0, 10.0]], "labels": [1], "scores": [0.9]}
    q = r.fuse(
        p,
        [([1.0, 1.0, 10.0, 10.0], 1, 0.99), ([20.0, 20.0, 30.0, 30.0], 1, 0.8)],
        0.65,
        0,
    )
    assert q["labels"] == [1, 1] and q["boxes"][0] == p["boxes"][0]
    assert r.fuse(p, [], 2, 1)["boxes"] == []


def test_training(tmp_path, monkeypatch):
    from renew711 import architecture

    monkeypatch.setattr(r, "parent", lambda *args: architecture("small"))
    x = torch.randint(255, (2, 3, 64, 96), dtype=torch.uint8)

    def read(bank, d, part):
        return x, [{"boxes": [[1 if d == "songdo" else 2, 10, 10, 27, 26]]}] * 2

    monkeypatch.setattr(r.renew, "read", read)
    build = r.build

    def tiny(bank):
        net = build(bank)
        net.transform.min_size = (64,)
        net.transform.max_size = 96
        return net

    monkeypatch.setattr(r, "build", tiny)
    f = tmp_path / "38"
    original = r.measure

    def interrupt(*args):
        raise r.Pause()

    monkeypatch.setattr(r, "measure", interrupt)
    with pytest.raises(r.Pause):
        r.train("38", f, tmp_path, CPU, END)
    assert (f / "resume.pt").exists()
    monkeypatch.setattr(r, "measure", original)
    result = r.train("38", f, tmp_path, CPU, END)
    assert len(result["panels"]) == 6 and len(r.renew.verify(f)[1]) == 5


def test_sequence(tmp_path, monkeypatch):
    monkeypatch.setattr(
        r.e2e, "SPLITS", {"validation": range(12), "test": range(12, 24)}
    )
    for part, indices in r.e2e.SPLITS.items():
        r.write(
            tmp_path / (part + ".json"),
            {str(i): [{"id": 1, "xy": [10, 10]}] for i in indices},
        )
        for i in indices:
            r.write(
                tmp_path / f"pyramid-{i}.json",
                {"rows": [{"xy": [10, 10], "score": 0.8, "feature": [1.0, 0.0]}]},
            )
    assert r.temporal(tmp_path, tmp_path, END)["chosen"] == "9-3"


def test_policy(tmp_path, monkeypatch):
    root = tmp_path / "39-parking"
    root.mkdir()
    folder = tmp_path / "40-parking"
    folder.mkdir()
    x = torch.zeros(2, 3, 64, 96, dtype=torch.uint8)
    rows = [{"boxes": [[1, 1, 1, 10, 10], [2, 11, 11, 19, 19]]}] * 2
    for part in ("validation", "test"):
        r.write(tmp_path / f"parking-{part}.json", {"rows": rows})
    monkeypatch.setattr(r.renew, "read", lambda *args: (x, rows))
    monkeypatch.setattr(r, "parent", lambda *args: torch.nn.Identity())

    def detect(net, x, *args):
        return [
            {"boxes": [[1.0, 1.0, 10.0, 10.0]], "labels": [1], "scores": [0.8]}
            for _ in x
        ]

    monkeypatch.setattr(r, "predict", detect)
    r.collected(root, tmp_path, "parking", CPU, END)
    first = r.policies(folder, tmp_path, "parking", END)
    assert first["chosen"] == "full"
    assert first == r.policies(folder, tmp_path, "parking", END)


def test_cpu(tmp_path, monkeypatch):
    bank = tmp_path / "renew3235-data"
    bank.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(r.e2e, "WORK", work)
    monkeypatch.setattr(r.e2e, "INPUT", tmp_path)
    monkeypatch.setattr(r.signal, "signal", lambda *_: None)
    monkeypatch.setenv("HL_PAUSE", "")
    r.write(bank / "ready.json", {"private": True, "assets": {}})
    x = torch.zeros(2, 3, 64, 96, dtype=torch.uint8)
    monkeypatch.setattr(
        r.renew,
        "read",
        lambda bank, d, p: (
            x,
            [{"boxes": [[1 if d == "songdo" else 2, 1, 2, 23, 28]]}] * 2,
        ),
    )
    r.prepare("v1", END)
    assert len(r.load(work / "renew3641-data" / "ready.json")["36"]) == 6
    with pytest.raises(ValueError):
        r.prepare("v2", END)
