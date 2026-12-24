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
import moe2024 as r

CPU = torch.device("cpu")
END = float("inf")


@pytest.mark.parametrize("stage", ["prepare", "queue"])
def test_embedded(tmp_path, stage):
    nb = json.loads((ROOT / f"notebooks/kaggle_moe2024_{stage}.ipynb").read_bytes())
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
    assert "from moe2024 import prepare,run" in args["RUNNER"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for f in ("renew1819.py", "moe2024.py", "vision4/retrieval.py"):
            assert z.read(f).decode() == (ROOT / "experiments" / f).read_text()
    archive = tmp_path / "src.zip"
    archive.write_bytes(raw)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import moe2024 as r; assert 'src.zip' in r.__file__; assert r.r.geometry(151,99)<.01",
        ],
        env=dict(
            os.environ,
            PYTHONPATH=str(archive) + os.pathsep + str(ROOT / "artifacts/ow2/lib"),
        ),
        cwd=tmp_path,
        check=True,
        timeout=120,
    )


def test_saturated():
    p = {"boxes": [[0, 0, 4, 4]] * 300, "scores": [0.9] * 300, "labels": [1] * 300}
    q = r.r.fuse(
        p,
        [
            ([0, 0, 4, 4], 1, 0.99),
            ([10, 10, 16, 16], 1, 0.9),
            ([10, 10, 16, 16], 1, 0.88),
        ],
        0.65,
        0,
    )
    assert len(q["scores"]) == 301 and q["boxes"][:300] == p["boxes"]


def test_escalation():
    calls = []

    def get(i):
        calls.append(i)
        return {"boxes": [[i * 20, 0, i * 20 + 5, 5]], "labels": [1], "scores": [0.9]}

    _, ids = r.route(
        torch.tensor([0.51, 0.49]),
        torch.tensor([[0.6, 0.4], [0.2, 0.8]]),
        "adaptive",
        get,
    )
    assert ids == [0, 3, 1]
    assert r.car(
        {"labels": [1, 2], "boxes": [[0] * 4, [1] * 4], "scores": [0.2, 0.8]},
        "person26",
    )["scores"] == [0.8]


def test_resume_and_compare(tmp_path, monkeypatch):
    p = {"boxes": [[1.0, 2.0, 8.0, 9.0]], "scores": [0.9], "labels": [1]}
    y = {"boxes": [[1, 1, 2, 8, 9]]}
    monkeypatch.setattr(r, "EPOCHS", 2)
    for d in r.DOMAINS:
        (tmp_path / d).mkdir()
        for part in ("validation", "test"):
            r.write(tmp_path / f"{d}-{part}.json", {"rows": [y] * 6})
            for scale in r.SCALES:
                rows = [
                    {
                        "i": i,
                        "x": [0.2] * 48,
                        "y": y,
                        "pred": [p] * 4,
                        "q": [0.9, 0.7, 0.6, 0.5] if part == "validation" else [],
                    }
                    for i in range(6)
                ]
                r.write(
                    tmp_path / d / f"{part}-{scale}-0.json",
                    {"rows": rows, "saturated": 0},
                )
        replay = tmp_path / ("replay-" + d)
        replay.mkdir()
        r.write(replay / "report.json", {})
    monkeypatch.setattr(r, "inputs", lambda: (tmp_path, tmp_path))
    monkeypatch.setattr(r, "expert", lambda *args: None)
    monkeypatch.setattr(
        r.r.renew,
        "read",
        lambda bank, d, part: (
            torch.zeros(6, 3, 544, 960, dtype=torch.uint8),
            [{"boxes": [[1 if d == "songdo" else 2, 1, 2, 8, 9]]}] * 6,
        ),
    )
    monkeypatch.setattr(r.r, "predict", lambda *args: [p])
    original = r.fit

    def interrupted(*args):
        def stop(*args):
            raise r.Pause()

        return original(*args[:-1], stop)

    monkeypatch.setattr(r, "fit", interrupted)
    with pytest.raises(r.Pause):
        r.finish(tmp_path, tmp_path, END, CPU)
    assert (tmp_path / "20" / "resume.pt").exists()
    monkeypatch.setattr(r, "fit", original)
    r.finish(tmp_path, tmp_path, END, CPU)
    assert r.load(tmp_path / "summary.json")["23"]["policy"] == "single"
    assert len(r.load(tmp_path / "weights.json")) == 3

    assert r.load(tmp_path / "summary.json")["24"]["songdo-1"]["calls"] == 1


def test_cpu_manifest(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    bank = tmp_path / "renew3235-data"
    prior = tmp_path / "renew3641"
    bank.mkdir()
    prior.mkdir()
    monkeypatch.setattr(r.e2e, "WORK", work)
    monkeypatch.setattr(r.e2e, "INPUT", tmp_path)
    monkeypatch.setattr(r.signal, "signal", lambda *_: None)
    monkeypatch.setenv("HL_PAUSE", "")
    r.write(bank / "ready.json", {"private": True, "assets": {}})
    r.write(prior / "identity.json", {})
    weights = {}
    for k in ("37", "38"):
        (prior / k).mkdir()
        f = prior / k / "best.safetensors"
        f.write_bytes(b"sample")
        weights[k] = {f.name: r.digest(f)}
    r.write(prior / "weights.json", weights)
    for d in r.DOMAINS:
        cache = prior / ("39-" + d)
        cache.mkdir()
        for part in ("validation", "test"):
            for scale in r.SCALES:
                r.write(cache / f"{part}-{scale}-0.json", {"tiles": [[]]})
    monkeypatch.setattr(
        r.r.renew,
        "read",
        lambda b, d, part: (
            torch.zeros(1, 3, 544, 960, dtype=torch.uint8),
            [{"pixel_sha": d + part}],
        ),
    )
    r.prepare("source", END)
    assert len(r.load(work / "moe2024-data" / "ready.json")["assets"]) == 12
    f.write_bytes(b"changed")
    with pytest.raises(ValueError):
        r.prepare("source", END)
