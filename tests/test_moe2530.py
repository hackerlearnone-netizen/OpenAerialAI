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

import moe2530 as r

CPU = torch.device("cpu")
END = float("inf")


@pytest.mark.parametrize("stage", ["prepare", "queue"])
def test_embedded(tmp_path, stage):
    nb = json.loads((ROOT / f"notebooks/kaggle_moe2530_{stage}.ipynb").read_bytes())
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
    assert "from moe2530 import prepare,run" in args["RUNNER"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for f in ("renew1819.py", "moe2530.py", "vision4/retrieval.py"):
            assert z.read(f).decode() == (ROOT / "experiments" / f).read_text()
    archive = tmp_path / "src.zip"
    archive.write_bytes(raw)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import moe2530 as r; assert 'src.zip' in r.__file__; assert r.EPOCHS==8",
        ],
        env=dict(
            os.environ,
            PYTHONPATH=str(archive) + os.pathsep + str(ROOT / "artifacts/ow2/lib"),
        ),
        cwd=tmp_path,
        check=True,
        timeout=120,
    )


def test_regions():
    boxes = [
        [1, 2, 10, 20],
        [550, 10, 600, 40],
        [2, 380, 55, 390],
        [600, 360, 620, 400],
    ]
    p = [{"boxes": [b], "scores": [0.9], "labels": [1]} for b in boxes]
    assert len(r.merge(p, [0, 1, 2, 3])["boxes"]) == 4
    assert not r.merge(p, [3, 2, 1, 0])["boxes"]
    assert r.new_hits(p[0], p[0], {"boxes": [[1, *boxes[0]]]}) == [0]
    assert r.new_hits(p[0], p[1], {"boxes": [[1, *boxes[1]]]}) == [1]


def test_complete(tmp_path, monkeypatch):
    import copy

    from PIL import Image

    work = tmp_path / "work"
    bank, prior, cache, vis = [tmp_path / x for x in ["bank", "prior", "cache", "vis"]]
    for p in (work, bank, prior, cache, vis):
        p.mkdir()
    monkeypatch.setattr(r, "inputs", lambda: (bank, prior, cache, vis))
    monkeypatch.setattr(r, "identity", lambda *args: {"source": "example"})
    monkeypatch.setattr(r.e2e, "WORK", work)
    monkeypatch.setattr(r.old, "pause", lambda *args: None)
    monkeypatch.setattr(r, "EPOCHS", 2)
    monkeypatch.setattr(r, "SCALES", (1,))
    p = {"boxes": [[5.0, 5.0, 15.0, 15.0]], "labels": [1], "scores": [0.9]}
    y = {"boxes": [[1, 5, 5, 15, 15]]}
    entries = {}
    for d in r.DOMAINS:
        (cache / d).mkdir()
        (prior / ("39-" + d)).mkdir()
        entries[d + "-1"] = {"scores": {"adaptive": {"usage": [0, 1, 2, 6]}}}
        for part in ("validation", "test"):
            name = part + "-1-0.json"
            rows = [
                {
                    "i": i,
                    "q": [0.7, 0.6, 0.4, 0.8] if part == "validation" else [],
                    "y": y,
                    "pred": [p] * 4,
                }
                for i in range(6)
            ]
            r.write(cache / d / name, {"rows": rows})
            base = copy.deepcopy(p)
            if d == "parking":
                base["labels"] = [2]
            r.write(
                prior / ("39-" + d) / name,
                {"full": [base] * 6, "tiles": [[[[70, 60, 80, 70], 1, 0.8]]] * 6},
            )
            labels = [
                {"boxes": [[base["labels"][0], 5, 5, 15, 15], [1, 70, 60, 80, 70]]}
            ] * 6
            if d == "songdo":
                for row in rows:
                    row["y"] = labels[0]
                r.write(cache / d / name, {"rows": rows})
            r.write(bank / f"{d}-{part}.json", {"rows": labels})
    r.write(
        cache / "summary.json",
        {"23": {"policy": "adaptive"}, "cached_controls": entries},
    )

    def read(b, d, part):
        return torch.ones(6, 3, 96, 160, dtype=torch.uint8), r.load(
            b / f"{d}-{part}.json"
        )["rows"]

    monkeypatch.setattr(r.r.renew, "read", read)
    r.prepare("example", END)
    prep = work / "moe2530-data"
    out = work / "moe2530"
    out.mkdir()
    original = r.fit

    def pause(*args):
        def stop(*args):
            raise r.Pause()

        return original(*args[:-1], stop)

    monkeypatch.setattr(r, "fit", pause)
    with pytest.raises(r.Pause):
        r.train(prep, out, "26", CPU, END)
    assert (out / "26/resume.pt").exists()
    monkeypatch.setattr(r, "fit", original)
    for k in ("26", "27", "29"):
        assert len(r.train(prep, out, k, CPU, END)[1]) == 3
    parts = r.inputs()
    for lane in range(2):
        r.source_panels(parts, out, lane, "validation", CPU, END)
    r.lock(out)
    assert r.load(out / "locked.json")["router"] in r.TASKS
    for lane in range(2):
        r.source_panels(parts, out, lane, "test", CPU, END)
    monkeypatch.setattr(r.old, "expert", lambda *args: None)
    monkeypatch.setattr(r.r, "predict", lambda *args: [p])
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
        r.external(parts, out, lane, CPU, END)
    assert r.load(out / "visdrone.json")["scores"]["28"]["matched_small"] == 1
    assert r.load(out / "pneuma.json")["scores"]["28"]["TP"] == 1
