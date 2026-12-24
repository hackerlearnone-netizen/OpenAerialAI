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

import moe3136 as r

CPU = torch.device("cpu")
END = float("inf")


@pytest.mark.parametrize("stage", ["prepare", "queue"])
def test_embedded(tmp_path, stage):
    nb = json.loads((ROOT / f"notebooks/kaggle_moe3136_{stage}.ipynb").read_bytes())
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
    assert "from moe3136 import prepare,run" in args["RUNNER"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for f in ("renew1819.py", "moe3136.py", "moe2530.py"):
            assert z.read(f).decode() == (ROOT / "experiments" / f).read_text()
    archive = tmp_path / "src.zip"
    archive.write_bytes(raw)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import moe3136 as r; assert 'src.zip' in r.__file__; assert r.EPOCHS==8",
        ],
        env=dict(
            os.environ,
            PYTHONPATH=str(archive) + os.pathsep + str(ROOT / "artifacts/ow2/lib"),
        ),
        cwd=tmp_path,
        check=True,
        timeout=120,
    )


def test_collapse_guard_and_two_expert_cap():
    panel = {"scores": {}, "primary": {}, "usage": {}}
    for k in r.POLICIES:
        score = 0.8 if k == "quality" else 0.99
        panel["scores"][k] = {"AP50": score, "small": score}
        panel["primary"][k] = {"28": 1, "38": 1} if k == "quality" else {"38": 2}
        panel["usage"][k] = panel["primary"][k]
    assert r.select([panel])["policy"] == "quality"
    nets = {k: r.gate(k) for k in r.TASKS}
    for m in nets.values():
        for p in m.parameters():
            p.data.zero_()
    picks = r.choices(nets, torch.zeros(1, 3, 96, 160))
    assert len(picks["dual-05"][0]) == 2
    p = {"boxes": [[1, 2, 6, 7]], "scores": [0.9], "labels": [1]}
    assert len(r.combine([p, p], [0, 1])["boxes"]) == 1


def test_pipeline(tmp_path, monkeypatch):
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
    monkeypatch.setattr(r, "SCALES", (1,))
    monkeypatch.setattr(r.prev, "model", lambda past, key, device: r.prev.Router(key))
    p = {"boxes": [[5.0, 5.0, 15.0, 15.0]], "scores": [0.9], "labels": [1]}
    labels = {}
    for d in r.DOMAINS:
        (cache / d).mkdir()
        labels[d] = [{"boxes": [[1 if d == "songdo" else 2, 5, 5, 15, 15]]}] * 6
        for part in ("validation", "test"):
            rows = [
                {
                    "i": i,
                    "q": [0.9, 0.7, 0.5, 0.6] if part == "validation" else [],
                    "y": {"boxes": [[1, 5, 5, 15, 15]]},
                    "pred": [p] * 4,
                }
                for i in range(6)
            ]
            r.write(cache / d / f"{part}-1-0.json", {"rows": rows})
    r.write(
        cache / "summary.json", {"24": {d + "-1": {"AP50": 0.7} for d in r.DOMAINS}}
    )
    r.write(
        past / "summary.json",
        {
            "source": {
                d + "-1": {"routing": {"scores": {"26": {"AP50": 0.6}}}}
                for d in r.DOMAINS
            }
        },
    )

    def read(bank, d, part):
        return torch.ones(6, 3, 96, 160, dtype=torch.uint8), labels[d]

    monkeypatch.setattr(r.r.renew, "read", read)
    r.prepare("example", END)
    r.prepare("example", END)
    prep = work / "moe3136-data"
    out = work / "moe3136"
    out.mkdir()
    original = r.fit

    def pause(*args):
        def stop(*args):
            raise r.Pause()

        return original(*args[:-1], stop)

    monkeypatch.setattr(r, "fit", pause)
    with pytest.raises(r.Pause):
        r.train(prep, out, "32", CPU, END)
    assert (out / "32/resume.pt").exists()
    monkeypatch.setattr(r, "fit", original)
    for k in r.TASKS:
        assert len(r.train(prep, out, k, CPU, END)[1]) == 3
    nets = r.load_gates(out, CPU)
    for d in r.DOMAINS:
        panel = r.panel(parts, out, d, "validation", 1, nets, CPU, END)
        assert panel["scores"]["28"]["frames"] == 2
        assert "historical_AP50" not in panel
        r.write(out / f"validation-{d}-1.json", panel)
    r.lock(out)
    assert not r.load(out / "locked.json")["promoted"]
    result = r.panel(parts, out, "songdo", "test", 1, nets, CPU, END)
    assert result["oracle_mean_frame_F1"] == 1
    assert result["historical_AP50"] == {"24": 0.7, "30": 0.6}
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
    assert r.load(out / "visdrone.json")["scores"]["selected"]["matched_small"] == 1
    assert r.load(out / "pneuma.json")["scores"]["selected"]["TP"] == 1
