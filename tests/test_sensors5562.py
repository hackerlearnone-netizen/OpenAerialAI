import ast
import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
import sensors5562 as s
from hl.checkpoint import Pause
from hl.data import write
from sensors5562 import data, router
from sensors5562.models import CLASSES, GROUP, NEW, build, logits


def test_results():
    d = json.loads((ROOT / "results/sensors46_54_summary.json").read_bytes())
    assert set(d) == set(map(str, range(46, 55)))
    assert all(
        v["selected"] == d["53"][k.split("-")[0]]["choice"] for k, v in d["54"].items()
    )
    assert (
        sum(
            v["scores"][v["selected"]]["score"]
            == max(m["score"] for m in v["scores"].values())
            for v in d["54"].values()
        )
        == 2
    )
    assert len(d["54"]) == 10


def test_bundle():
    hashes = set()
    for stage in ["prepare", "queue"]:
        cells = json.loads(
            (ROOT / "notebooks" / f"sensors55_62_{stage}.ipynb").read_bytes()
        )["cells"]
        assert all(not c.get("outputs") for c in cells)
        code = "".join(cells[-1]["source"])
        compile(code, "nb", "exec")
        args = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in ast.parse(code).body
            if isinstance(n, ast.Assign)
            and getattr(n.targets[0], "id", None) in ("PAYLOAD", "SOURCE", "WORKER")
        }
        assert "from sensors5562 import trial" in args["WORKER"]
        assert "sensors5562-v1" in code and "TASKS!=list(range(55,63))" in code
        compile(args["WORKER"], "worker", "exec")
        raw = base64.b64decode(args["PAYLOAD"])
        assert hashlib.sha256(raw).hexdigest() == args["SOURCE"]
        hashes.add(args["SOURCE"])
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert all(k.endswith(".py") for k in z.namelist())
            for p in (ROOT / "experiments/sensors5562").glob("*.py"):
                assert z.read("sensors5562/" + p.name).decode() == p.read_text()
    assert len(hashes) == 1


def test_resume_before_floods(tmp_path, monkeypatch):
    bank = tmp_path / "current/tasks/data"
    bank.mkdir(parents=True)
    prior = data.prior(bank)
    (prior / "data").mkdir(parents=True)
    (prior / "runs").mkdir()
    write(prior / "data/ready.json", {"assets": {}})
    weight = prior / "runs/test.bin"
    weight.write_bytes(b"test")
    monkeypatch.setattr(data, "old_path", lambda bank, n: weight)
    monkeypatch.setattr(data, "MENUS", {})
    write(prior / "runs/router-v15.json", {
        "private": True, "version": 15, "groups": {}, "sha": {"39-all": data.digest(weight)}
    })
    for group, stems in [
        ("backbones", ["55-swin.pth", "55-fcn.pth"]),
        ("flight", ["urban-locked"]),
        ("points", ["points-" + p for p in data.PARTS]),
        ("world", ["world-expand", "world-locked"]),
    ]:
        files = {}
        for stem in stems:
            for ext in ([""] if group == "backbones" else [".json", ".safetensors"]):
                path = bank / (stem + ext)
                path.write_bytes(b"original")
                files[path.name] = data.digest(path)
        write(bank / (group + ".done.json"), {"source": data.PRE_FLOOD_FIX, "files": files})

    def floods(bank, cache, deadline):
        for part in ("adapt", "calibration", "locked"):
            for ext in (".json", ".safetensors"):
                (bank / ("change-" + part + ext)).write_bytes(b"new")

    monkeypatch.setattr(data, "floods", floods)
    data.prepare(bank, "new", float("inf"), [55])
    assert data.load(bank / "ready.json")["source"] == "new"
    with pytest.raises(ValueError, match="Changed code"):
        data.prepare(bank, "different", float("inf"), [55])
    (bank / "world-expand.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed input"):
        data.prepare(bank, "new", float("inf"), [55])


def test_cloudy_scene_does_not_discard_split(tmp_path, monkeypatch, capsys):
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w"):
        pass
    monkeypatch.setattr(data, "fetch", lambda *a, **kw: archive)
    saved = {}

    def save(bank, key, xs, ys, labels):
        saved[key] = labels

    def windows(z, root, deadline):
        if not root.endswith("spain_extremadura/1"):
            yield np.zeros((9, 128, 128)), np.zeros((128, 128))

    monkeypatch.setattr(data.old, "save", save)
    monkeypatch.setattr(data, "patches", windows)
    data.floods(tmp_path, tmp_path, float("inf"))
    assert "Skipping adapt spain_extremadura/1" in capsys.readouterr().out
    assert saved["change-adapt"] == [e for e in data.ADAPT if e != "spain_extremadura/1"]
    assert saved["change-calibration"] == list(data.CALIBRATION)
    assert saved["change-locked"] == list(data.TEST)
    monkeypatch.setattr(data, "ADAPT", ("spain_extremadura/1",))
    with pytest.raises(ValueError, match="split adapt"):
        data.floods(tmp_path, tmp_path, float("inf"))


def test_flood(tmp_path):
    def array(z, name, a):
        stream = io.BytesIO()
        np.save(stream, a)
        z.writestr("scene/" + name, stream.getvalue())

    p = tmp_path / "data.zip"
    with zipfile.ZipFile(p, "w") as z:
        for i in range(5):
            a = np.zeros((130, 100, 14), dtype=np.uint16)
            if i == 3:
                a[0, 0, -1] = 1
            array(z, f"all_bands/{i}.npy", a)
            stream = io.BytesIO()
            Image.new("RGB", (100, 130), (i, 0, 0)).save(stream, format="PNG")
            z.writestr(f"scene/rgb/{i}.png", stream.getvalue())
        array(z, "mask.npy", np.zeros((130, 100)))
    with zipfile.ZipFile(p) as z:
        rows = list(data.patches(z, "scene", float("inf")))
    assert len(rows) == 2
    assert rows[0][0][::3, 0, 1].tolist() == [0, 3, 4]
    assert rows[0][1][0, 0] == rows[1][1][-1, -1] == 255
    assert rows[0][1][0, 1] == 0


WIDTH = {
    "urban": 4,
    "forest": 110,
    "world": 9,
    "spectra": 128,
    "hyper": 64,
    "change": 9,
}


def small(g, n=2):
    dims = (64, 64) if g in ("urban", "world", "change") else ()
    return (
        torch.rand(n, WIDTH[g], *dims),
        torch.randint(CLASSES[g], (n, *dims)),
        ["site"] * n,
    )


@pytest.mark.parametrize("name", sorted(NEW))
def test_model(name):
    net = build(name).train()
    x, y, _ = small(GROUP[name])
    z = logits(net, name, x)
    assert z.argmax(1).shape == y.shape
    z.mean().backward()
    assert all(p.grad is not None for p in net.parameters() if p.requires_grad)


def test_choose():
    a = torch.zeros(2, 9, 16, 16)
    a[1, 6:] = 1
    p = {
        "cut": 0.5,
        "bins": ["43-transformer", "42-siamese+60-adapt"],
        "order": ["43-transformer", "42-siamese"],
    }
    assert router.choose("change", p, a, range(9)) == p["bins"]
    assert router.choose("change", p, a, range(3, 9))[0] == "42-siamese"
    with pytest.raises(ValueError):
        router.choose("change", p, a, [])


def test_resume(tmp_path, monkeypatch):
    bank = tmp_path / "data"
    bank.mkdir()
    write(bank / "ready.json", {})

    def read(bank, g, part):
        assert part != "test"
        return small(g, 9)

    monkeypatch.setattr(s, "read", read)

    def stop(*args):
        raise Pause()

    args = (bank, tmp_path, "59-shape", torch.device("cpu"), float("inf"))
    monkeypatch.setattr(s, "assess", stop)
    with pytest.raises(Pause):
        s.train(*args)
    assert (tmp_path / "59-shape/resume.pt").exists()
    monkeypatch.setattr(s, "assess", router.assess)
    first = s.train(*args)
    assert first == s.train(*args) and len(first[1]) == 16


def test_pipeline(tmp_path, monkeypatch):
    bank = tmp_path / "data"
    out = tmp_path / "runs"
    out.mkdir()
    monkeypatch.setattr(s, "prior", lambda bank: tmp_path)
    write(
        out / "router-v15.json",
        {"groups": {g: {"members": [ns[0]]} for g, ns in s.MENUS.items()}},
    )
    monkeypatch.setattr(s, "path", lambda *a: out / "router-v15.json")
    monkeypatch.setattr(s, "model", lambda b, o, n, d, *rest: build(n).eval())

    def read(bank, g, part):
        if part not in ("validation", "calibration"):
            assert (out / "router-v16.json").exists()
        return small(g)

    monkeypatch.setattr(s, "read", read)
    device = torch.device("cpu")
    policies, _ = s.trial(bank, out, 61, device, float("inf"))
    assert len(policies) == 6
    scores, _ = s.trial(bank, out, 62, device, float("inf"))
    assert len(scores) == 13 and "change-locked" in scores
    assert all({"V15", "V16", "fixed"} <= set(r["scores"]) for r in scores.values())
    actions, y, c = s.route(bank, out, "change", small("change")[0], range(9))
    assert y.shape == c.shape and len(actions) == 2
    assert s.trial(bank, out, 62, device, float("inf"))[0] == scores


def test_floor():
    scores = {
        "V15": {"score": 0.3},
        "V16": {
            "score": 0.499999,
            "per_class": [1, 0.4, 0],
            "support": [10, 1, 0],
            "domains": {"A": 0.4},
        },
        "single": {"score": 0.7},
    }
    r = s.target(scores, "urban")
    assert not r["met"] and r["any_single_met"]
    assert r["below_classes"] == [1] and r["unsupported_classes"] == [2]
    scores["V16"]["score"] = 0.5
    r = s.target(scores, "urban")
    assert r["met"] and not r["all_observed_met"]
    assert s.dashboard({"test": {"target": r}})["all_panels_met"] is False
    assert not set(data.ADAPT) & set(data.CALIBRATION)
    assert not {k.split("/")[0] for k in data.ADAPT} & {
        k.split("/")[0] for k in data.CALIBRATION
    }


def test_crop():
    mask = torch.zeros((2, 32, 32), dtype=torch.long)
    mask[0, -1, -1] = 3
    x, y = s.rare_crop(mask[:, None].float(), mask, torch.ones(10))
    assert y[0].max() == 3 and torch.equal(x[:, 0], y)


def test_growth_worker():
    nb = json.loads((ROOT / "notebooks/sensors55_62_queue.ipynb").read_bytes())
    cell = ast.parse("".join(nb["cells"][-1]["source"]))
    worker = next(
        ast.literal_eval(n.value)
        for n in cell.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "WORKER"
    )
    assert "round_goals(panels)" in worker
    import runpy

    helper = runpy.run_path(str(ROOT / "tools/sensor_goals.py"))
    assert (ROOT / "tools/sensor_goals.py").read_text() in worker
    old = {
        "score": 0.4,
        "support": [2, 1, 0],
        "per_class": [0.2, 0.6, 0],
        "domains": {"a": 0.4},
        "domain_support": {"a": [2, 1, 0]},
    }
    new = dict(old, score=0.5, per_class=[0.5, 0.5, 0], domains={"a": 0.3})
    panels = {"x": {"scores": {"V15": old, "V16": new}, "target": {"metric": "mIoU"}}}
    report = helper["round_goals"](panels)
    assert report["regressions"] == ["x"]
    assert report["tests"]["x"]["regressions"] == ["domain/a", "class/1"]
    assert report["tests"]["x"]["world_rank"] is None
    assert report["incomplete"] == ["x"]
    new["support"] = [1, 1, 0]
    with pytest.raises(ValueError):
        helper["round_goals"](panels)
