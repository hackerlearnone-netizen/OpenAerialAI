import ast
import base64
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from importlib import import_module

import sensors4654 as s
from hl.checkpoint import Pause
from hl.data import write
from sensors4654.models import CLASSES, GROUP, build, forward
from sensors4654.train import evaluate, split


def test_old():
    d = json.loads((ROOT / "results/sensors37_45_summary.json").read_bytes())
    assert set(d) == set(map(str, range(37, 46)))
    assert len(d["45"]) == 7
    assert all(
        row["selected"] == d["44"][k.split("-")[0]]["name"]
        for k, row in d["45"].items()
    )
    assert (
        sum(
            row["scores"][row["selected"]]["score"]
            == max(m["score"] for m in row["scores"].values())
            for row in d["45"].values()
        )
        == 3
    )


def test_payload():
    hashes = []
    for stage in ["prepare", "queue"]:
        cells = json.loads(
            (ROOT / "notebooks" / f"sensors46_54_{stage}.ipynb").read_bytes()
        )["cells"]
        assert all(not c.get("outputs") for c in cells)
        code = "".join(cells[-1]["source"])
        compile(code, "cell", "exec")
        v = {
            getattr(n.targets[0], "id", None): ast.literal_eval(n.value)
            for n in ast.parse(code).body
            if isinstance(n, ast.Assign)
            and getattr(n.targets[0], "id", None) in ("PAYLOAD", "SOURCE", "WORKER")
        }
        assert (
            "sensors4654-v1" in code and "from sensors4654 import trial" in v["WORKER"]
        )
        compile(v["WORKER"], "worker", "exec")
        hashes.append(v["SOURCE"])
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(v["PAYLOAD"]))) as z:
            assert all(k.endswith(".py") for k in z.namelist())
            for p in (ROOT / "experiments/sensors4654").glob("*.py"):
                assert z.read("sensors4654/" + p.name).decode() == p.read_text()
    assert hashes[0] == hashes[1]


@pytest.mark.parametrize("name", list(GROUP))
def test_models(name):
    group = GROUP[name]
    channels = {
        "urban": 4,
        "world": 9,
        "forest": 14,
        "spectra": 128,
        "hyper": 64,
        "change": 9,
    }[group]
    dims = (32, 32) if group in ("change", "world", "urban") else ()
    net = build(name).train()
    x = torch.rand(2, channels, *dims)
    logits = forward(net, name, x)
    assert logits.shape == (2, CLASSES[group], *dims)
    logits.mean().backward()
    assert any(p.grad is not None for p in net.parameters())


def test_folds():
    d = (torch.rand(8, 9, 16, 16), torch.randint(2, (8, 16, 16)), list("abcdabcd"))
    events = set()
    for i in range(2):
        train, held = split(d, i)
        assert not set(train[2]) & set(held[2])
        events.update(held[2])
    assert events == set("abcd")
    names = s.CANDIDATES["change"]
    r = evaluate({n: build(n).eval() for n in names}, d, "cpu", float("inf"))
    assert set(r) == set(names) | {"mean"}
    choice = s.decide("change", r, [r, r])
    reg = {"version": 15, "private": True, "groups": {"change": choice}}
    assert s.choose(reg, "change", [6, 7, 8])[0] == "42-latest"
    with pytest.raises(ValueError):
        s.choose(reg, "change", [1])


def test_stop(tmp_path, monkeypatch):
    t = import_module("sensors4654.train")
    bank = tmp_path / "data"
    bank.mkdir()
    write(bank / "ready.json", {})

    def read(bank, group, part):
        assert part != "test"
        return torch.rand(6, 64), torch.arange(6) % 4, ["a"] * 6

    monkeypatch.setattr(t, "read", read)
    settings = (bank, tmp_path, "50-transfer", torch.device("cpu"), float("inf"))

    def interrupt(*args):
        raise Pause()

    monkeypatch.setattr(t, "evaluate", interrupt)
    with pytest.raises(Pause):
        t.train(*settings)
    assert (tmp_path / "50-transfer/resume.pt").exists()
    monkeypatch.setattr(t, "evaluate", evaluate)
    assert len(t.train(*settings)[1]) == 17
    assert t.train(*settings) == t.train(*settings)


def test_registry_and_final(tmp_path, monkeypatch):
    from sensors913 import snapshot
    from sensors4654.data import previous, prior
    from sensors4654.models import CHANNELS, LEGACY, SPECS
    from sensors4654.train import best

    from openaerialai.tracks.prepare import digest

    bank = tmp_path / "sensors4654-v1" / "46-54" / "data"
    out = bank.parent / "runs"
    out.mkdir(parents=True)
    for name in GROUP:
        if name in LEGACY:
            t, k = LEGACY[name]
            folder = prior(bank).parent / "runs" / str(t) / k
        elif name in SPECS:
            folder = previous(bank) / "runs" / name
        else:
            folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        snapshot(build(name), folder / "best.safetensors")
        write(folder / "fit.json", {"sha": digest(folder / "best.safetensors")})
        assert best(bank, out, name).exists()
    for fold in range(2):
        folder = out / f"fold-{fold}"
        folder.mkdir()
        write(
            folder / "held.json",
            {
                n: {"domains": {"x": 0.1}, "score": 0.1}
                for n in (*s.CANDIDATES["change"], "mean")
            },
        )

    def read(bank, g, part):
        if part != "validation":
            assert (out / "router-v15.json").exists()
        dims = (32, 32) if g in ("urban", "world", "change") else ()
        return (
            torch.rand(2, 14 if g == "forest" else CHANNELS[g], *dims),
            torch.randint(CLASSES[g], (2, *dims)),
            ["x", "y"],
        )

    monkeypatch.setattr(s, "read", read)
    device = torch.device("cpu")
    registry, _ = s.trial(bank, out, 53, device, float("inf"))
    assert set(registry) == set(s.CANDIDATES)
    results, _ = s.trial(bank, out, 54, device, float("inf"))
    assert len(results) == 10
    assert (
        s.route(bank, out, "change", read(bank, "change", "test")[0], [6, 7, 8])[0]
        == "42-latest"
    )
    assert s.trial(bank, out, 54, device, float("inf"))[0] == results
