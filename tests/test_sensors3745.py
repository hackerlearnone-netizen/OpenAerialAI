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
import sensors3745 as s
from sensors3745 import data
from sensors3745.models import SPECS, model


def test_previous_results():
    result = json.loads((ROOT / "results/sensors28_36_summary.json").read_bytes())
    assert sum(len(v) for k, v in result.items() if k != "36") == 18
    for row in result["36"]["selected"].values():
        k, name = row["expert"].split("/")
        assert result[k][name] == row["test"]


@pytest.mark.parametrize("name", list(SPECS))
def test_model(name):
    group, cols, k = SPECS[name]
    k = k or 3
    dense = group not in ("spectra", "forest")
    x = torch.rand(3, len(cols), 16, 16) if dense else torch.rand(3, len(cols))
    net = model(name, k)
    logits = net(x)
    assert logits.shape == (3, k, *x.shape[2:])
    logits.square().mean().backward()
    assert all(p.grad is not None for p in net.parameters())


def test_robust():
    assert s.robust({"score": 0.6, "domains": {"a": 0.6, "b": 0.6}}) > s.robust(
        {"score": 0.65, "domains": {"a": 0.95, "b": 0.05}}
    )


def test_run(tmp_path, monkeypatch):
    bank = tmp_path / "bank"
    bank.mkdir()
    out = tmp_path / "runs"
    tasks = [42, 43, 44, 45]
    s.write(bank / "ready.json", {"tasks": tasks})
    visited = []

    def read(bank, group, part):
        if part == "test":
            assert (out / "router-v13.json").exists()
        visited.append(part)
        return torch.rand(3, 9, 16, 16), torch.randint(2, (3, 16, 16)), ["a", "a", "b"]

    monkeypatch.setattr(s, "read", read)

    def run(task):
        return s.trial(bank, out, task, torch.device("cpu"), float("inf"))

    for t in tasks[:-1]:
        run(t)
    assert "test" not in visited
    results, _ = run(45)
    assert len(results["change-test"]["scores"]) == 3
    net, p, confidence = s.route(out, "change", torch.rand(1, 9, 16, 16), [6, 7, 8])
    assert net == "42-latest"
    assert p.shape == confidence.shape
    with pytest.raises(ValueError):
        s.route(out, "change", torch.rand(1, 9, 16, 16), [])
    assert run(45)[0] == results


def test_previous_folder(tmp_path):
    b = tmp_path / "sensors3745-v1" / "37-44" / "data"
    assert (
        data.prior(b)
        == tmp_path / "sensors2836-v1" / "28-29-30-31-32-33-34-35-36" / "data"
    )


def test_pair():
    hashes = []
    for stage in ("prepare", "queue"):
        cells = json.loads(
            (ROOT / "notebooks" / f"sensors37_45_{stage}.ipynb").read_text()
        )["cells"]
        assert all(not c.get("outputs") for c in cells)
        settings = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in ast.parse("".join(cells[1]["source"])).body
            if isinstance(node, ast.Assign) and node.targets[0].id == "TASKS"
        }
        assert settings["TASKS"] == list(range(37, 46))
        code = "".join(cells[-1]["source"])
        compile(code, "nb", "exec")
        ns = {}
        for node in ast.parse(code).body:
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("WORKER", "SOURCE", "PAYLOAD")
            ):
                ns[node.targets[0].id] = ast.literal_eval(node.value)
        hashes.append(ns["SOURCE"])
        assert "from sensors3745 import trial" in ns["WORKER"]
        assert "bank.parents[2]" in ns["WORKER"]
        assert "sensors3745-v1" in code
        compile(ns["WORKER"], "worker", "exec")
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(ns["PAYLOAD"]))) as z:
            assert all(k.endswith(".py") for k in z.namelist())
            for path in (ROOT / "experiments/sensors3745").glob("*.py"):
                assert z.read("sensors3745/" + path.name).decode() == path.read_text()
    assert hashes[0] == hashes[1]


def test_resume(tmp_path, monkeypatch):
    from hl.checkpoint import Pause

    bank = tmp_path / "data"
    bank.mkdir()
    out = tmp_path / "runs"
    s.write(bank / "ready.json", {"tasks": [40]})
    x = torch.rand(32, 8)
    y = torch.arange(32) % 2
    monkeypatch.setattr(s, "read", lambda *_: (x, y, ["site"] * 32))
    evaluate = s.evaluate

    def interrupt(*args):
        raise Pause()

    monkeypatch.setattr(s, "evaluate", interrupt)

    def run():
        return s.expert(bank, out, "40-als", torch.device("cpu"), float("inf"))

    with pytest.raises(Pause):
        run()
    folder = out / "40-als"
    state = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
    assert state["offset"] == 32
    monkeypatch.setattr(s, "evaluate", evaluate)
    first = run()
    assert len(list(folder.glob("epoch-*.safetensors"))) == 20
    assert first == run()


def test_grid():
    import numpy as np
    from sensors3745.spectral import features

    grids = [np.linspace(455, 2400, 119), np.linspace(450, 2296, 206)]
    a, b = [features(np.stack([grid, grid]), grid) for grid in grids]
    np.testing.assert_allclose(a[:, 64:], b[:, 64:], atol=1e-5)
