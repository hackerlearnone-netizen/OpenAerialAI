import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools"))


def test_embedded():
    from build_kaggle_sensors02 import build

    nb = build()
    assert nb == json.loads((ROOT / "notebooks/kaggle_sensors02.ipynb").read_text())
    settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
    env = {}
    exec(settings, env)
    with pytest.raises(PermissionError):
        exec(code, env)
    assert "CUDA_VISIBLE_DEVICES" in code and "sensors02-kaggle" in code
    assert env["MINUTES"] == 90 and env["PRETRAINED_SAR"]


@pytest.fixture
def torch():
    pytest.importorskip("sklearn")
    return pytest.importorskip("torch")


def test_plan_and_records(torch):
    from sensors import EXPERTS
    from sensors02 import plan

    a, b = plan(True)
    assert len(a) == len(b) == 5 and not set(a) & set(b)
    records = json.loads((ROOT / "results/sensors01_summary.json").read_text())["tasks"]
    assert set(sum(plan(False), [])) == {(t, k) for t in EXPERTS for k in records[t]["experts"]}
    for t, keys in EXPERTS.items():
        assert records[t]["selected"] == min(
            keys, key=lambda k: records[t]["experts"][k]["validation_loss"]
        )


def test_pause_and_early_stop(tmp_path, monkeypatch, torch):
    from hl.checkpoint import Pause
    from sensors02 import training

    x = torch.arange(48).view(12, 4).float() / 48
    data = {k: (x, torch.arange(12) % 2) for k in ("train", "validation")}
    cfg = dict(task="temporal", kind="conv1d", batch=4, start=12, limit=40, patience=2, lr=0.0)
    folder = tmp_path / "fit"
    folder.mkdir()
    net = torch.nn.Linear(4, 2)
    original = {k: v.clone() for k, v in net.state_dict().items()}

    def interrupt(_):
        if next(net.parameters()).grad is not None:
            raise Pause()

    with monkeypatch.context() as m:
        m.setattr(training, "check", interrupt)
        with pytest.raises(Pause):
            training.optimize(net, data, folder, cfg, float("inf"))
    state = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
    assert state["offset"] == 4 and state["optimizer"]["state"]
    net = torch.nn.Linear(4, 2)
    r = training.optimize(net, data, folder, cfg, float("inf"))
    assert r["epoch"] == 14 and r["chosen"] == 12
    assert all(torch.equal(v, original[k]) for k, v in net.state_dict().items())


def test_no_test_selection(torch):
    from sensors02.routing import compare

    y = torch.arange(20) % 2
    saved = {str(i): {"validation": torch.randn(20, 2), "test": torch.randn(20, 2)} for i in range(4)}
    result = compare("sar", saved, y, y, None)
    for row in saved.values():
        row["test"] = -row["test"]
    assert result["policy"] == compare("sar", saved, y, 1 - y, None)["policy"]
    assert 1 <= len(result["policy"]["order"]) <= 3


def test_workers(tmp_path, monkeypatch, torch):
    import sensors02 as s
    from hl.data import load, write
    from safetensors.torch import save_file
    from sensors import model

    from openaerialai.tracks.prepare import _save, digest

    bank = tmp_path / "data"
    old = tmp_path / "old"
    out = tmp_path / "new"
    out.mkdir()
    old.mkdir()
    folder = bank / "thermal"
    folder.mkdir(parents=True)
    x = torch.arange(8 * 16 * 16).view(8, 1, 16, 16).float()
    y = torch.nn.functional.one_hot(torch.arange(8) % 4, 4).float()
    files = {k: _save(folder, k, x, y) for k in ("train", "validation", "test")}
    labels = ["a", "b", "c", "d"]
    write(bank / "ready.json", {"tasks": {"thermal": {"files": files, "labels": labels}}})
    identity = dict(ready=digest(bank / "ready.json"))
    write(old / "identity.json", identity)
    keys = ("cnn", "residual", "dilated")
    monkeypatch.setattr(s, "EXPERTS", {"thermal": keys})
    rows = {}
    for i, k in enumerate(keys):
        src = old / str(i % 2) / "thermal" / k
        src.mkdir(parents=True)
        path = src / "best.safetensors"
        save_file(model("thermal", k, 4).state_dict(), str(path))
        rows[k] = dict(sha256=digest(path), epoch=39, test=dict(macro_ap=0.3))
        write(
            src / "fit.json",
            dict(
                **rows[k],
                labels=labels,
                normalization=dict(mean=[float(x.mean())], std=[float(x.std())]),
            ),
        )
    record = dict(identity=identity, tasks={"thermal": dict(selected="cnn", experts=rows)})
    for lane in range(2):
        s.worker(bank, old, out, record, lane, float("inf"), False, torch.device("cpu"))
    s.summarize(bank, out, record, False)
    assert len(load(out / "weights.json")) == 3
    assert "router_delta" in load(out / "summary.json")["thermal"]
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        s.parents(bank, old, record)
