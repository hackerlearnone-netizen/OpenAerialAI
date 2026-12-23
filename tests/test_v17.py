import ast
import base64
import hashlib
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
import renew2427 as r
import sensors6370 as s
from hl.checkpoint import Pause
from hl.data import write

END = float("inf")
CPU = torch.device("cpu")


@pytest.mark.parametrize("name", ["kaggle_renew2427", "sensors63_70"])
def test_bundle(name):
    keys = set()
    for stage in ("prepare", "queue"):
        nb = json.loads((ROOT / f"notebooks/{name}_{stage}.ipynb").read_bytes())
        assert not any(c.get("outputs") for c in nb["cells"])
        code = "".join(nb["cells"][-1]["source"])
        compile(code, "queue", "exec")
        a = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in ast.parse(code).body
            if isinstance(n, ast.Assign)
            and getattr(n.targets[0], "id", "")
            in ("WORKER", "SOURCE", "RUNNER", "VERSION", "PAYLOAD", "MODE")
        }
        raw = base64.b64decode(a["PAYLOAD"], validate=True)
        if "RUNNER" in a:
            script = a["RUNNER"]
            extra = (script + a["VERSION"]).encode()
            assert a["MODE"] == stage
            key = "renew2427.py"
        else:
            script = a["WORKER"]
            extra = b""
            key = "sensors6370/__init__.py"
            assert (
                "from sensors6370 import trial" in script and "sensors6370-v1" in code
            )
            assert "round_goals" not in script
            assert "range(63,71)" in code
        compile(script, "worker", "exec")
        assert hashlib.sha256(raw + extra).hexdigest() == a["SOURCE"]
        keys.add(a["SOURCE"])
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert z.read(key).decode() == (ROOT / "experiments" / key).read_text()
            assert all(k.endswith(".py") for k in z.namelist())
    assert len(keys) == 1


def test_results():
    root = ROOT / "results"
    d = json.loads((root / "sensors55_62_summary.json").read_bytes())["62"]
    pairs = [
        (v["scores"]["V15"]["score"], v["scores"]["V16"]["score"]) for v in d.values()
    ]
    assert (
        len(d) == 13
        and sum(a < b for a, b in pairs) == 6
        and sum(a > b for a, b in pairs) == 4
    )
    renew = json.loads((root / "renew18_19_summary.json").read_bytes())
    for item in renew.values():
        assert item["decision"] == "hold"
        for v in item["scales"].values():
            for label, change in v["changes"].items():
                for k in ("hits", "clean"):
                    assert (
                        v["parent"]["classes"][label][k]
                        + change[k]["gained"]
                        - change[k]["lost"]
                        == v["candidate"]["classes"][label][k]
                    )


def test_selection():
    def row(score, minor=0.45):
        return {
            "score": score,
            "per_class": [minor, score],
            "support": [10, 11],
            "domains": {"a": score},
        }

    d = {"V16": row(0.4), "n": row(0.5)}
    assert s.select(d, d) == "n"
    assert s.select(d, {**d, "n": row(0.7, 0.1)}) == "V16"
    assert s.select(d, {**d, "n": row(0.39)}) == "V16"
    assert s.context("change", True) == "flood"
    assert s.context("change", False) == "change"


def test_policy():
    good = {"boxes": [[0.0, 0.0, 6.0, 6.0]], "labels": [1], "scores": [0.9]}
    empty = {"boxes": [], "labels": [], "scores": []}
    gt = {"boxes": [[1, 0.0, 0.0, 6.0, 6.0]]}
    bank = {1: ([gt, gt], [good, empty], [empty, good], [2.0, 0.2])}
    policy = r.choose(bank, [1.0], ["person"])
    assert policy["cut"] == 1.0
    assert r.views(bank[1][1], bank[1][2], bank[1][3], 1.0) == [good, good]
    assert r.combine(good, good, ["both"]) == good
    assert r.bad_frame(gt, empty, 1) and not r.bad_frame(gt, good, 1)
    assert r.sharpness(torch.zeros(2, 3, 8, 8)) == [0.0, 0.0]


def test_panel(monkeypatch):
    g = "hyper"
    x = torch.rand(8, 64)
    y = torch.arange(8) % 4
    reg = {
        "groups": {
            g: {"cut": 0.0, "bins": ["50-control"] * 2, "order": ["50-control"]}
        },
        "sha": {},
        "v15": {g: ["50-control"]},
    }
    net = torch.nn.Linear(64, 4)
    monkeypatch.setattr(s, "expert", lambda *a: net)
    data = x, y, ["site"] * 8
    rows = s.panel(None, None, g, data, reg, CPU, END, indices=list(range(8)))
    assert "68-shape" in rows
    report = s.panel(None, None, g, data, reg, CPU, END, action="68-shape")
    assert not report["worse"] and sum(report["routes"].values()) == 8


def test_resume(tmp_path, monkeypatch):
    bank = tmp_path / "sensors6370-v1" / "run" / "data"
    bank.mkdir(parents=True)
    prev = s.previous(bank)
    (prev / "runs").mkdir(parents=True)
    write(prev / "runs/router-v16.json", {"sha": {"50-control": "mock"}})
    x = torch.rand(16, 64)
    y = torch.arange(16) % 4
    monkeypatch.setattr(s, "read", lambda *args: (x, y, ["test"] * 16))
    monkeypatch.setattr(s, "expert", lambda *args: torch.nn.Linear(64, 4))
    out = tmp_path / "out"
    out.mkdir()
    old = s.assess

    def stop(*args):
        raise Pause()

    monkeypatch.setattr(s, "assess", stop)
    with pytest.raises(Pause):
        s.train(bank, out, "68-shape", CPU, END)
    assert (out / "68-shape/resume.pt").exists()
    monkeypatch.setattr(s, "assess", old)
    _, files = s.train(bank, out, "68-shape", CPU, END)
    assert len(files) == 11


@pytest.mark.parametrize("task", ["person26", "tiny27"])
def test_kaggle_lane(task, tmp_path, monkeypatch):
    from safetensors.torch import save_file

    class Detector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.param = torch.nn.Parameter(torch.tensor(0.1))

        def forward(self, x, t=None):
            if t is not None:
                return {"loss": self.param.square()}
            return [
                {
                    "boxes": torch.tensor([[1.0, 1.0, 5.0, 5.0]]),
                    "scores": torch.tensor([0.8]),
                    "labels": torch.tensor([0]),
                }
                for _ in x
            ]

    domain, _, old, new, _, _ = r.TASKS[task]
    monkeypatch.setattr(r, "architecture", lambda base: Detector())
    paths = {}
    for name in (old, new):
        p = tmp_path / (name + ".safetensors")
        save_file(torch.nn.ModuleDict({domain: Detector()}).state_dict(), str(p))
        paths[name] = p
    monkeypatch.setattr(r, "inputs", lambda task: (tmp_path, paths))
    monkeypatch.setattr(r.e2e, "unique", lambda *args: tmp_path)

    count = len(r.renew.LABELS[domain])
    data = (
        torch.zeros(count, 3, 12, 12, dtype=torch.uint8),
        [{"boxes": [[j + 1, 1, 1, 5, 5]]} for j in range(count)],
    )
    monkeypatch.setattr(r.renew, "read", lambda *a: data)
    write(tmp_path / (task + ".json"), {"positives": [count - 1], "cuts": [1.0]})
    r.worker(task, tmp_path, END, CPU)
    assert len(r.renew.verify(tmp_path / task)[1]) == 5
    from hl.data import load

    assert len(load(tmp_path / task / "routing.json")["tests"]) == 6
