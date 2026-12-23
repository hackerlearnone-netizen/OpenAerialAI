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
import sensors7172 as v
from hl.checkpoint import Pause


def test_workers():
    keys = set()
    for stage in ("prepare", "queue"):
        nb = json.loads((ROOT / f"notebooks/sensors71_72_{stage}.ipynb").read_bytes())
        assert "TASKS = [71, 72]" in "".join(nb["cells"][1]["source"])
        code = "".join(nb["cells"][-1]["source"])
        args = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in ast.parse(code).body
            if isinstance(n, ast.Assign)
            and getattr(n.targets[0], "id", "") in ("PAYLOAD", "SOURCE", "WORKER")
        }
        assert (
            "sensors7172-v1" in code
            and "range(71,73)" in code
            and "from sensors7172 import prepare" in args["WORKER"]
        )
        compile(args["WORKER"], stage, "exec")
        raw = base64.b64decode(args["PAYLOAD"])
        assert args["SOURCE"] == hashlib.sha256(raw).hexdigest()
        keys.add(args["SOURCE"])
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            assert all(n.endswith(".py") for n in archive.namelist())
            assert (
                archive.read("sensors7172.py").decode()
                == (ROOT / "experiments/sensors7172.py").read_text()
            )
    assert len(keys) == 1


def metric(score, c=0.5, d=0.5):
    return {
        "score": score,
        "support": [10, 0],
        "domains": {"a": d},
        "per_class": [c, 0.0],
    }


def test_guard_before_rank():
    key, reasons = v.nominate(
        {
            "V17": metric(0.5),
            "strong": metric(0.95, 0.4, 0.99),
            "safe": metric(0.6),
            "regional": metric(0.9, 0.7, 0.3),
        }
    )
    assert (
        key == "safe"
        and reasons["strong"] == ["class:0"]
        and reasons["regional"] == ["domain:a"]
    )
    assert v.veto(metric(0.5), metric(0.5)) == ["overall"]
    with pytest.raises(ValueError):
        v.veto(metric(0.5), {**metric(0.6), "support": [1, 0]})


def test_no_second_chance(tmp_path, monkeypatch):
    bank = tmp_path / "a" / "b" / "data"
    bank.mkdir(parents=True)
    v.write(bank / "ready.json", {"splits": {"world": [3, 1, 0, 2]}})
    monkeypatch.setattr(v.base, "read", lambda *args: None)
    monkeypatch.setattr(v, "menu", lambda *args: ["V17", "a", "b"])
    seen = []

    def measure(*args):
        keys, ids = args[-2:]
        seen.append((keys, ids))
        return (
            {"V17": metric(0.5), "a": metric(0.8), "b": metric(0.7)}
            if len(keys) == 3
            else {"V17": metric(0.5), "a": metric(0.4)}
        )

    monkeypatch.setattr(v, "measure", measure)
    for _ in range(2):
        decision = v.choose(bank, tmp_path, {}, "cpu", float("inf"))["world"]
        assert decision["chosen"] == "V17" and decision["confirmation_veto"] == [
            "overall"
        ]
    assert seen == [(["V17", "a", "b"], [3, 0]), (["V17", "a"], [1, 2])]


def test_conditional_and_runtime(monkeypatch, tmp_path):
    x = torch.zeros(4, 110)
    x[2:, 8] = 1
    g = "forest"
    names = v.base.MENUS[g]
    reg = {
        "groups": {g: {"order": [names[0]], "cut": 0.5, "bins": [names[0], names[0]]}},
        "version": 18,
        "private": True,
        "choices": {g: "1:" + names[1]},
    }
    monkeypatch.setattr(v, "expert", lambda bank, n, reg, device: n)

    def logits(net, name, a):
        z = torch.zeros(len(a), v.base.CLASSES[g])
        z[:, int(name == names[1])] = 3
        return z

    monkeypatch.setattr(v.base, "logits", logits)
    v.write(tmp_path / "router-v18.json", reg)
    key = reg["choices"][g]
    data = (x, torch.tensor([0, 0, 1, 1]), ["a"] * 4)
    r = v.measure(tmp_path, g, data, reg, "cpu", float("inf"), ["V17", key])
    assert r["better"] == 2 and not r["worse"]
    choices, pred, _ = v.route(tmp_path, tmp_path, g, x, range(110))
    assert choices == [(names[0],)] * 2 + [(names[1],)] * 2 and pred.tolist() == [
        0,
        0,
        1,
        1,
    ]
    with pytest.raises(Pause):
        v.measure(tmp_path, g, data, reg, "cpu", 0, ["V17", key])


def test_public():
    def get(k):
        return json.loads((ROOT / "results" / (k + "_summary.json")).read_bytes())

    panels = get("sensors63_70")["70"]["panels"]
    assert len(panels) == 13 and all(
        v["V17"] == v["V16"] and v["better"] == v["worse"] == 0 for v in panels.values()
    )
    assert (
        get("atlas")["maps05"]["panels"]["test"]["audit"]["combined"][
            "frames_with_fewer_matches"
        ]
        == 24
    )
    for d in get("renew24_27").values():
        assert all(
            v["candidate"]["AP50"] > v["parent"]["AP50"] for v in d["training"].values()
        )


def test_retention():
    sys.path.insert(0, str(ROOT / "tools"))
    from audit_visarena import compare

    row = [[1, 0, 0, 8, 8], [1, 10, 10, 4, 4], [0, 20, 20, 50, 50]]
    a = [[1, 0.9, 0, 0, 8, 8]]
    b = [[1, 0.8, 10, 10, 4, 4], [1, 0.6, 10, 10, 4, 4], [1, 0.5, 20, 20, 5, 5]]
    r = compare(row, a, b, [1, 2])
    assert (
        r["small_lost"] == r["small_gained"] == r["fp_after"] == 1
        and not r["frames_with_fewer_matches"]
    )
    for prefix in ("kaggle_", ""):
        nb = json.loads((ROOT / f"notebooks/{prefix}visarena_audit.ipynb").read_bytes())
        compile("".join(nb["cells"][1]["source"]), "audit", "exec")
