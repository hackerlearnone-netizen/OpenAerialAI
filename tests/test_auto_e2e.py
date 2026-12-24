import ast
import base64
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import auto_e2e as a
import pytest
import torch
from auto_e2e.predictor import Answer, Auto, Gate

ROOT = Path(__file__).resolve().parents[1]


def test_gate_has_no_label_input():
    bank = torch.eye(4).unsqueeze(1).repeat(1, 7, 1)
    gate = Gate(lambda x: x, bank)
    assert gate(torch.eye(4)) == list(a.RGB)
    assert gate(torch.full((1, 4), float("nan"))) == [None]


def test_conditional_and_mixed():
    calls = []

    def first(x):
        return torch.tensor([[5.0, 0.0], [0.0, 0.0]])

    def second(x):
        calls.append(len(x))
        return torch.tensor([[0.0, 5.0]])

    def mask(x):
        return torch.ones(len(x), 2, 224, 224)

    def gate(x):
        assert x.shape == (3, 3, 224, 224)
        return ["aid", "aid", None]

    system = Auto(
        gate,
        {("aid", "a"): first, ("aid", "b"): second, ("burn", "burn"): mask},
        {
            "aid": {"order": ["a", "b"], "thresholds": [0.8]},
            "burn": {"order": ["burn"]},
        },
        {"aid": ["forest", "water"]},
        torch.device("cpu"),
    )
    rgb = torch.zeros(3, 64, 64, dtype=torch.uint8)
    items = [rgb, torch.zeros(6, 224, 224), rgb, None, rgb]
    results = system.predict(items)
    assert len(results) == 5 and calls == [1]
    assert results[0] == Answer("aid", "forest", ("a",), results[0].confidence)
    assert results[1].value.shape == (224, 224)
    assert results[2].value == "water" and results[2].calls == ("a", "b")
    assert results[3].family is results[4].family is None


def test_denominator_and_wrong_family():
    c = Counter()
    for r in (Answer("aid", "forest"), Answer(None, None), Answer("eurosat", "forest")):
        a.tally(c, "aid", "forest", r)
    report = a.result(c, "aid")
    assert report["score"] == 1 / 3
    assert report["coverage"] == 2 / 3
    assert report["route_accuracy"] == 1 / 3
    mask = torch.tensor([[0, 1, 255]])
    c = Counter()
    a.tally(c, "burn", mask, Answer("burn", torch.tensor([[0, 1, 1]])))
    a.tally(c, "burn", mask, Answer(None, None))
    assert a.result(c, "burn")["score"] == 0.5


def test_benchmark_with_real_routing_and_fixture_models(monkeypatch):
    labels = {k: ["a", "b"] for k in a.PANELS}
    policies = {
        k: {"order": ["solo"], "baseline": "solo", "thresholds": []} for k in labels
    }
    data = {
        k: (torch.zeros(1, 3, 64, 64, dtype=torch.uint8), torch.tensor([0]))
        for k in a.RGB
    }
    data["burn"] = (
        torch.zeros(1, 6, 224, 224),
        torch.arange(224 * 224).view(1, 224, 224) % 2,
    )
    experts = {
        (k, "solo"): lambda x: torch.tensor([[2.0, 0.0]]).repeat(len(x), 1)
        for k in a.RGB
    }
    experts["burn", "solo"] = lambda x: (
        torch.nn.functional.one_hot(data["burn"][1], 2).movedim(-1, 1).float()
    )
    system = Auto(
        lambda x: ["aid"] * len(x), experts, policies, labels, torch.device("cpu")
    )
    part = a.block(system, [(k, 0) for k in a.PANELS], data)
    with pytest.raises(ValueError):
        a.summarize([part])
    monkeypatch.setattr(a, "COUNT", dict.fromkeys(labels, 1))
    report = a.summarize([part])["panels"]
    assert report["burn"]["auto"]["score"] == 1
    assert report["aid"]["auto"]["score"] == 1
    assert report["eurosat"]["family"]["score"] == 1
    assert report["eurosat"]["auto_minus_family_pp"] == -100
    assert report["eurosat"]["paired"]["auto_vs_family_losses"] == 1


def test_notebooks():
    hashes = set()
    for stage in ("prepare", "queue"):
        cells = json.loads((ROOT / f"notebooks/auto01_{stage}.ipynb").read_bytes())[
            "cells"
        ]
        assert all(not c.get("outputs") for c in cells)
        code = "".join(cells[-1]["source"])
        compile(code, stage, "exec")
        assert '"-m", "auto_e2e"' in code and "check_rgb_inputs" not in code
        (payload,) = [
            n.value
            for n in ast.walk(ast.parse(code))
            if isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and n.value.startswith("UEsDB")
        ]
        raw = base64.b64decode(payload)
        sha = hashlib.sha256(raw).hexdigest()
        hashes.add(sha)
        assert sha in code
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert all(k.endswith(".py") for k in z.namelist())
            for path in (ROOT / "experiments/auto_e2e").glob("*.py"):
                assert z.read("auto_e2e/" + path.name).decode() == path.read_text(
                    encoding="utf8"
                )
    assert len(hashes) == 1
