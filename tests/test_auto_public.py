import ast
import json
from pathlib import Path
from types import SimpleNamespace

import auto_public as a
import pytest
import torch
from auto_e2e.predictor import Answer


def test_direct_no_family_hint_or_known_fallback():
    model = SimpleNamespace(
        predict=lambda images: [
            Answer("wrong", "forest"),
            Answer(None, None),
            Answer("other", "other"),
        ]
    )
    assert a.direct(model, [1, 2, 3], ["field", "forest"]) == [1, -1, -1]


def test_official_metric_and_resume(tmp_path, monkeypatch):
    pytest.importorskip("geo_eval_harness.results")
    monkeypatch.setitem(a.COUNT, "eurosat", 4)
    model = SimpleNamespace(
        predict=lambda images: [
            Answer(None, None) if i == 0 else Answer("eurosat", str(i % 2))
            for i in images
        ]
    )
    args = (
        model,
        "eurosat",
        list(range(4)),
        torch.arange(4) % 2,
        ["0", "1"],
        tmp_path,
        float("inf"),
    )
    row = a.classification(*args)
    assert row["accuracy"] == 0.75
    model.predict = None
    assert a.classification(*args) == row


@pytest.mark.parametrize("key", a.RGB)
def test_split_checks(key):
    pytest.importorskip("geo_eval_harness")
    panel = {"test": "abc", "labels": ["a"]}
    info = {"labels": ["a"], "files": {"test": "abc"}}
    if key == "aid":
        info["source"] = a.SOURCES["aid"][1]
    else:
        info["manifests"] = list(a.PUBLIC[key][2])
    assert len(a.split_identity(key, info, panel)) == 64
    info["files"]["test"] = "different"
    with pytest.raises(ValueError):
        a.split_identity(key, info, panel)


def test_exact_same_model_and_no_training():
    root = Path(__file__).resolve().parents[1]

    def code(name):
        nb = json.loads((root / "notebooks" / name).read_bytes())
        return "".join(nb["cells"][-1]["source"])

    public = code("auto01_public_test.ipynb")

    def payload(text):
        return next(
            n.value
            for n in ast.walk(ast.parse(text))
            if isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and n.value.startswith("UEsDB")
        )

    assert payload(public) == payload(code("auto01_queue.ipynb"))
    assert "CU_PER_HOUR" not in public
    assert (root / "experiments/auto_public.py").read_text(encoding="utf8") in [
        n.value for n in ast.walk(ast.parse(public)) if isinstance(n, ast.Constant)
    ]
    assert not any(
        isinstance(n, ast.Attribute) and n.attr in {"known", "fit", "train", "backward"}
        for n in ast.walk(ast.parse(Path(a.__file__).read_text()))
    )
