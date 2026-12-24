import ast
import base64
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest
import rgb99 as r
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")
END = float("inf")


def test_table():
    with (ROOT / "results/flagship_rgb_comparison.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({v["name"] for v in rows}) == 104
    with (ROOT / "results/flagship_rgb01.csv").open() as f:
        (row,) = csv.DictReader(f)
    assert r.matches_rgb(row)
    assert rows[7]["name"] == row["name"]
    assert float(rows[7]["accuracy"]) == 5297 / 5400
    assert round(float(rows[0]["accuracy"]) * 5400) == 5324


def test_embedded_worker():
    hashes = set()
    for stage in ("prepare", "queue"):
        cells = json.loads(
            (ROOT / f"notebooks/flagship_rgb02_{stage}.ipynb").read_bytes()
        )["cells"]
        assert all(not c.get("outputs") for c in cells)
        code = "".join(cells[-1]["source"])
        compile(code, stage, "exec")
        assert '"-m", "rgb99", stage' in code
        (payload,) = [
            v.value
            for v in ast.walk(ast.parse(code))
            if isinstance(v, ast.Constant)
            and isinstance(v.value, str)
            and v.value.startswith("UEsDB")
        ]
        data = base64.b64decode(payload)
        sha = hashlib.sha256(data).hexdigest()
        hashes.add(sha)
        assert sha in code
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            assert all(k.endswith(".py") for k in z.namelist())
            for path in (ROOT / "experiments/rgb99").glob("*.py"):
                assert z.read("rgb99/" + path.name) == path.read_bytes()
    assert len(hashes) == 1


def test_cpu_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "SIZES", {"train": 2})
    data = [{"image": torch.ones(3, 64, 64), "label": 0}] * 2
    assets = r.stage_split(tmp_path, "train", data, END)
    assert r.stage_split(tmp_path, "train", [None] * 2, END) == assets
    with pytest.raises(ValueError):
        r.stage_split(tmp_path, "test", data, END)


def test_pause_and_resume(tmp_path, monkeypatch):
    def tiny(*args):
        return nn.Sequential(
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 4)),
            nn.Linear(4, 2),
        )

    x, y = torch.rand(16, 3, 12, 12), torch.arange(16) % 2
    monkeypatch.setattr(r, "split", lambda *args: (x, y))
    monkeypatch.setattr(r, "make_model", tiny)
    monkeypatch.setattr(r, "EPOCHS", 2)
    path = r.parent(tmp_path)
    path.parent.mkdir(parents=True)
    r.save(path, r.trainable(tiny()))

    def pause(end):
        raise r.Pause

    args = tmp_path, tmp_path, {"labels": [0, 1]}, END, CPU
    with monkeypatch.context() as m:
        m.setattr(r, "check", pause)
        with pytest.raises(r.Pause):
            r.continued(*args)
    work = tmp_path / "continuation"
    assert torch.load(work / "resume.pt", weights_only=True)["offset"] == 16
    best = r.continued(*args)
    assert best.exists() and len(list(work.glob("epoch*.safetensors"))) == 2
    assert r.continued(*args) == best
    best.write_bytes(b"broken")
    with pytest.raises(ValueError):
        r.continued(*args)


def test_cache(tmp_path):
    calls = []

    def extract(*args, **kwargs):
        calls.append(1)
        return torch.eye(2).numpy(), torch.arange(2).numpy()

    cached = r.cached_embeddings(extract, tmp_path, END)
    for _ in range(2):
        x, y = cached(None, None, CPU, verbose=False, split="train")
        assert x.shape == (2, 2) and y.tolist() == [0, 1]
    assert len(calls) == 1


def test_probe(tmp_path, monkeypatch):
    lr = pytest.importorskip("geo_eval_harness.linear").LogisticRegression
    monkeypatch.setattr(r, "SIZES", {"train": 9, "val": 9})
    monkeypatch.setattr(r, "CS", (1.0,))
    x, y = torch.eye(3).repeat(3, 1), torch.arange(9) % 3
    assets = ["train-0.safetensors", "val-0.safetensors"]
    for name in assets:
        r.save(
            tmp_path / name, {"cls": x, "mean": x.clone(), "middle": x.clone(), "y": y}
        )
    results = r.screen(tmp_path, assets, "candidate", END, CPU)
    assert len(results) == 3
    choice = r.lock(tmp_path, results, {"candidate": tmp_path / assets[0]})
    assert choice["validation"]["validation_correct"] == 9
    fit = r.record_fit(lr.fit, tmp_path, END)
    fit(lr(C=1.0, device=CPU), x, y)
    assert (tmp_path / "c-1.safetensors").exists()
