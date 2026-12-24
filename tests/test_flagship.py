import ast
import base64
import hashlib
import json
import os
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import pytest
import torch
from flagship import data, official, published, runner
from torch import nn

from openaerialai.tracks.prepare import read
from tools.flagship_launch import launch_logged, run_logged


def test_burn_keeps_native_test_mask_and_ignores_nodata(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    archive = tmp_path / "burn.tortilla"
    archive.touch()
    rows = [
        dict(zip(("tortilla:id", "tortilla:data_split"), (part, part)))
        for part in data.SPLITS
    ]
    image = torch.zeros(6, 512, 512)
    mask = torch.zeros(1, 512, 512)
    mask[0, 0, 0] = 2
    mask[0, -1, -1] = 1
    spec = {"stac:geotransform": [0] * 6, "stac:crs": "fake", "data": image}
    monkeypatch.setattr(
        data,
        "index",
        lambda stream: (
            rows
            if stream.name == str(archive)
            else (
                spec,
                dict(spec, data=mask),
            )
        ),
    )
    monkeypatch.setattr(data, "chunk", lambda *_: archive.parent)
    monkeypatch.setattr(data, "raster", lambda _, item: item["data"])
    # Path objects have a name distinct from the open source file.
    monkeypatch.setitem(data.PANELS, "burn", ("prithvi_300", "full", (1, 1, 1)))
    info = data.stage_burn(archive, tmp_path, monotonic() + 5)
    x, y = read(tmp_path, "burn_test", info["files"]["test"])
    assert x.shape == (1, 6, 224, 224)
    assert y.shape == (1, 512, 512)
    assert y[0, 0, 0] == 255 and y[0, -1, -1] == 1


def test_checkpoint_and_prediction_use_same_fitted_weights(tmp_path, monkeypatch):
    torch.set_num_threads(1)

    class RGB(nn.Module):
        def forward(self, x):
            return x.float().mean((2, 3)) / 255

    def model(*_):
        return nn.Sequential(RGB(), nn.Linear(3, 2)).eval()

    x = torch.stack([torch.zeros(3, 64, 64), torch.full((3, 64, 64), 255)]).byte()
    y = torch.tensor([0, 1])
    accessed = []

    def split(*args):
        accessed.append(args[-1])
        return x, y

    monkeypatch.setattr(runner, "make_model", model)
    monkeypatch.setattr(runner, "split", split)
    info = {"labels": ["first", "second"], "base": "fixture"}
    deadline = monotonic() + 20
    bundle = runner.fit(
        tmp_path, "eurosat", info, "lora", 42, tmp_path, deadline, torch.device("cpu")
    )
    assert accessed == ["train", "validation"]
    assert bundle == runner.fit(
        tmp_path, "eurosat", info, "lora", 42, tmp_path, deadline, torch.device("cpu")
    )
    predict = runner.Predictor(
        tmp_path, dict(bundle, directory=tmp_path), "eurosat", "cpu", deadline
    )
    report, correct = runner.measure(predict, x, y, deadline, batch=1)
    assert report["samples"] == 2
    assert correct.shape == (2,)
    with pytest.raises(ValueError, match="uint8 RGB"):
        predict(x.float())
    (tmp_path / "best.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="fitted weights"):
        runner.Predictor(
            tmp_path, dict(bundle, directory=tmp_path), "eurosat", "cpu", deadline
        )


def test_paired_bootstrap_handles_accuracy_and_two_class_miou():
    assert runner.paired_delta(np.array([True, True]), np.array([False, False]))[
        "ci95"
    ] == [1, 1]
    good = np.array([[[20, 0], [0, 10]]] * 2)
    bad = np.array([[[0, 20], [10, 0]]] * 2)
    assert runner.paired_delta(good, bad)["ci95"] == [1, 1]


def test_official_rgb_recipe_matches_published_filter(tmp_path):
    cfg = official.rgb_config(
        tmp_path, tmp_path, tmp_path / "candidate.safetensors", "digest"
    )
    assert cfg["datasets"] == ["eurosat"]
    assert cfg["model"]["target"] == "flagship.torchgeo_model.FlagshipRGB"
    assert cfg["classification"]["methods"] == ["linear"]
    assert cfg["classification"]["linear"]["refit_train_val"]
    row = dict(published.RGB_PROTOCOL, metric_value="0.99")
    assert published.matches_rgb(row)
    assert not published.matches_rgb(dict(row, partition="spatial"))
    assert not published.matches_rgb(dict(row, normalization="model_native"))


def test_comparison_keeps_reference_identity_and_uses_percentage_points():
    reference = {
        "score": 0.90,
        "model": "fixture",
        "source": "https://example.com/table.csv",
    }
    result = published.compare(0.91, [reference])[0]
    assert result["difference_pp"] == pytest.approx(1.0)
    assert result["source"] == reference["source"]
    assert "difference_pp" not in reference


@pytest.mark.parametrize("kind", ["prepare", "queue"])
def test_flagship_embedded_launcher(kind, tmp_path, capsys):
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks" / f"flagship_{kind}.ipynb"
    code = "".join(json.loads(path.read_text(encoding="utf-8"))["cells"][-1]["source"])
    compile(code, str(path), "exec")
    ns = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(code.split("import base64", 1)[0]).body
        if isinstance(node, ast.Assign)
    }
    assert hashlib.sha256(base64.b64decode(ns["PAYLOAD"])).hexdigest() == ns["SOURCE"]
    helpers = (root / "tools/flagship_launch.py").read_text(encoding="utf-8")
    assert helpers in code
    stage = "evaluate" if kind == "queue" else "prepare"

    def launch(script):
        launch_logged(
            tmp_path,
            "torchgeo",
            stage,
            "fixture",
            lambda log: run_logged(
                [sys.executable, "-c", script],
                os.environ,
                tmp_path,
                tmp_path / "pause",
                log,
            ),
        )

    logs = tmp_path / "logs/torchgeo"
    if kind == "queue":
        identity = tmp_path / "runs/fixture/torchgeo/identity.json"
        identity.parent.mkdir(parents=True)
        identity.write_text("unchanged")
        (tmp_path / "torchgeo-eurosat-ready.json").write_text('{"version":"0.5.0"}')
        with pytest.raises(FileNotFoundError, match="ucmerced.flagship.json"):
            launch("raise AssertionError")
        assert "ucmerced.flagship.json" in next(logs.glob("*.log")).read_text()
        folder = data.data_folder(tmp_path, "ucmerced")
        folder.mkdir(parents=True)
        (folder / "ucmerced.flagship.json").write_text('{"counts":[1260,420,420]}')
        (tmp_path / "published-official.json").write_text("{}")
        for part in data.SPLITS:
            (folder / f"ucmerced_{part}.safetensors").write_bytes(b"x")
        base, _ = data.base_path(tmp_path, "large")
        base.parent.mkdir(parents=True)
        base.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="inner failure") as exc:
        launch(
            "print('early line', flush=True); print('line\\n'*60, flush=True); raise ValueError('inner failure')"
        )
    assert "early line" not in str(exc.value).splitlines()
    assert "ValueError: inner failure" in capsys.readouterr().out
    launch("raise SystemExit(75)")
    assert "Paused" in capsys.readouterr().out
    launch("print('success')")
    reports = [p.read_text() for p in logs.glob("*.log")]
    assert len(reports) == (4 if kind == "queue" else 3)
    assert any("early line" in r and "ValueError: inner failure" in r for r in reports)
    if kind == "queue":
        assert identity.read_text() == "unchanged"
