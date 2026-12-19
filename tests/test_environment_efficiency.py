"""Offline v0.15 checks. No network, real data, training or accelerator."""
import ast
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from openaerialai import environment_efficiency as study
from openaerialai.environment_calibration_math import select_temperature

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_source_and_blank_gate():
    nb = json.loads((ROOT / "notebooks/colab_efficiency_v015.ipynb").read_text(encoding="utf-8"))
    settings, code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    env = {}
    exec(settings, env)
    with pytest.raises(PermissionError):
        exec(code, env)
    tree = ast.parse(code)
    manifest = next(ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign) and node.targets[0].id == "SOURCE_HASHES")
    for name, digest in manifest.items():
        assert sha256((ROOT / name).read_text(encoding="utf-8").encode()).hexdigest() == digest
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "import json, sys" in node.value:
            compile(node.value, "notebook-child", "exec")


def test_gate_before_io():
    with pytest.raises(PermissionError):
        study.run_efficiency(approval="", units_per_hour=1, output_root="missing")
    for rate in (0, True, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            study.run_efficiency(approval=study.APPROVAL, units_per_hour=rate, output_root="missing")


def test_grid_and_routed_predictions():
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[0.1, 0., 0.]]).repeat(120, 1)
    y = torch.zeros(120, dtype=torch.long)
    assert select_temperature(logits, y, torch, spatial=True)[0] == 0.5
    assert select_temperature(logits, y, torch, spatial=True, extended=True)[0] == 0.1
    x = torch.zeros((540, 3, 16, 16), dtype=torch.uint8)
    module = SimpleNamespace(_encode_fixed_split=lambda enc, x, *a, **kw: torch.eye(3)[enc].repeat(len(x), 1))
    models = {n: (module, i, None) for i, n in enumerate(study.NAMES)}
    heads = {n: torch.nn.Identity() for n in models}
    temps = dict.fromkeys(models, 1.)
    gates = {k: (lambda x: torch.eye(3).repeat(180, 1), 0., 1., 1, []) for k in (1, 2)}
    for method in study.METHODS:
        scores, counts = study._predict(method, models, heads, temps, gates, x, x, torch, "cpu", float("inf"))
        k = len(study.FIXED[method]) if method in study.FIXED else int(method[-1])
        assert sum(counts.values()) == 540*k
        assert torch.allclose(scores.exp().sum(1), torch.ones(540))
        if method == "top2":
            assert list(counts.values()) == [360]*3
            assert scores[:3].argmin(1).tolist() == [2, 1, 0]


def test_paired_reader_skips_old_test(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    image = pytest.importorskip("PIL.Image")
    monkeypatch.setattr(study.cfg, "PER_CLASS", {n: 1 for n in study.cfg.PER_CLASS})
    archive = tmp_path / "toy.zip"
    regions = {region: set() for region in study.cfg.REGION_PARTITIONS}
    with ZipFile(archive, "w") as z:
        for i, label in enumerate(study.data.LABELS):
            for j, region in enumerate(["train"] + ["val"]*4 + ["test"]*2):
                name = f"{label}_{j}.jpg"
                regions[region].add(name)
                buf = BytesIO()
                image.new("RGB", (64, 64), (i*70+j*8,)*3).save(buf, "JPEG")
                z.writestr(label + "/" + name, buf.getvalue())
    args = archive, regions, torch, image, float("inf")
    old = study.read_spatial_partitions(*args)
    excluded = {study._coarse_identity(x) for x in old["test"][0]}
    paired = study.read_spatial_partitions(*args, previous_test=excluded)
    assert all(study._coarse_identity(x) not in excluded for x in paired[16]["test"][0])
    for n, (x, y) in paired[16].items():
        native, labels = paired[64][n]
        assert torch.equal(y, labels) and torch.equal(x, native[:, :, ::4, ::4])
        if n != "test":
            assert torch.equal(x, old[n][0])



def test_report_with_stubbed_models_and_cuda(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    plan = SimpleNamespace(MODEL_ID="toy", MODEL_SHA256="toy", FEATURE_SIZE=3, HEAD_LR=0.01)
    module = SimpleNamespace(_encode_fixed_split=lambda enc, x, *a, **kw: x[:, :, 0, 0].float())
    experts = [(n, module, plan, None) for n in study.NAMES]
    monkeypatch.setattr(study, "_prepare_spatial",
                        lambda **kw: (None, None, {}, experts, torch, None, {}, "stub", "cpu"))
    monkeypatch.setattr(study, "_encoder", lambda *a: None)
    monkeypatch.setattr(study, "_coarse_split_sha256",
                        lambda *a: "3bf679ab5c0ac3d3a7ecc63fb6d5e4ce588a54a80ea1d8705ac071a75e3c36b0")
    paired = {size: {} for size in (16, 64)}
    for n, count in study.cfg.PER_CLASS.items():
        labels = torch.arange(3).repeat_interleave(count)
        for size in paired:
            x = torch.eye(3, dtype=torch.uint8)[labels, :, None, None].expand(-1, -1, size, size)
            paired[size][n] = x, labels
    monkeypatch.setattr(study, "read_spatial_partitions",
                        lambda *a, **kw: paired if kw else paired[16])
    monkeypatch.setattr(study, "fit_fixed_head", lambda **kw: (
        torch.nn.Identity(), 1, [{"validation": {"cross_entropy": 1/kw["plan"].HEAD_EPOCHS}}]))
    monkeypatch.setattr(study, "fit_gate", lambda *a, **kw: (lambda x: x[:, :3], 0., 1., 1, []))
    for fn in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, fn, lambda *a: 10)
    folder = study.run_efficiency(approval=study.APPROVAL, units_per_hour=3, output_root=tmp_path)
    report = json.loads((folder / "report.json").read_text())
    assert set(report["native_vs_coarse"]) == set(study.METHODS)
    for result in report["resolutions"].values():
        assert result["heads"]["dinov2"]["selected_cap"] == 32
        assert len(result["top2_vs_pairs"]) == 3
        assert result["methods"]["triple"]["accuracy"] == 1
        for row in result["methods"].values():
            assert len(row["seconds"]) == 5
            assert row["estimated_units_per_1000"] == pytest.approx(3*1000/3600/row["samples_per_second"])
