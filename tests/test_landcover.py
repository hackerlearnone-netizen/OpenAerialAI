"""No downloads, accelerator or trained models required."""
import ast
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import runpy

import pytest

from openaerialai import landcover_suite as suite, landcover_data as data

ROOT = Path(__file__).resolve().parents[1]


def test_pasture_capacity(monkeypatch):
    regions = {region: {f"{label}_{i}.jpg" for label in data.LABELS for i in range(n)}
               for region, n in (("train", 975), ("val", 118), ("test", 115))}
    assert sum(data.COUNTS[k] for k in data.REGIONS["val"]) == 104
    assert data.COUNTS["test"] == 90
    data.check_capacity(regions)
    monkeypatch.setattr(data, "COUNTS", dict(data.COUNTS, validation=50, calibration=40, policy=40))
    with pytest.raises(ValueError, match="val/Pasture: need 130, manifest has 118"):
        data.check_capacity({**regions, "val": regions["val"] | {
            f"{label}_{i}.jpg" for label in data.LABELS if label != "Pasture" for i in range(118, 330)}})


def test_snapshot_and_authorization():
    nb = json.loads((ROOT / "notebooks/colab_landcover.ipynb").read_text(encoding="utf-8"))
    settings, code = ["".join(c["source"]) for c in nb["cells"][1:]]
    env = {}
    exec(settings, env)
    assert code.index("task([python, \"-c\", preflight") < code.index("    fetch_fixed(\"https://huggingface.co/facebook")
    assert code.index("task([python, \"-c\", preflight") < code.index("    if \"external\" in stages:")
    compile(code.split('preflight = """')[1].split('"""')[0], "preflight", "exec")
    with pytest.raises(PermissionError):
        exec(code, env)
    assignments = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse(code).body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id in ("PAYLOAD", "SOURCE_HASHES")}
    with ZipFile(BytesIO(b64decode(assignments["PAYLOAD"]))) as z:
        assert sorted(z.namelist()) == sorted(assignments["SOURCE_HASHES"])
        for path in z.namelist():
            assert sha256(z.read(path)).hexdigest() == assignments["SOURCE_HASHES"][path]
            assert z.read(path) == (ROOT / path).read_text(encoding="utf-8").encode()
    assert set(env["groups"]["all"]) == set(suite.STAGES)
    for stages in env["groups"].values():
        tag = "+".join(stages)
        suite.validate(stages, "APPROVE_LANDCOVER_"+tag, "REVIEWED_SOURCES_WEIGHTS_TERMS_AND_UNITS_"+tag, "test", 1)
    with pytest.raises(PermissionError):
        suite.validate(["external"], "APPROVE_LANDCOVER_rgb", "", "test", 1)
    with pytest.raises(ValueError):
        suite.validate(["rgb"]*2, "", "", "", 1)


def test_real_conditional_subset_and_policy():
    torch = pytest.importorskip("torch")
    a = torch.tensor([[.95, .05], [.55, .45]])
    b = torch.tensor([[.6, .4], [.05, .95]])
    t, curve = suite._policy(a, b, torch.tensor([0, 1]))
    assert t == .6 and curve[0]["correct"] == 1
    calls = []
    def infer(name, x):
        calls.append((name, x.tolist()))
        return (a if name == "terra" else b)[x]
    p, counts = suite._predict("cascade", torch.arange(2), infer, t)
    assert calls == [("terra", [0, 1]), ("mobile", [1])]
    assert counts["mobile"] == 1 and p.argmax(1).tolist() == [0, 1]
    assert suite._paired(p, a, torch.tensor([0, 1]))["candidate_only"] == 1


def test_toy_partitions_and_bands(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    Image = pytest.importorskip("PIL.Image")
    monkeypatch.setattr(data, "COUNTS", dict.fromkeys(data.COUNTS, 1))
    regions = {r: set() for r in data.REGIONS}
    with ZipFile(tmp_path / "rgb.zip", "w") as z:
        for idx, label in enumerate(data.LABELS):
            for j, part in enumerate(["train", "val", "val", "val", "test"]):
                name = f"{label}_{j}.jpg"
                regions[part].add(name)
                buf = BytesIO()
                Image.new("RGB", (64, 64), (idx*20+j*2,)*3).save(buf, "JPEG")
                z.writestr(label+"/"+name, buf.getvalue())
    splits, names, seen = data.read_rgb(tmp_path / "rgb.zip", regions, torch, Image, float("inf"))
    assert len(seen) == 50
    assert set(names["test"]) == regions["test"]
    assert splits["policy"][1].tolist() == list(range(10))
    features = data._summaries(torch.arange(13.).view(-1, 1, 1).expand(-1, 64, 64), torch)
    assert features.shape == (13, 10) and features[:, 0].tolist() == list(range(13))


def test_all_stages_and_report_merge(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("PIL.Image")
    monkeypatch.setattr(suite, "_archive_identity", lambda *a: None)
    monkeypatch.setattr(suite, "read_spatial_manifests", lambda *a: ({}, {}))
    monkeypatch.setattr(suite, "require_terra_runtime", lambda: {})
    monkeypatch.setattr(suite, "_encoder", lambda *a: None)
    device = torch.device("cpu")
    monkeypatch.setattr(torch, "device", lambda *a: device)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "L4")
    for fn in ("reset_peak_memory_stats", "synchronize", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, fn, lambda *a: 10)
    model = SimpleNamespace(_weight_identity=lambda *a: None,
                            _encode_fixed_split=lambda enc, x, *a, **kw: x.float())
    monkeypatch.setattr(suite, "EXPERTS", dict.fromkeys(suite.EXPERTS, model))
    def split(n):
        y = torch.arange(n) % 10
        return torch.eye(10)[y], y
    fake = {k: split(v*10) for k, v in data.COUNTS.items()}
    monkeypatch.setattr(data, "read_rgb", lambda *a: (fake, {}, set()))
    monkeypatch.setattr(data, "external_test", lambda *a: split(200))
    monkeypatch.setattr(data, "spectral_features", lambda *a: {
        k: torch.zeros((len(y), 13, 10)) for k, (_, y) in fake.items()})
    monkeypatch.setattr(suite, "_fit", lambda *a: (lambda x: x[:, :10], 1., {}))
    monkeypatch.setattr("importlib.metadata.version", lambda *a: "stub")
    tag = "+".join(suite.STAGES)
    suite.run(work=tmp_path, stages=suite.STAGES, approval="APPROVE_LANDCOVER_"+tag,
              review="REVIEWED_SOURCES_WEIGHTS_TERMS_AND_UNITS_"+tag, reference="test", rate=2)
    paths = []
    for stage in suite.STAGES:
        paths.append(tmp_path / (stage+".zip"))
        with ZipFile(paths[-1], "w") as z:
            z.write(tmp_path / "reports" / (stage+".json"), stage+".json")
    merge = runpy.run_path(str(ROOT/"tools/merge_landcover.py"))["combine"]
    assert merge(paths)["missing"] == []
    assert len(merge(paths[:1])["missing"]) == 3
    with pytest.raises(ValueError):
        merge(paths*2)
