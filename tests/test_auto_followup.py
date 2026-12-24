import ast
import json
from pathlib import Path
from types import SimpleNamespace

import auto_followup as a
import pytest
import torch
from auto_e2e.predictor import Answer

from tools.release_gate import blockers, reviewed


def test_audit_requires_exact_membership():
    groups = {"train": ["a", "b"], "validation": ["c"], "test": ["d"]}
    counts = [2, 1, 1]
    assert a.match(groups, dict(groups, train=["b", "a"]), counts) == [
        [2, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]
    with pytest.raises(ValueError, match="Different split"):
        a.match(groups, dict(groups, validation=["d"], test=["c"]), counts)
    with pytest.raises(ValueError):
        a.match(groups, dict(groups, test=["a"]), counts)


@pytest.mark.parametrize("key", ["ms", "resisc45"])
def test_source_to_cache(tmp_path, monkeypatch, key):
    from safetensors.torch import save_file

    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    labels = ["a_b", "c"]
    out = tmp_path / "data"
    out.mkdir()
    data = tmp_path / "dg-v1/data"
    data.mkdir(parents=True)
    info = {
        "labels": labels,
        "files": {},
        "revision": a.RESISC,
        "manifests": ["sha"] * 3,
    }
    monkeypatch.setattr(a, "CLASSES", labels)
    monkeypatch.setattr(a, "LABELS", labels)
    monkeypatch.setitem(a.PUBLIC, "eurosat", ("x", (2, 2, 2), info["manifests"]))
    monkeypatch.setattr(a, "PARQUET", {s: (2, "sha") for s in a.SPLITS})
    monkeypatch.setattr(a, "cached", lambda folder, url, name, sha, end: folder / name)
    for i, s in enumerate(a.SPLITS):
        names = [f"a_b_{i}", f"c_{i}"]
        (out / (s + ".txt")).write_text("".join(n + ".jpg\n" for n in names))
        pq.write_table(
            pa.table({"image_id": names, "label": [0, 1]}), out / (s + ".parquet")
        )
        path = data / f"{key}_{s}.safetensors"
        save_file({"y": torch.tensor([0, 1])}, str(path))
        info["files"][s] = a.digest(path)
    assert a.audit(tmp_path, out, key, info, float("inf"))["counts"] == [2] * 3
    info["files"]["train"] = "bad"
    with pytest.raises(ValueError, match="Cache differs"):
        a.audit(tmp_path, out, key, info, float("inf"))


def test_routing():
    ms = torch.zeros(13, 64, 64, dtype=torch.int16)
    other = torch.zeros(6, 224, 224)
    base = SimpleNamespace(
        device="cpu",
        predict=lambda x: [Answer("base", v.shape[0]) for v in x],
        _family=lambda k, x, s: [Answer(k, 13) for _ in x],
    )
    assert [
        r.family for r in a.Extended(base).predict([ms, other, ms, ms.float()])
    ] == ["ms13", "base", "ms13", "base"]


@pytest.mark.parametrize("key", ["ms", "resisc45"])
def test_metrics_resume_and_lock(tmp_path, key):
    pytest.importorskip("geo_eval_harness.results")
    baseline = [Answer("test", "A"), Answer("test", "B")]
    model = SimpleNamespace(
        predict=lambda images: [Answer(None, None), Answer("wrong", "B")],
        known=lambda *args, **kwargs: baseline,
        base=SimpleNamespace(device="cpu", _family=lambda *args: baseline),
    )
    args = [key, torch.zeros(2, 1), torch.arange(2), ["A", "B"], tmp_path, float("inf")]
    result = a.panel(model, *args, "1")
    assert result["metrics"]["auto"]["accuracy"] == 0.5
    assert result["auto_losses_vs_family"] == 1
    assert result["metrics"]["single"]["accuracy"] == 1
    assert ("ms6" in result["metrics"]) == (key == "ms")
    assert a.panel(None, *args, "1") == result
    with pytest.raises(ValueError, match="Invalid resume"):
        a.panel(None, *args, "2")


def test_cpu_gpu_share_frozen_payload_and_driver():
    root = Path(__file__).resolve().parents[1]
    driver = (root / "experiments/auto_followup.py").read_text(encoding="utf8")
    payloads = []
    for name in ("auto01_public_test", "followup01_prepare", "followup01_queue"):
        nb = json.loads((root / f"notebooks/{name}.ipynb").read_text(encoding="utf8"))
        code = "".join(nb["cells"][-1]["source"])
        tree = ast.parse(code)
        payloads.append(
            next(
                ast.literal_eval(n.value)
                for n in tree.body
                if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) == "PAYLOAD"
            )
        )
        if name.startswith("followup"):
            assert driver in [
                n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
            ]
            assert "HL_PAUSE" in code and "LANE" in code and "CU_PER_HOUR" not in code
    assert len(set(payloads)) == 1


def test_independent_cpu_and_locked_gpu(tmp_path, monkeypatch):
    champs = tmp_path / "champions-v1"
    (champs / "data").mkdir(parents=True)
    folder = champs / "runs/champions01"
    folder.mkdir(parents=True)
    path = champs / "data/ready.json"
    info = {"labels": ["a"], "files": {"train": "train", "test": "test"}}
    a.write(path, {"inputs": dict.fromkeys(a.LANES, info)})
    a.write(folder / "identity.json", {"manifest": a.digest(path)})
    (tmp_path / "dg-v1/data").mkdir(parents=True)
    root = Path(__file__).resolve().parents[1]
    for stage in ("prepare", "queue"):
        nb = json.loads(
            (root / f"notebooks/followup01_{stage}.ipynb").read_text(encoding="utf8")
        )
        code = "".join(nb["cells"][-1]["source"])
        pre = code[
            code.index('print("Private Drive root:') : code.index("def run_logged")
        ]
        scope = {"root": tmp_path, "TRAIN": stage == "queue", "LANE": "both"}
        if stage == "queue":
            with pytest.raises(FileNotFoundError, match="plan.json"):
                exec(pre, scope)  # noqa: S102 - local generated notebook preflight only
        else:
            exec(pre, scope)  # noqa: S102 - local generated notebook preflight only
    monkeypatch.setattr(a, "audit", lambda *args: {})
    monkeypatch.setattr(a, "spectral", lambda *args: {})
    a.main("prepare", tmp_path, "source", "90", "driver", "both")
    base = tmp_path / "auto-v1/runs/auto01"
    assert not base.exists()
    base.mkdir()
    panel = {"labels": ["a"], **info["files"]}
    a.write(base / "plan.json", {"source": "source", "panels": {"resisc45": panel}})
    a.write(base / "locked.json", {"plan": a.digest(base / "plan.json")})
    for lane in a.LANES:
        ready = a.load(base.parent / "followup01" / lane / "ready.json")
        a.verify_candidate(tmp_path, lane, ready)
    with pytest.raises(ValueError, match="Different Auto01 data"):
        a.verify_candidate(tmp_path, "resisc45", dict(ready, train="changed"))
    a.write(base / "locked.json", {"plan": "bad"})
    with pytest.raises(ValueError, match="matching locked"):
        a.verify_candidate(tmp_path, "resisc45", ready)


def test_device_and_legacy_ready(tmp_path, monkeypatch):
    for device in (
        "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "NVIDIA L4",
        "NVIDIA A100-SXM4-40GB",
        "NVIDIA H100",
    ):
        a.preflight(device, "0.5.0")
    with pytest.raises(ValueError, match="got '0.4.0'"):
        a.preflight("NVIDIA L4", "0.4.0")
    with pytest.raises(ValueError, match="T4"):
        a.preflight("Tesla T4", "0.5.0")
    out = tmp_path / "auto-v1/runs/followup01/ms"
    out.mkdir(parents=True)
    old = {"source": "same", "driver": a.PREVIOUS_DRIVER}
    a.write(out / "ready.json", {"identity": old})
    ids = []
    monkeypatch.setattr(
        a, "evaluate", lambda root, out, key, ident, end: ids.append(ident)
    )
    for source in ["same", "different"]:
        a.main("evaluate", tmp_path, source, 10, "new", "ms")
    assert ids == [old, {"source": "different", "driver": "new"}]


def test_release_gate():
    assert list(blockers({}))
    assert not reviewed({"matched_rank": True})
    assert not reviewed({"matched_rank": 6})
    assert reviewed(
        {"gap_upper95": 0.05, "preregistered_margin": 0.06, "margin_reviewed": True}
    )
    result = {
        "mode": "auto",
        "package_sha256": "a" * 64,
        "official_unmodified": True,
        "comparable": True,
        "complete": True,
        "no_leakage": True,
        "protocol_url": "https://example.com/protocol",
        "comparison_url": "https://example.com/rank",
        "report_sha256": "b" * 64,
        "matched_rank": 4,
    }
    family = {
        "generalization": True,
        "low_resolution": True,
        "routing_review": True,
        "provenance": True,
        "required_benchmarks": ["test"],
        "results": {"test": result},
    }
    record = {
        "package_sha256": "a" * 64,
        "license_chain": True,
        "clean_install": True,
        "regression_suite": True,
        "model_card": True,
        "scope_review": True,
        "families": {"rgb": family},
    }
    assert not list(blockers(record))
    for name, value in [
        ("mode", "family"),
        ("package_sha256", "c" * 64),
        ("official_unmodified", False),
        ("matched_rank", 7),
    ]:
        orig = result[name]
        result[name] = value
        assert list(blockers(record))
        result[name] = orig
