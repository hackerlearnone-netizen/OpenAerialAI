import ast
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest
import sensors76 as s
import torch
from auto02 import fit, route, verify
from auto02.__main__ import choose, cohort, counts, low
from auto_e2e.predictor import RGB, Answer
from hl.checkpoint import Pause

from openaerialai.tracks.prepare import _save, digest

ROOT = Path(__file__).resolve().parents[1]


def test_auto02_real_shape_save_and_resume(tmp_path):
    from types import SimpleNamespace

    from auto02.__main__ import LEGACY_CPU, calibrate, verify_preparation
    from auto_e2e.predictor import Gate
    from safetensors.torch import load_file

    bank = torch.randn(4, 256, 1024, generator=torch.Generator().manual_seed(137))
    system = SimpleNamespace(
        gate=Gate(lambda x: bank[0, : len(x)], bank), device=torch.device("cpu")
    )
    ready = {"locked": "original", "runtime": LEGACY_CPU, "validation": {}}
    verify_preparation(ready, "patched", "original")
    with pytest.raises(ValueError):
        verify_preparation(ready, "patched", "changed")
    with pytest.raises(ValueError):
        verify_preparation(dict(ready, runtime="other"), "patched", "original")
    for key in RGB:
        ready["validation"][key] = _save(
            tmp_path,
            "validation-" + key,
            torch.zeros(2, 3, 64, 64, dtype=torch.uint8),
            torch.arange(2),
        )
    calibrate(system, tmp_path, ready, float("inf"))
    saved = load_file(str(tmp_path / "ridge.safetensors"))
    expected = fit(system.gate.bank)
    for key, value in expected.items():
        assert value.is_contiguous() and torch.equal(saved[key], value)
    before = digest(tmp_path / "policy.json")
    calibrate(system, tmp_path, ready, float("inf"))
    assert digest(tmp_path / "policy.json") == before


def test_gate_and_containment():
    bank = torch.eye(4).unsqueeze(1).expand(-1, 8, -1)
    assert route(torch.eye(4), fit(bank)) == list(RGB)
    with pytest.raises(ValueError):
        fit(bank * float("nan"))
    rows = {
        f"{k}/{v}": {"ridge": 8, "original": 8} for k in RGB for v in ("native", "half")
    }
    assert choose(rows) == "original"
    rows["aid/native"]["ridge"] = 10
    assert choose(rows) == "ridge"
    rows["eurosat/half"]["ridge"] = 7
    assert choose(rows) == "original"
    with pytest.raises(ValueError):
        choose({})


def test_generalization():
    assert low(torch.zeros(2, 3, 64, 64, dtype=torch.uint8)).shape == (2, 3, 32, 32)
    assert cohort(["a", "b"], ["b", "c"]) == [1]
    with pytest.raises(ValueError):
        cohort(["a", "a"], ["a"])
    missed, wrong, correct = (
        Answer(None, None),
        Answer("aid", "forest"),
        Answer("eurosat", "forest"),
    )
    row = counts(
        "eurosat",
        ["forest"],
        [0, 0, 0],
        [correct, missed, wrong],
        [missed, correct, wrong],
    )
    assert (
        row["gained"]
        == row["lost"]
        == row["new_abstained"]
        == row["new_wrong_family"]
        == 1
    )
    assert row["new_correct"] == 2 and row["new_strict_correct"] == 1


def test_private_manifest(tmp_path):
    file = tmp_path / "model"
    file.write_bytes(b"fixture")
    manifest = tmp_path / "manifest.json"
    s.write(
        manifest,
        {"format": "OpenAerialAI-private-rc1", "files": {"model": digest(file)}},
    )
    sha = digest(manifest)
    verify(tmp_path, sha)
    file.write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify(tmp_path, sha)
    with pytest.raises(ValueError):
        verify(tmp_path, "bad")


def test_sensors_coverage():
    assert len(set(s.jobs(0) + s.jobs(1))) == 18
    record = json.loads((ROOT / "results/sensors04_summary.json").read_bytes())
    for lane in range(2):
        assert len(s.jobs(lane)) == 9
        for job in s.jobs(lane):
            assert s.parent(*job) in record["weights"]
    x = torch.ones(2, 1, 46)
    assert (s.degrade("temporal", x) == 0).sum() == 12
    assert torch.all(x == 1)


def test_fixed_head_transfer(tmp_path):
    from types import SimpleNamespace

    from auto02.__main__ import transfer

    system = SimpleNamespace(
        labels={
            "aid": ["forest", "sea ice", "other"],
            "resisc45": ["forest", "sea_ice", "stadium"],
        },
        known=lambda k, images: [Answer(k, "forest"), Answer(k, "stadium")],
    )
    args = (
        "aid",
        torch.zeros(3, 3, 32, 32),
        torch.arange(3),
        tmp_path,
        "policy",
        float("inf"),
    )
    result = transfer(system, *args)
    assert result["n"] == 2 and result["accuracy"] == 0.5
    system.known = None
    assert transfer(system, *args) == result


def test_private_api(tmp_path):
    from types import SimpleNamespace

    from auto02 import OpenAerialAI
    from PIL import Image

    model = OpenAerialAI(
        SimpleNamespace(predict=lambda images: [x.shape for x in images])
    )
    file = tmp_path / "image.png"
    Image.new("RGB", (50, 40)).save(file)
    assert model.predict(file) == (3, 40, 50)
    Image.new("L", (50, 40)).save(file)
    with pytest.raises(ValueError):
        model.predict(file)


def test_export_allowlist(tmp_path, monkeypatch):
    import auto02
    import auto02.bundle as b

    base = tmp_path / auto02.BASE
    base.mkdir(parents=True)
    out = tmp_path / auto02.RUN
    out.mkdir()
    archive = tmp_path / "runtime.zip"
    archive.write_bytes(b"test")
    secret = tmp_path / "secret.jpg"
    secret.write_bytes(b"private")
    (base / "neighbors.safetensors").write_bytes(b"neighbors")
    s.write(base / "gate.json", {"sha": digest(base / "neighbors.safetensors")})
    s.write(base / "plan.json", {"source": auto02.SOURCE, "panels": {}})
    s.write(
        base / "locked.json",
        {"plan": digest(base / "plan.json"), "gate": digest(base / "gate.json")},
    )
    (out / "ridge.safetensors").write_bytes(b"gate")
    s.write(
        out / "policy.json",
        {
            "locked": digest(base / "locked.json"),
            "sha256": digest(out / "ridge.safetensors"),
        },
    )
    s.write(
        out / "summary.json",
        {"policy": digest(out / "policy.json"), "runtime": digest(archive)},
    )
    monkeypatch.setattr(b, "version", lambda k: "test")
    (tmp_path / "encoder").write_bytes(b"test")
    monkeypatch.setattr(
        b, "dependency", lambda k: ("encoder", digest(tmp_path / "encoder"))
    )
    dest = tmp_path / "candidate"
    sha = b.export(tmp_path, archive, dest, float("inf"))
    assert b.export(tmp_path, archive, dest, float("inf")) == sha
    assert not (dest / "secret.jpg").exists()
    assert not (dest / auto02.RUN / "summary.json").exists()
    assert not verify(dest, sha)["public"]


@pytest.mark.parametrize(
    "task,kind,shape",
    [
        ("sar", "residual", (2, 16, 16)),
        ("thermal", "dilated", (1, 32, 32)),
        ("temporal", "gru", (1, 46)),
    ],
)
def test_warm_resume(task, kind, shape, tmp_path, monkeypatch):
    seed = 42
    bank = tmp_path / "bank"
    folder = tmp_path / "run"
    p = bank / s.parent(task, kind, seed)
    p.parent.mkdir(parents=True)
    s.atomic(s.network(task, kind, 2).state_dict(), p)
    (bank / task).mkdir()
    info = {"labels": ["a", "b"], "files": {}}
    for split in ("train", "validation", "test"):
        y = torch.arange(8) % 2
        if task == "thermal":
            y = torch.nn.functional.one_hot(y).float()
        info["files"][split] = _save(bank / task, split, torch.randn(8, *shape), y)
    args = (bank, folder, task, kind, seed, info, torch.device("cpu"), float("inf"))
    import hl.checkpoint as cp

    check = cp.check
    calls = 0

    def stop_after_batch(end):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise Pause()
        check(end)

    monkeypatch.setattr(cp, "check", stop_after_batch)
    with pytest.raises(Pause):
        s.trial(*args)
    assert (folder / "resume.pt").is_file()
    monkeypatch.setattr(cp, "check", check)
    s.trial(*args)
    assert len(list(folder.glob("epoch-*.safetensors"))) == 8
    row = s.verified(folder)
    assert row["parent_sha256"] == digest(p)
    assert set(row["selected"]) == {"clean", "stress"}
    s.trial(bank, tmp_path / "full", *args[2:])
    assert row == s.verified(tmp_path / "full")


@pytest.mark.parametrize("prefix", ["auto02", "kaggle_sensors76_78"])
def test_notebook_integrity(prefix):
    ids = []
    for stage in ["prepare", "queue"]:
        nb = json.loads((ROOT / f"notebooks/{prefix}_{stage}.ipynb").read_bytes())
        code = "".join(nb["cells"][-1]["source"])
        compile(code, "cell", "exec")
        constants = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in ast.parse(code).body
            if isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in ["VERSION", "RECORD", "RUNNER", "PAYLOAD", "SOURCE"]
        }
        data = base64.b64decode(constants["PAYLOAD"])
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            assert all(x.endswith(".py") for x in z.namelist())
            assert (
                "auto02/__main__.py" if prefix == "auto02" else "sensors76/__init__.py"
            ) in z.namelist()
        if prefix == "auto02":
            assert (
                "from collections import deque" in code
                and "from uuid import uuid4" in code
            )
        else:
            data += b"".join(
                constants[k].encode() for k in ("RUNNER", "RECORD", "VERSION")
            )
            assert len(json.loads(constants["RECORD"])["weights"]) == 18
        assert hashlib.sha256(data).hexdigest() == constants["SOURCE"]
        ids.append(constants["SOURCE"])
    assert ids[0] == ids[1]
