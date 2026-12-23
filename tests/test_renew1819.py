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
import renew1819 as r


def test_bundle():
    nb = json.loads((ROOT / "notebooks/kaggle_renew1819_queue.ipynb").read_bytes())
    code = "".join(nb["cells"][-1]["source"])
    args = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in ast.parse(code).body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "")
        in {"PAYLOAD", "VERSION", "SOURCE", "RUNNER"}
    }
    raw = base64.b64decode(args["PAYLOAD"], validate=True)
    assert (
        hashlib.sha256(
            raw + args["RUNNER"].encode() + args["VERSION"].encode()
        ).hexdigest()
        == args["SOURCE"]
    )
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert (
            z.read("renew1819.py").decode()
            == (ROOT / "experiments/renew1819.py").read_text()
        )
    assert "from renew1819 import run" in args["RUNNER"]


def test_detail():
    x = torch.arange(48, dtype=torch.uint8).reshape(1, 3, 4, 4)
    assert r.degrade(x, 1) is x
    for scale in (2, 4):
        y = r.degrade(x, scale)
        assert y.shape == x.shape and y.dtype == x.dtype and not torch.equal(x, y)


def test_more_hits_cannot_hide_loss():
    rows = [{"boxes": [[1, 0, 0, 8, 8]]}] * 3
    good = {"boxes": [[0, 0, 8, 8]], "labels": [1], "scores": [0.9]}
    empty = {"boxes": [], "labels": [], "scores": []}
    old = r.audit(rows, [good, empty, empty], ["car"])
    new = r.audit(rows, [empty, good, good], ["car"])
    assert new["AP50"] > old["AP50"]
    check = r.paired(old, new)
    assert check["changes"]["car"]["hits"] == {"lost": 1, "gained": 2}
    assert "car/hits" in check["review"]
    assert not r.paired(old, old)["review"]


def test_duplicate_and_negative():
    p = {"boxes": [[0, 0, 8, 8]] * 2, "labels": [1, 1], "scores": [0.9, 0.8]}
    rows = [{"boxes": [[1, 0, 0, 8, 8]]}, {"boxes": []}]
    a = r.audit(rows, [p, p], ["car"])["classes"]["car"]
    assert a["tp"] == 1 and a["fp"] == 3 and not a["clean"]


def test_protocol():
    import runpy

    goal = runpy.run_path(str(ROOT / "tools/benchmark_goal.py"))
    row = {k: "same" for k in goal["FIELDS"]}
    row.update(
        direction="higher", score=0.8, source="https://example.org", as_of="2026-01-02"
    )
    compare = goal["compare"]
    assert (
        compare(dict(row, split="different", score=0.99), row)["status"]
        == "incomparable"
    )
    assert compare(dict(row, score=0.81), row)["status"] == "ahead"
    assert compare(row, row)["status"] == "tied"
    assert compare(dict(row, score=0.81), row)["world_rank"] is None
