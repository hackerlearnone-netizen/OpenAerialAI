import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments"), str(ROOT)]
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from visionnext import Ensemble, mine
from visionnext.policy import calibrate, report

from tools.router_v10 import choose


def test_calibration():
    rows = [{"boxes": [[1, 0, 0, 10, 10]]}] * 25
    preds = [
        {
            "boxes": [[0, 0, 10, 10], [15, 15, 21, 21]],
            "scores": [0.8, 0.4],
            "labels": [1, 1],
        }
    ] * 25
    policy = calibrate(rows, preds)
    assert policy["1"] > 0.4 and policy["2"] == 0.3
    assert mine(rows, preds) == list(range(6))
    assert report(rows, preds, policy)["calibrated"]["f1"] == 1
    assert choose({"model": "15-faster"}, 512, 512) == ("15-faster", False)
    assert choose({"model": "14-ensemble"}, 720, 1280) == ("14-ensemble", True)


def test_ensemble():
    class Toy(torch.nn.Module):
        def forward(self, x):
            return [
                {
                    "boxes": torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
                    "labels": torch.tensor([2]),
                    "scores": torch.tensor([0.7]),
                }
            ]

    assert len(Ensemble([Toy(), Toy(), Toy()])(None)[0]["boxes"]) == 1


def test_sensor_resume(tmp_path, monkeypatch):
    import sensorsnext.train as s
    from hl.checkpoint import Pause

    def read(*a):
        return {"x": torch.ones(4, 1, 200), "y": torch.arange(4)}, []

    monkeypatch.setattr(s, "read", read)
    args = tmp_path, tmp_path, 25, torch.device("cpu")
    with pytest.raises(Pause):
        s.trial(*args, 0)
    assert (tmp_path / "25/resume.pt").exists()
    result, files = s.trial(*args, float("inf"))
    assert len(files) == 9 and "macro_f1" in result
    assert s.trial(*args, float("inf"))[1] == files


def test_generated():
    import base64
    import hashlib
    import io
    import json
    import zipfile

    for prefix in ["kaggle_visionnext", "sensorsnext"]:
        sources = []
        for mode in ["prepare", "queue"]:
            cells = json.loads(
                (ROOT / "notebooks" / f"{prefix}_{mode}.ipynb").read_text()
            )["cells"]
            assert all(not c.get("outputs") for c in cells)
            code = "".join(cells[-1]["source"])
            compile(code, "generated", "exec")
            import ast

            ns = {}
            for node in ast.parse(code).body:
                if isinstance(node, ast.Assign) and isinstance(
                    node.targets[0], ast.Name
                ):
                    k = node.targets[0].id
                    if k in ("SOURCE", "PAYLOAD", "WORKER", "RUNNER"):
                        ns[k] = ast.literal_eval(node.value)
            compile(ns.get("RUNNER", ns.get("WORKER")), "runner", "exec")
            raw = base64.b64decode(ns["PAYLOAD"])
            z = zipfile.ZipFile(io.BytesIO(raw))
            assert all(k.endswith(".py") for k in z.namelist())
            assert "vision3/data.py" not in z.namelist()
            sources.append(ns["SOURCE"])
            if prefix == "sensorsnext":
                assert hashlib.sha256(raw).hexdigest() == ns["SOURCE"]
                assert "CAP_CU = 60.0" in code
        assert sources[0] == sources[1]
