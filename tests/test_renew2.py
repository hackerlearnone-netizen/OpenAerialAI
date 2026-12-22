import ast
import base64
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
import numpy as np
import renew2 as r
from renew2 import data as d
from renew2.tracking import associate, retrieval, tracking, triplets


def test_hulls():
    labels = "1 0 0 1 0 1 1\n0 .25 .25 .75 .25 .75 .75"
    assert d.hulls(labels, 512, 512) == [[1, 128, 128, 384, 384]]
    with pytest.raises(ValueError):
        d.hulls("2 0 0 1 0 1 1", 512, 512)


def test_identity():
    rows = [
        {"frame": t, "id": k, "xy": [k * 200 + t, 0], "camera": t % 2, "query": t == 0}
        for t in range(15)
        for k in (0, 1)
    ]
    features = np.tile(np.eye(2), (15, 1))
    pts = [{"frame": row["frame"], "xy": row["xy"]} for row in rows]
    assert associate(pts, features).tolist() == [0, 1] * 15
    assert tracking(features, rows, 0.45)["IDF1"] == 1
    assert retrieval(features, rows, "air", "test")["rank1"] == 1
    assert retrieval(features, rows, "sim", "test")["mAP"] == 1
    for i, j, k in triplets(rows):
        assert rows[i]["id"] == rows[j]["id"] != rows[k]["id"]


@pytest.mark.parametrize("task", ["rgb", "thermal", "fusion", "air", "sim", "ships"])
def test_steps(task):
    net = r.model(task)
    pairs = None
    if task in r.MODES:
        x = torch.ones(2, 4, 32, 32, dtype=torch.uint8)
        y = torch.ones(2, 32, 32, dtype=torch.uint8)
        assert (
            int((r.inputs(x, task)[0, :, 0, 0] > 0).sum())
            == {"rgb": 3, "fusion": 4, "thermal": 1}[task]
        )
    elif task == "ships":
        net.transform.min_size = (128,)
        net.transform.max_size = 128
        x = torch.ones(2, 3, 128, 128, dtype=torch.uint8)
        y = [{"boxes": [[1, 2, 2, 21, 21]]}, {"boxes": []}]
    else:
        x = torch.randint(0, 255, (6, 3, 64, 64), dtype=torch.uint8)
        y = []
        pairs = torch.arange(6).view(2, 3)
    loss = r.loss(net, (x, y), task, torch.arange(2), torch.device("cpu"), pairs)
    assert torch.isfinite(loss)
    loss.backward()


def test_resume(tmp_path, monkeypatch):
    r.write(tmp_path / "ready.json", {"private": True})

    def read(*args):
        return torch.zeros((2, 4, 16, 16), dtype=torch.uint8), torch.ones(
            (2, 16, 16), dtype=torch.uint8
        )

    monkeypatch.setattr(r, "read", read)
    args = tmp_path, tmp_path, "rgb", torch.device("cpu"), float("inf")
    with monkeypatch.context() as m:

        def stop(*args):
            raise r.Pause()

        m.setattr(r, "evaluate", stop)
        with pytest.raises(r.Pause):
            r.trial(*args)
    scores, files = r.trial(*args)
    assert len(files) == 11 and "foreground_mIoU" in scores
    (tmp_path / "rgb/best.safetensors").write_bytes(b"x")
    with pytest.raises(ValueError):
        r.trial(*args)


def test_pairs():
    for prefix in ("renew2", "kaggle_renew2"):
        ids = []
        for mode in ("prepare", "queue"):
            cells = json.loads(
                (ROOT / "notebooks" / f"{prefix}_{mode}.ipynb").read_text()
            )["cells"]
            assert all(not c.get("outputs") for c in cells)
            code = "".join(cells[-1]["source"])
            ns = {}
            for node in ast.parse(code).body:
                if isinstance(node, ast.Assign) and isinstance(
                    node.targets[0], ast.Name
                ):
                    key = node.targets[0].id
                    if key in ("WORKER", "RUNNER", "SOURCE", "PAYLOAD"):
                        ns[key] = ast.literal_eval(node.value)
            runner = ns.get("RUNNER", ns.get("WORKER"))
            compile(runner, "runner", "exec")
            assert "from renew2 import" in runner
            ids.append(ns["SOURCE"])
            with zipfile.ZipFile(io.BytesIO(base64.b64decode(ns["PAYLOAD"]))) as z:
                assert all(k.endswith(".py") for k in z.namelist())
                for path in (ROOT / "experiments/renew2").glob("*.py"):
                    assert z.read("renew2/" + path.name).decode() == path.read_text()
        assert ids[0] == ids[1]
