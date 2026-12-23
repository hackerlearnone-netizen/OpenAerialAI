import ast
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
import renew2023 as r
from safetensors.torch import save_file

CPU = torch.device("cpu")
END = float("inf")


def test_embedded(tmp_path):
    nb = json.loads((ROOT / "notebooks/kaggle_renew2023_queue.ipynb").read_bytes())
    code = "".join(nb["cells"][-1]["source"])
    args = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in ast.parse(code).body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "")
        in {"PAYLOAD", "RUNNER", "VERSION", "SOURCE"}
    }
    raw = base64.b64decode(args["PAYLOAD"], validate=True)
    assert (
        hashlib.sha256(
            raw + args["RUNNER"].encode() + args["VERSION"].encode()
        ).hexdigest()
        == args["SOURCE"]
    )
    assert "from renew2023 import run" in args["RUNNER"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for f in ("renew1819.py", "renew2023.py", "vision4/retrieval.py"):
            assert z.read(f).decode() == (ROOT / "experiments" / f).read_text()
    archive = tmp_path / "src.zip"
    archive.write_bytes(raw)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import renew2023 as r; assert 'src.zip' in r.__file__; assert len(r.PARENTS)==9",
        ],
        env=dict(
            os.environ,
            PYTHONPATH=str(archive) + os.pathsep + str(ROOT / "artifacts/ow2/lib"),
        ),
        cwd=tmp_path,
        check=True,
        timeout=120,
    )


def test_merge():
    a = {"boxes": [[1] * 4, [2] * 4], "labels": [1, 3], "scores": [0.8, 0.2]}
    b = {"boxes": [[3] * 4, [4] * 4], "labels": [1, 3], "scores": [0.1, 0.9]}
    assert r.merge(a, b) == {
        "boxes": [[1] * 4, [4] * 4],
        "labels": [1, 3],
        "scores": [0.8, 0.9],
    }


def test_camera_and_ranking():
    d = {"y": torch.tensor([0, 0, 1, 1]), "camera": torch.tensor([1, 2, 1, 2])}
    q, g = r.split(d, "A")
    z = torch.eye(2).repeat_interleave(2, 0)
    report = r.rank(z, d["y"], q, g, False)
    assert report["mAP"] == 1 and report["hits"] == [0, 2]
    d["camera"][0] = 2
    with pytest.raises(ValueError, match="Camera"):
        r.split(d, "A")


class Encoder(torch.nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.head = torch.nn.Linear(3, 2, bias=False)
        self.net = torch.nn.Linear(3, 3)

    def forward(self, x):
        return torch.nn.functional.normalize(
            self.net(x.float().mean((2, 3)) / 255), dim=1
        )


@pytest.mark.parametrize(("task", "key"), [("A", "reid"), ("B", "search")])
def test_fit_resume(task, key, tmp_path, monkeypatch):
    monkeypatch.setattr(r.retrieval, "Encoder", Encoder)
    parent = tmp_path / "parent.safetensors"
    save_file(Encoder().state_dict(), str(parent))
    for i, part in enumerate(("train", "validation", "test")):
        data = {
            "x": torch.randint(0, 255, (8, 3, 8, 8), dtype=torch.uint8),
            "y": torch.arange(2).repeat_interleave(4),
            "camera": torch.arange(8),
        }
        save_file(data, str(tmp_path / f"{key}-{part}.safetensors"))
        r.write(
            tmp_path / f"{key}-{part}.json",
            {"rows": [f"{i * 10 + j // 4}_c{j}" for j in range(8)]},
        )
    folder = tmp_path / task
    encode = r.retrieval.encode

    def stop(*args):
        raise r.Pause()

    monkeypatch.setattr(r.retrieval, "encode", stop)
    with pytest.raises(r.Pause):
        r.search(task, folder, tmp_path, parent, CPU, END)
    assert (folder / "resume.pt").exists()
    monkeypatch.setattr(r.retrieval, "encode", encode)
    result = r.search(task, folder, tmp_path, parent, CPU, END)
    assert result["chosen"] in result["variants"]
    assert len(r.renew.verify(folder)[1]) == 5
    assert not (folder / "resume.pt").exists()


def test_video_fixed(tmp_path, monkeypatch):
    (tmp_path / "22").mkdir()
    (tmp_path / "23").mkdir()
    monkeypatch.setattr(r.e2e, "SPLITS", {"validation": range(4), "test": range(4, 8)})
    with zipfile.ZipFile(tmp_path / "frames.zip", "w"):
        pass
    for part, ids in r.e2e.SPLITS.items():
        r.write(
            tmp_path / (part + ".json"),
            {str(i): [{"id": 1, "xy": [4, 4]}] for i in ids},
        )
        for name in ("tiny19", "pyramid"):
            path = tmp_path / "22" / name / part
            path.mkdir(parents=True)
            for i in ids:
                r.write(
                    path / f"{i}.json",
                    {
                        "rows": [
                            {
                                "score": 0.9,
                                "xy": [4, 4],
                                "feature": [1.0, 0.0],
                                "label": 0,
                                "box": [1, 1, 7, 7],
                            }
                        ]
                    },
                )
    for task in ("22", "23"):
        report = r.video(task, tmp_path, {"video": tmp_path}, {}, CPU, END)
        r.write(tmp_path / task / "report.json", report)
        assert report["panels"]["test"]["scores"][report["chosen"]]["TP"] == 4


class Detector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.param = torch.nn.Parameter(torch.tensor(0.2))

    def forward(self, x, t=None):
        if t is not None:
            return {"loss": self.param.square()}
        return [
            {
                "boxes": torch.tensor([[0.0, 0.0, 4.0, 4.0]]),
                "scores": torch.tensor([0.9]),
                "labels": torch.tensor([1]),
            }
            for _ in x
        ]


def test_detectors(tmp_path, monkeypatch):
    def build(paths, name, domain, device):
        return torch.nn.ModuleDict({domain: Detector()}).eval()

    def read(bank, domain, part):
        if domain == "hit":
            assert part == "test"
        k = len(r.renew.LABELS[domain])
        return torch.zeros((k, 1 if domain == "hit" else 3, 8, 8), dtype=torch.uint8), [
            {"boxes": [[i + 1, 0, 0, 4, 4]]} for i in range(k)
        ]

    monkeypatch.setattr(r, "detector", build)
    monkeypatch.setattr(r.renew, "read", read)
    bank = {k: tmp_path for k in r.BANKS}
    p = tmp_path / "weight"
    p.write_bytes(b"stub")
    result = r.transfer(tmp_path / "21", bank, {"person18": p}, CPU, END)
    assert result["external"]["transfer21"]["classes"]["car"]["tp"] == 1
    assert len(r.renew.verify(tmp_path / "21")[1]) == 4
    report = r.songdo(tmp_path / "20", bank, {}, CPU, END)
    assert report["chosen"] == "tiny13"
    assert set(report["panels"]["test"]) == {"1", "2", "4"}
