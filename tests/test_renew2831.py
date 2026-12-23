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
import renew2831 as r
from safetensors.torch import save_file

CPU = torch.device("cpu")
END = float("inf")


@pytest.mark.parametrize("stage", ["prepare", "queue"])
def test_embedded(tmp_path, stage):
    nb = json.loads((ROOT / f"notebooks/kaggle_renew2831_{stage}.ipynb").read_bytes())
    code = "".join(nb["cells"][-1]["source"])
    args = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in ast.parse(code).body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "")
        in {"PAYLOAD", "RUNNER", "VERSION", "SOURCE"}
    }
    compile(args["RUNNER"], "runner", "exec")
    raw = base64.b64decode(args["PAYLOAD"], validate=True)
    assert (
        hashlib.sha256(
            raw + args["RUNNER"].encode() + args["VERSION"].encode()
        ).hexdigest()
        == args["SOURCE"]
    )
    assert "from renew2831 import prepare,run" in args["RUNNER"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for f in ("renew1819.py", "renew2831.py", "vision4/retrieval.py"):
            assert z.read(f).decode() == (ROOT / "experiments" / f).read_text()
    archive = tmp_path / "src.zip"
    archive.write_bytes(raw)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import renew2831 as r; assert 'src.zip' in r.__file__; assert len(r.LANES)==2",
        ],
        env=dict(
            os.environ,
            PYTHONPATH=str(archive) + os.pathsep + str(ROOT / "artifacts/ow2/lib"),
        ),
        cwd=tmp_path,
        check=True,
        timeout=120,
    )


class Encoder(torch.nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.head = torch.nn.Linear(3, 2, bias=False)
        self.net = torch.nn.Linear(3, 3)

    def forward(self, x):
        return torch.nn.functional.normalize(
            self.net(x.float().mean((2, 3)) / 255), dim=1
        )


@pytest.mark.parametrize(("task", "key"), [("C", "reid"), ("D", "search")])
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


def test_video(tmp_path, monkeypatch):
    monkeypatch.setattr(
        r.e2e, "SPLITS", {"validation": range(14), "test": range(14, 21)}
    )
    for part, ids in r.e2e.SPLITS.items():
        r.write(
            tmp_path / (part + ".json"),
            {str(i): [{"xy": [8, 8], "id": 1}] for i in ids},
        )
        for i in ids:
            for name in ("tiny19", "pyramid"):
                r.write(
                    tmp_path / f"{name}-{i}.json",
                    {
                        "rows": [
                            {
                                "score": 0.8,
                                "xy": [a, a],
                                "box": [a - 1, a - 1, a + 1, a + 1],
                                "feature": [1.0, 0.0],
                                "label": 1,
                            }
                            for a in [8, 150]
                        ]
                    },
                )
    for task in ["30", "31"]:
        (tmp_path / task).mkdir()
        result = r.video(task, tmp_path, tmp_path, tmp_path, CPU, END)
    assert len(r.renew.verify(tmp_path / "30")[1]) == 7
    assert result["chosen"] in result["panels"]["test"]
    assert result["panels"]["test"]["raw-0.5-0.45-4"]["TP"] == 7


class Dummy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))

    def forward(self, x, t=None):
        if t is not None:
            assert x.shape[1] == 3
            return {"loss": self.w.square().mean()}
        return [
            {
                "boxes": torch.tensor([[1.0, 1.0, 4.0, 4.0]]),
                "labels": torch.tensor([0]),
                "scores": torch.tensor([0.8]),
            }
            for _ in x
        ]


@pytest.mark.parametrize(
    "task,key,parent", [("28", "songdo", "tiny19"), ("29", "hit", "21")]
)
def test_detect(tmp_path, monkeypatch, task, key, parent):
    def read(*args):
        return torch.zeros(4, 1 if key == "hit" else 3, 8, 8, dtype=torch.uint8), [
            {"boxes": [[k, 1, 1, 4, 4]]} for k in range(1, 5)
        ]

    monkeypatch.setattr(r.renew, "read", read)
    monkeypatch.setattr(
        r,
        "detector",
        lambda paths, name, domain, device: torch.nn.ModuleDict({domain: Dummy()}),
    )
    path = tmp_path / "parent"
    path.write_bytes(b"fixture")
    folder = tmp_path / task
    folder.mkdir()
    result = r.detect(task, folder, {key: tmp_path}, {parent: path}, CPU, END)
    assert len(result["panels"]) == (1 if task == "29" else 3)
    assert len(r.renew.verify(folder)[1]) == 5


def test_cpu_prepare_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(r.e2e, "WORK", tmp_path)
    monkeypatch.setattr(r.e2e, "SPLITS", {"validation": [1], "test": [2]})
    monkeypatch.setattr(r.signal, "signal", lambda *_: None)
    monkeypatch.setattr(r.os, "environ", r.os.environ.copy())
    banks = {k: tmp_path / k for k in r.BANKS}
    for path in banks.values():
        path.mkdir()
        r.write(path / "ready.json", {"assets": {}})
    for j, part in enumerate(("train", "validation", "test")):
        r.write(banks["vision"] / f"reid-{part}.json", {"rows": [str(j)]})
        for k in ("hit", "songdo"):
            (banks[k] / f"{k}-{part}.safetensors").touch()
    prior = tmp_path / "prior"
    prior.mkdir()
    r.write(prior / "summary.json", {k: {} for k in ("20", "21", "22", "23", "A", "B")})
    for part, (i,) in r.e2e.SPLITS.items():
        r.write(banks["video"] / (part + ".json"), {str(i): []})
        for name in ("tiny19", "pyramid"):
            folder = prior / "22" / name / part
            folder.mkdir(parents=True)
            r.write(folder / f"{i}.json", {"rows": [{"score": 0.29}, {"score": 0.31}]})
    monkeypatch.setattr(r, "inputs", lambda: (banks, {}, prior))
    with pytest.raises(r.Pause):
        r.prepare("x", 0)
    r.prepare("x", END)
    folder = tmp_path / "renew2831-data"
    assert len(r.load(folder / "ready.json")["assets"]) == 4
    assert r.load(folder / "tiny19-2.json")["rows"] == [{"score": 0.31}]
    with pytest.raises(ValueError, match="Changed inputs"):
        r.prepare("y", END)
