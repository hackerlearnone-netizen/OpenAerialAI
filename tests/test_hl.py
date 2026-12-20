import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "experiments"))


@pytest.mark.parametrize("train,name", [(False, "prepare"), (True, "queue")])
def test_snapshot(train, name):
    from build_dg import build

    nb = json.loads((ROOT / "notebooks" / f"hl_{name}.ipynb").read_text())
    assert nb == build(train, hl=True)
    settings, code = ["".join(cell["source"]) for cell in nb["cells"][1:]]
    env = {}
    exec(settings, env)
    with pytest.raises(PermissionError):
        exec(code, env)
    assert "from hl import run" in code and "--seed" in code
    assert env["GPU"] == (("L4", "A100") if train else "CPU")
    if train:
        assert "hl-v1/data/ready.json" in code
        assert env["MINUTES"] == 90 and "start_new_session=True" in code
        assert "for k in GPU" in code and "HL_PAUSE" in code
        assert "5 <= MINUTES <= 90" in code


@pytest.fixture
def torch():
    t = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("sklearn")
    t.set_num_threads(1)
    return t


def test_router(torch):
    from hl.stages import cascade, choose

    y = torch.tensor([0, 1, 0])
    a = torch.tensor([[0.99, 0.01], [0.55, 0.45], [0.51, 0.49]])
    b = torch.tensor([[0.51, 0.49], [0.01, 0.99], [0.51, 0.49]])
    c = torch.tensor([[0.51, 0.49], [0.55, 0.45], [0.99, 0.01]])
    order, ts = choose(dict(a=a, b=b, c=c), y)
    assert len(set(order)) == 3 and len(ts) == 2
    p, calls = cascade(torch.arange(3), [lambda ids, v=v: v[ids] for v in (a, b, c)], (0.8, 0.65))
    assert calls == [3, 2, 1] and p.argmax(1).equal(y)
    assert torch.allclose(a[1], torch.tensor([0.55, 0.45]))


def test_masks(torch):
    from hl.seg import UNet, confusion, metrics, segment_loss

    masks = torch.tensor([[[1, 0], [0, 255]]])
    cm = confusion(torch.tensor([[[1, 0], [1, 1]]]), masks, 2)
    assert cm.tolist() == [[1, 1], [0, 1]]
    assert metrics(cm, ["a", "b"])["mean_iou"] == 0.5
    for ch, n in [(3, 5), (6, 2)]:
        net = UNet(ch, n)
        z = net(torch.randn(2, ch, 32, 32))
        assert z.shape == (2, n, 32, 32)
        loss = segment_loss(z, torch.randint(0, n, (2, 32, 32)))
        loss.backward()
        assert net.head.weight.grad.abs().sum() > 0
        assert segment_loss(z, torch.full((2, 32, 32), 255)).item() == 0


def test_transfer(torch):
    from dg.data import CLASSES
    from hl.transfer import MATCH, multilabel, transfer

    assert set(MATCH.values()) <= set(CLASSES)
    row = transfer(
        torch.tensor([[4.0, 0.0], [0.0, 0.0], [0.0, 1.0]]),
        torch.arange(3),
        ["airport", "school", "bareland"],
        ["airport", "forest"],
    )
    assert row["unknown_auroc"] == 1 and row["known"] == row["unknown"] == row["excluded"] == 1
    assert multilabel(torch.eye(3), torch.eye(3), list("abc"))["macro_ap"] == 1


def test_restart(torch, tmp_path):
    from hl import QUEUE, serial

    calls = []

    def run(name, folder):
        calls.append(name)
        if name == "K-aid" and calls.count(name) == 1:
            raise TimeoutError()
        return dict(ok=True)

    with pytest.raises(TimeoutError):
        serial(tmp_path, {}, float("inf"), run)
    serial(tmp_path, {}, float("inf"), run)
    assert calls == ["H", "I", "J", "K-aid", "K-aid", "K-benv2", "L-land", "L-burn"]
    assert list(json.loads((tmp_path / "summary.json").read_text())) == list(QUEUE)
    with pytest.raises(ValueError):
        serial(tmp_path, {"source": "other"}, float("inf"), run)


def test_gpu_migration(torch, tmp_path):
    import hl

    identity = dict(source="v2", inputs={"dataset": "v1"}, torch="2.14.1+cu130", gpu="NVIDIA L4")
    a100 = dict(identity, gpu="NVIDIA A100-SXM4-40GB", torch="2.14.1+cu128")
    assert hl.compatible(identity, a100) and hl.compatible(a100, identity)
    assert hl.compatible(dict(identity, source=hl.LEGACY_SOURCE), a100)
    for key, value in (("gpu", "NVIDIA B200"), ("torch", "2.15.0"), ("inputs", {}), ("source", "v3")):
        assert not hl.compatible(identity, {**a100, key: value})
    calls = []

    def run(name, folder):
        calls.append(name)
        if name == "I" and len(calls) == 2:
            raise hl.Pause()
        return {}

    with pytest.raises(hl.Pause):
        hl.serial(tmp_path, identity, float("inf"), run)
    hl.serial(tmp_path, a100, float("inf"), run)
    assert calls.count("H") == 1
    assert hl.load(tmp_path / "summary.json")["I"]["completed_on"] == a100["gpu"]


def test_resume_inside_epoch(torch, tmp_path, monkeypatch):
    from dg.spatial import Head
    from hl import checkpoint as cp

    torch.manual_seed(74)
    data = {k: (torch.randn(11, 1, 3, 3), torch.arange(11) % 3) for k in ("train", "validation")}

    def model():
        torch.manual_seed(123)
        return torch.nn.Sequential(torch.nn.Flatten(), Head(9, 3))

    def train(m, folder):
        return cp.fit(m, data, folder, float("inf"), seed=7, lr=0.002, epochs=3, batch=4, aug=True)

    expected = model()
    a = train(expected, tmp_path / "reference")
    stop = tmp_path / "pause"
    monkeypatch.setenv("HL_PAUSE", str(stop))
    interrupted = model()

    def hook(module, args, result):
        if torch.is_grad_enabled():
            stop.touch()

    interrupted.register_forward_hook(hook)
    folder = tmp_path / "actual"
    with pytest.raises(cp.Pause):
        train(interrupted, folder)
    state = torch.load(folder / "resume.pt", weights_only=True, map_location="cpu")
    assert state["offset"] == 4 and state["epoch"] == 0
    stop.unlink()
    resumed = model()
    b = train(resumed, folder)
    assert a["history"] == b["history"]
    assert all(torch.equal(x, y) for x, y in zip(expected.parameters(), resumed.parameters()))
    assert not (folder / "resume.pt").exists()


def test_budget_pause(torch, tmp_path):
    from hl.checkpoint import Pause, train

    model = torch.nn.Linear(1, 1)
    opt = torch.optim.AdamW(model.parameters())
    with pytest.raises(Pause):
        train(
            model,
            opt,
            tmp_path,
            0,
            config=dict(seed=0, batch=2, epochs=2),
            count=3,
            device=torch.device("cpu"),
            loss_fn=None,
            validate=None,
        )
    assert (tmp_path / "resume.pt").is_file()
