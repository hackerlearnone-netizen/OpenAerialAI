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
    assert env["GPU"] == ("L4" if train else "CPU")
    if train:
        assert "hl-v1/data/ready.json" in code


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
