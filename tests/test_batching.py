import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("sklearn")
from arena.batching import AutoBatch, backward_group, benchmark
from hl.checkpoint import Pause, train
from hl.seg import segment_loss

INF = float("inf")


@pytest.mark.parametrize("dense", [False, True])
def test_accumulation_matches_whole_with_short_tail(dense):
    net = torch.nn.Linear(4, 3) if not dense else torch.nn.Conv2d(4, 3, 1)
    x = torch.randn(7, 4, 5, 5) if dense else torch.randn(7, 4)
    y = torch.randint(3, (7, 5, 5) if dense else (7,))
    if dense:
        y[0] = 255
        y[2, 0] = 255
    loss = segment_loss if dense else torch.nn.functional.cross_entropy
    full = loss(net(x), y)
    full.backward()
    expected = net.weight.grad.clone()
    net.zero_grad()
    actual = backward_group(net, x, y, torch.arange(7), 3, loss, dense, INF)
    torch.testing.assert_close(full, actual)
    torch.testing.assert_close(expected, net.weight.grad)


def test_batch_resume_different_size(tmp_path):
    x = torch.randn(17, 4)
    y = torch.randint(3, (17,))

    def run(path, size, interrupt=False):
        torch.manual_seed(42)
        model = torch.nn.Linear(4, 3)
        opt = torch.optim.AdamW(model.parameters())

        def step(ids):
            if interrupt and opt.state:
                raise Pause()
            return backward_group(model, x, y, ids, size, torch.nn.functional.cross_entropy, False, INF)

        train(
            model,
            opt,
            path,
            INF,
            config=dict(batch=8, seed=42, epochs=2),
            count=len(y),
            device=x.device,
            loss_fn=None,
            backward_step=step,
            validate=lambda: torch.nn.functional.cross_entropy(model(x), y).detach(),
        )
        return model.weight

    with pytest.raises(Pause):
        run(tmp_path / "resumed", 2, True)
    torch.testing.assert_close(run(tmp_path / "resumed", 8), run(tmp_path / "baseline", 8))


def test_oom_retry_discards_partial_gradient(tmp_path):
    model = torch.nn.Linear(2, 3)
    batch = object.__new__(AutoBatch)
    batch.paths = {"train": tmp_path / "sizes.json"}
    batch.report = {"train": dict(size=8)}

    def work(size):
        if size > 2:
            model(torch.ones(1, 2)).sum().backward()
            raise torch.cuda.OutOfMemoryError()
        assert model.weight.grad is None
        return size

    assert batch.execute("train", model, work) == 2
    assert batch.report["train"]["fallbacks"] == 2


def test_timing_and_margin():
    def run(size):
        if size > 4:
            raise torch.cuda.OutOfMemoryError()
        return size

    def measure(fn):
        n = fn()
        return 1, n * 10, 30

    records = benchmark([1, 2, 4, 8], run, measure, INF)
    assert [r["size"] for r in records if r["safe"]] == [1, 2]
    assert benchmark([8], run, measure, INF)[0]["oom"]
    with pytest.raises(Pause):
        benchmark([1], run, measure, 0)


def test_cached_measurement_separates_devices(tmp_path, monkeypatch):
    from types import SimpleNamespace

    gpu = ["L4"]
    for name, fn in dict(
        get_device_name=lambda: gpu[0],
        get_device_properties=lambda _: SimpleNamespace(total_memory=100000),
        synchronize=lambda: None,
        reset_peak_memory_stats=lambda: None,
        mem_get_info=lambda: (99000, 100000),
        memory_reserved=lambda: 0,
        max_memory_allocated=lambda: 500,
        empty_cache=lambda: None,
    ).items():
        monkeypatch.setattr(torch.cuda, name, fn)
    from contextlib import nullcontext

    monkeypatch.setattr(torch.random, "fork_rng", lambda **_: nullcontext())
    x = torch.randn(32, 4)
    model = torch.nn.Linear(4, 2)
    calls = []
    model.register_forward_hook(lambda m, a, o: calls.append(len(o)))

    def select():
        auto = AutoBatch(tmp_path, "tiny", "task", "lora", INF)
        auto.select(
            "train", model, x, 32, torch.nn.functional.cross_entropy, torch.zeros(32, dtype=torch.long)
        )

    select()
    assert len(calls) == 8 and model.weight.grad is None
    select()
    assert len(calls) == 8
    gpu[0] = "A100"
    select()
    assert len(calls) == 16


def test_previous_manifest_only_reuses_inputs():
    from arena import prepared_identity

    old = dict(
        source="457ca7b24810f436ac176ed64a095ae94550659c969c001dc59f0a2813f26c55", inputs={"x": "hash"}
    )
    assert prepared_identity(old, "new") == dict(source="new", inputs=old["inputs"])
    with pytest.raises(ValueError):
        prepared_identity(dict(old, source="unknown"), "new")


@pytest.mark.parametrize("revision", ["SMART02_SOURCE", "PROBE_SOURCE", "FP32_SOURCE"])
@pytest.mark.parametrize("gpu", ["NVIDIA A100-SXM4-40GB", "NVIDIA RTX PRO 6000 Blackwell Server Edition"])
def test_smart02_resume_migration(revision, gpu):
    import arena
    from arena import prepared_identity, resume_compatible

    old = dict(source=getattr(arena, revision), inputs={"land": "same"}, torch="2.14.1", gpu="NVIDIA L4")
    new = prepared_identity(dict(old, gpu=gpu), "new")
    assert new["source"] == "new" and resume_compatible(old, new)
    assert not resume_compatible(old, dict(new, inputs={"land": "changed"}))
    assert not resume_compatible(old, dict(new, torch="2.15.0"))
    assert not resume_compatible(dict(old, source="unknown"), new)
    assert not resume_compatible(old, dict(new, gpu="NVIDIA RTX 6000 Ada Generation"))
    assert resume_compatible(new, dict(new, gpu="NVIDIA L4"))


@pytest.mark.parametrize("method", ["frozen", "lora", "full"])
def test_convnext_fp32_inside_amp(method):
    from arena.models import RGBEncoder, FP32Linear, tune
    from torch import nn

    class Tiny(nn.Module):
        pretrained_cfg = dict(mean=(0.5,) * 3, std=(0.25,) * 3)

        def __init__(self):
            super().__init__()
            self.conv_dw = nn.Conv2d(3, 3, 3, groups=3)
            self.fc1 = nn.Linear(3, 4)

        def forward(self, x):
            assert not torch.is_autocast_enabled("cpu")
            return self.fc1(self.conv_dw(x).mean((2, 3)))

    net = RGBEncoder("convnext_t", Tiny())
    tune(net, method)
    head = FP32Linear(4, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        features = net(torch.randint(256, (2, 3, 32, 32), dtype=torch.uint8))
        logits = head(features)
        assert features.dtype == logits.dtype == torch.float32
        assert torch.is_autocast_enabled("cpu")
        assert nn.Linear(4, 2)(features).dtype == torch.bfloat16
    logits.sum().backward()
    assert head.weight.grad is not None
    assert any(p.grad is not None for p in net.parameters()) == (method != "frozen")


def test_unsupported_convnext_probe_uses_only_verified_sizes():
    def probe(n):
        if n >= 32:
            raise RuntimeError("CUDNN_STATUS_NOT_SUPPORTED")

    def measure(fn):
        fn()
        return 1, 10, 100

    seen = []
    rows = benchmark([16, 32, 64], probe, measure, INF, seen.append)
    assert seen == [16, 32] and rows[0]["safe"] and not rows[1]["safe"]
    with pytest.raises(RuntimeError, match="NOT_SUPPORTED"):
        benchmark([32], probe, measure, INF, seen.append)

    def crash(n):
        if n >= 32:
            raise RuntimeError("illegal memory access")

    with pytest.raises(RuntimeError, match="illegal memory"):
        benchmark([16, 32], crash, measure, INF, seen.append)


@pytest.mark.parametrize("method", ["frozen", "full"])
def test_auto_fit(tmp_path, method):
    from arena.trial import fit

    class Fixed(AutoBatch):
        def select(self, phase, model, x, maximum, *args):
            self.report[phase] = dict(size=4, maximum=maximum)

    auto = object.__new__(Fixed)
    auto.report = {}
    auto.deadline = INF
    x = torch.randn(15, 4)
    data = {k: (x, torch.arange(15) % 2) for k in ("train", "validation", "test")}
    row = fit(torch.nn.Linear(4, 3), 3, data, "rgb", ["a", "b"], method, 42, tmp_path, INF, 1, auto=auto)
    assert row["fit"]["config"]["batch"] == (512 if method == "frozen" else 128)
    assert row["inference_batch"]["size"] == 4 and row["test"]["n"] == 15
