import pytest
import torch

pytest.importorskip("torchvision")
import vision1012 as v


def test_match_and_policy():
    rows = [{"boxes": [[1, 1, 2, 10, 12]]}, {"boxes": []}]
    d = {"boxes": [[1, 2, 10, 12]] * 2, "scores": [0.85, 0.4], "labels": [1, 1]}
    c = v.curve(rows, [d, {"boxes": [], "scores": [], "labels": []}])
    assert c[0.3]["precision"] == 0.5 and c[0.3]["small_recall"] == 1
    assert v.select({"full": c})[2]["fp_per_tile"] == 0


def test_tiles():
    offsets = iter([(0, 0), (160, 0), (0, 160), (160, 160)])

    def net(x):
        a, b = next(offsets)
        return [
            {
                "boxes": torch.tensor([[200.0 - a, 201.0 - b, 218.0 - a, 231.0 - b]]),
                "labels": torch.tensor([1]),
                "scores": torch.tensor([0.9]),
            }
        ]

    assert v.tiled(net, torch.zeros(3, 512, 512))["boxes"].tolist() == [
        [200, 201, 218, 231]
    ]


def test_resume_both_lanes(tmp_path, monkeypatch):
    class Toy(torch.nn.Module):
        def __init__(self, *args):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor(0.9))

        def forward(self, x, y=None):
            if y is not None:
                return {"loss": self.p**2}
            return [
                {
                    "boxes": torch.tensor([[1.0, 2.0, 11.0, 12.0]]),
                    "labels": torch.tensor([1]),
                    "scores": self.p.detach().reshape(1),
                }
                for _ in x
            ]

    monkeypatch.setattr(v, "Detector", Toy)
    monkeypatch.setattr(
        v,
        "get",
        lambda *_: {
            "x": torch.zeros(2, 3, 512, 512, dtype=torch.uint8),
            "rows": [{"boxes": [[1, 1, 2, 11, 12]]}] * 2,
        },
    )
    for lane in range(2):

        def run(lane=lane):
            v.execute(tmp_path, tmp_path, lane, torch.device("cpu"), float("inf"))

        with monkeypatch.context() as m:

            def stop(*args):
                raise v.Pause()

            m.setattr(v, "evaluate", stop)
            run()
        assert (tmp_path / f"10-{v.KINDS[lane]}" / "resume.pt").exists()
        run()
        run()
    v.summarize(tmp_path)
    assert sum(map(len, v.load(tmp_path / "weights.json").values())) == 14
    path = tmp_path / "11-retina" / "best.safetensors"
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        v.summarize(tmp_path)
