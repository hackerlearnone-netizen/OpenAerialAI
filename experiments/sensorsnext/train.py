"""Small, separately trained research baselines. No external weights."""

import torch
from hl.checkpoint import check, train
from hl.data import load, write
from safetensors.torch import load_file
from sensors913 import snapshot
from torch import nn
from torchvision.models.detection import FCOS
from torchvision.models.detection.anchor_utils import AnchorGenerator
from vision3 import ap50

from openaerialai.tracks.prepare import digest


class Features(nn.Module):
    out_channels = 96

    def __init__(self, channels):
        super().__init__()
        self.blocks = nn.ModuleList()
        for width in [32, 64, 96, 96, 96]:
            self.blocks.append(
                nn.Sequential(
                    nn.Conv2d(channels, width, 3, stride=2, padding=1),
                    nn.GroupNorm(8, width),
                    nn.SiLU(),
                    nn.Conv2d(width, width, 3, padding=1),
                    nn.GroupNorm(8, width),
                    nn.SiLU(),
                )
            )
            channels = width

    def forward(self, x):
        maps = {}
        for i, layer in enumerate(self.blocks):
            x = layer(x)
            if i >= 2:
                maps[str(i)] = x
        return maps


def model(task):
    if task in (25, 26):
        c = 1 if task == 25 else 3
        return nn.Sequential(
            nn.Conv1d(c, 64, 5 if task == 25 else 1),
            nn.SiLU(),
            nn.Conv1d(64, 64, 3 if task == 25 else 1),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(16) if task == 25 else nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),
            nn.Linear(1024 if task == 25 else 64, 16 if task == 25 else 2),
        )
    c = 4 if task == 27 else 1
    return FCOS(
        Features(c),
        1,
        min_size=384,
        max_size=512,
        image_mean=[0.5] * c,
        image_std=[0.25] * c,
        anchor_generator=AnchorGenerator(((8,), (16,), (32,)), ((1.0,),) * 3),
        score_thresh=0.01,
    )


def read(bank, task, part):
    stem = str(24 if task == 27 else task) + "-" + part
    return load_file(str(bank / (stem + ".safetensors"))), load(
        bank / (stem + ".json")
    )["rows"]


def batch(data, ids, device, task):
    tensors, rows = data
    x = tensors["x"][ids].to(device).float()
    if not rows:
        return x, tensors["y"][ids].to(device)
    if task == 24:
        x = x[:, 3:]
    targets = []
    for i in ids.tolist():
        a = torch.tensor(rows[i]["boxes"], device=device, dtype=torch.float32).reshape(
            -1, 5
        )
        targets.append({"boxes": a[:, 1:], "labels": a[:, 0].long() - 1})
    return x / 255, targets


@torch.no_grad()
def evaluate(net, data, task, device, deadline):
    net.eval()
    tensors, rows = data
    pred = []
    for ids in torch.arange(len(tensors["x"])).split(4 if rows else 256):
        check(deadline)
        x, _ = batch(data, ids, device, task)
        out = net(x)
        if rows:
            for d in out:
                d["labels"] += 1
                pred.append({k: v.cpu().tolist() for k, v in d.items()})
        else:
            pred.append(out.argmax(1).cpu())
    if rows:
        return {"AP50": ap50(rows, pred, False)["mean"]}
    n = 16 if task == 25 else 2
    y = tensors["y"]
    p = torch.cat(pred)
    cm = torch.bincount(n * y + p, minlength=n * n).view(n, n)
    f1 = 2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    return {
        "macro_f1": float(f1.mean()),
        "accuracy": float((y == p).float().mean()),
        "counts": cm.sum(1).tolist(),
    }


def trial(bank, out, task, device, deadline):
    folder = out / str(task)
    folder.mkdir(exist_ok=True)
    torch.manual_seed(42)
    cfg = {
        "task": task,
        "seed": 42,
        "epochs": 8 if task in (25, 26) else 5,
        "batch": 128 if task in (25, 26) else 4,
    }
    best = folder / "best.safetensors"
    meta = folder / "fit.json"
    net = model(task).to(device)
    if not meta.exists():
        data = read(bank, task, "train")
        val = read(bank, task, "validation")
        opt = torch.optim.AdamW(net.parameters(), lr=0.001 if not data[1] else 0.0002)
        resume = folder / "resume.pt"
        epoch = (
            torch.load(resume, map_location="cpu", weights_only=True)["epoch"]
            if resume.exists()
            else 0
        )

        def step(ids):
            net.train()
            x, y = batch(data, ids.cpu(), device, task)
            if data[1]:
                return sum(net(x, y).values())
            return nn.functional.cross_entropy(net(x), y)

        def validate():
            nonlocal epoch
            metrics = evaluate(net, val, task, device, deadline)
            epoch += 1
            path = folder / f"epoch-{epoch:02d}.safetensors"
            snapshot(net, path)
            write(
                path.with_suffix(".json"), {"sha": digest(path), "validation": metrics}
            )
            print(task, epoch, metrics, flush=True)
            return metrics["AP50" if data[1] else "macro_f1"]

        fit = train(
            net,
            opt,
            folder,
            deadline,
            config=cfg,
            count=len(data[0]["x"]),
            device=device,
            loss_fn=step,
            validate=validate,
            maximize=True,
        )
        snapshot(net, best)
        write(meta, dict(**fit, config=cfg, sha=digest(best)))
        resume.unlink(missing_ok=True)
        del data, val, opt
    info = load(meta)
    if info["config"] != cfg or digest(best) != info["sha"]:
        raise ValueError("Changed fit")
    files = {"best.safetensors": info["sha"]}
    for i in range(1, cfg["epochs"] + 1):
        path = folder / f"epoch-{i:02d}.safetensors"
        if digest(path) != load(path.with_suffix(".json"))["sha"]:
            raise ValueError("Changed epoch")
        files[path.name] = load(path.with_suffix(".json"))["sha"]
    result = folder / "result.json"
    if not result.exists():
        net.load_state_dict(load_file(str(best)))
        write(result, evaluate(net, read(bank, task, "test"), task, device, deadline))
    return load(result), files
