"""Standalone pilots initialized from random weights. No upstream checkpoint imports."""

import torch
from hl.checkpoint import Pause, check, train
from hl.data import load, write
from safetensors.torch import load_file
from sensors913 import snapshot
from sensorsnext.train import Features
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import FCOS
from torchvision.models.detection.anchor_utils import AnchorGenerator
from vision3 import ap50

from openaerialai.tracks.prepare import digest

from .data import LABELS
from .data import prepare as prepare
from .world import CLASSES, Segmenter, evaluate_world

LANES = ("songdo", "songdo-context")


class Context(nn.Module):
    out_channels = 96

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.encoder = nn.TransformerEncoderLayer(
            96, 4, 192, dropout=0, batch_first=True, norm_first=True
        )
        self.position = nn.Conv2d(96, 96, 3, padding=1, groups=96)

    def forward(self, x):
        features = self.base(x)
        z = features["4"]
        tokens = (z + self.position(z)).flatten(2).transpose(1, 2)
        delta = (self.encoder(tokens) - tokens).transpose(1, 2).reshape_as(z)
        return {
            k: v
            + F.interpolate(delta, v.shape[-2:], mode="bilinear", align_corners=False)
            for k, v in features.items()
        }


def model(task):
    if task == "worldcover":
        return Segmenter()
    channels = 1 if task == "hit" else 3
    net = FCOS(
        Features(channels),
        len(LABELS[task]),
        min_size=512,
        max_size=640,
        image_mean=[0.5] * channels,
        image_std=[0.25] * channels,
        anchor_generator=AnchorGenerator(((8,), (16,), (32,)), ((1.0,),) * 3),
        score_thresh=0.01,
        detections_per_img=150,
    )
    if task == "songdo-context":
        net.backbone = Context(net.backbone)
    return net


def read(bank, task, part):
    key = task.split("-")[0] + "-" + part
    if task == "worldcover":
        tensors = load_file(str(bank / (key + ".safetensors")))
        return tensors["x"], tensors["y"]
    rows = load(bank / (key + ".json"))["rows"]
    x = load_file(str(bank / (key + ".safetensors")))["x"]
    if len(rows) != len(x):
        raise ValueError("Mismatched inputs")
    return x, rows


def batch(data, ids, device):
    x = data[0][ids].to(device).float() / 255
    flip = torch.rand(()).item() < 0.5
    if flip:
        x = x.flip(-1)
    targets = []
    for i in ids.tolist():
        a = torch.tensor(
            data[1][i]["boxes"], device=device, dtype=torch.float32
        ).reshape(-1, 5)
        if flip:
            a[:, [1, 3]] = x.shape[-1] - a[:, [3, 1]]
        targets.append({"boxes": a[:, 1:].contiguous(), "labels": a[:, 0].long() - 1})
    return x, targets


@torch.no_grad()
def evaluate(net, data, task, device, deadline):
    net.eval()
    if task == "worldcover":
        return evaluate_world(net, data, device, deadline)
    x, rows = data
    preds = []
    for images in x.split(4):
        check(deadline)
        for d in net(images.to(device).float() / 255):
            d["labels"] += 1
            preds.append({k: v.cpu().tolist() for k, v in d.items()})
    # Only use the ordered metric values. Vision3 names belong to a different ontology.
    result = ap50(rows, preds, False)
    values = list(result["per_class"].values())[: len(LABELS[task])]
    return {
        "AP50": result["mean"],
        "per_class": dict(zip(LABELS[task], values, strict=True)),
        "counts": result["counts"][: len(values)],
        "images": len(rows),
    }


def trial(bank, out, task, device, deadline):
    check(deadline)
    folder = out / task
    folder.mkdir(exist_ok=True, parents=True)
    cfg = {
        "task": task,
        "seed": 42,
        "batch": 4,
        "epochs": 12,
        "initialization": "random",
        "data": digest(bank / "ready.json"),
        "labels": CLASSES if task == "worldcover" else LABELS[task],
    }
    torch.manual_seed(cfg["seed"])
    net = model(task).to(device)
    best = folder / "best.safetensors"
    meta = folder / "fit.json"
    if not meta.exists():
        data = read(bank, task, "train")
        val = read(bank, task, "validation")
        opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.001)
        resume = folder / "resume.pt"
        epoch = (
            torch.load(resume, map_location="cpu", weights_only=True)["epoch"]
            if resume.exists()
            else 0
        )

        def step(ids):
            net.train()
            if task == "worldcover":
                x = data[0][ids.cpu()].to(device).float()
                y = data[1][ids.cpu()].to(device).long()
                return F.cross_entropy(net(x), y, ignore_index=255)
            x, y = batch(data, ids.cpu(), device)
            return sum(net(x, y).values())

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
            return metrics["mean_iou" if task == "worldcover" else "AP50"]

        record = train(
            net,
            opt,
            folder,
            deadline,
            config=cfg,
            count=len(data[0]),
            device=device,
            loss_fn=step,
            validate=validate,
            maximize=True,
        )
        snapshot(net, best)
        write(meta, dict(**record, config=cfg, sha=digest(best)))
        resume.unlink(missing_ok=True)
        del data, val, opt
    fit = load(meta)
    if fit["config"] != cfg or digest(best) != fit["sha"]:
        raise ValueError("Changed fit")
    result = folder / "result.json"
    if not result.exists():
        net.load_state_dict(load_file(str(best)))
        write(result, evaluate(net, read(bank, task, "test"), task, device, deadline))
    return verify(folder)


def verify(folder):
    fit = load(folder / "fit.json")
    files = {"best.safetensors": fit["sha"]}
    for i in range(1, fit["config"]["epochs"] + 1):
        name = f"epoch-{i:02d}"
        files[name + ".safetensors"] = load(folder / (name + ".json"))["sha"]
    for name, sha in files.items():
        if digest(folder / name) != sha:
            raise ValueError("Damaged " + name)
    return load(folder / "result.json"), files


def execute(bank, out, lane, device, deadline):
    try:
        trial(bank, out, LANES[lane], device, deadline)
    except Pause:
        write(out / f"lane{lane}.json", {"complete": False})
        return
    write(out / f"lane{lane}.json", {"complete": True})


def summarize(out):
    results = {}
    weights = {}
    for task in LANES:
        results[task], weights[task] = verify(out / task)
    write(out / "weights.json", weights)
    write(out / "summary.json", results)
