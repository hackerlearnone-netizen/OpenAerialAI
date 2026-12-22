"""Independent private pilots, with one checkpoint per epoch."""

import torch
from hl.checkpoint import Pause, check, train
from hl.data import load, write
from renew import batch, verify
from renew.world import Segmenter
from safetensors.torch import load_file
from sensors913 import snapshot
from sensorsnext.train import Features
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import FCOS
from torchvision.models.detection.anchor_utils import AnchorGenerator
from vision3 import ap50

from openaerialai.tracks.prepare import digest

from .data import prepare as prepare
from .tracking import Encoder, retrieval, tracking, triplets

LANES = (("rgb", "fusion"), ("ships", "thermal"))
MODES = {"rgb": slice(0, 3), "fusion": slice(0, 4), "thermal": slice(3, 4)}


def model(task):
    if task in MODES:
        net = Segmenter()
        net.last[-1] = nn.Conv2d(32, 10, 1)
        return net
    if task == "ships":
        return FCOS(
            Features(3),
            1,
            min_size=512,
            max_size=512,
            image_mean=[0.5] * 3,
            image_std=[0.25] * 3,
            anchor_generator=AnchorGenerator(((8,), (16,), (32,)), ((1.0,),) * 3),
            score_thresh=0.01,
        )
    if task in ("air", "sim"):
        return Encoder()
    raise ValueError(task)


def read(bank, task, part):
    key = ("urban" if task in MODES else task) + "-" + part
    tensors = load_file(str(bank / (key + ".safetensors")))
    rows = load(bank / (key + ".json"))["rows"]
    if len(rows) != len(tensors["x"]):
        raise ValueError("Invalid split")
    return tensors["x"], tensors["y"] if task in MODES else rows


def inputs(x, task):
    x = x.float() / 255
    if task in MODES:
        keep = MODES[task]
        masked = torch.zeros_like(x)
        masked[:, keep] = x[:, keep]
        return masked
    return x


def loss(net, data, task, ids, device, pairs):
    net.train()
    x, y = data
    if task in MODES:
        images = inputs(x[ids].to(device), task)
        mask = y[ids].to(device).long()
        if torch.rand(()) < 0.5:
            images, mask = images.flip(-1), mask.flip(-1)
        return F.cross_entropy(net(images), mask)
    if task == "ships":
        images, targets = batch(data, ids, device)
        return sum(net(images, targets).values())
    samples = x[pairs[ids].flatten()].to(device).float() / 255
    a, b, c = net(samples).view(len(ids), 3, -1).unbind(1)
    return F.triplet_margin_loss(a, b, c, margin=0.35)


@torch.no_grad()
def evaluate(net, data, task, part, device, deadline):
    net.eval()
    x, y = data
    cm = torch.zeros((10, 10), dtype=torch.long)
    preds = []
    for ids in torch.arange(len(x)).split(128 if task in ("sim", "air") else 4):
        check(deadline)
        out = net(inputs(x[ids].to(device), task))
        if task in MODES:
            cm += torch.bincount(
                (10 * y[ids].long() + out.argmax(1).cpu()).flatten(), minlength=100
            ).view(10, 10)
        elif task == "ships":
            for d in out:
                d["labels"] += 1
                preds.append({k: v.cpu().tolist() for k, v in d.items()})
        else:
            preds.append(out.cpu())
    if task in MODES:
        union = cm.sum(0) + cm.sum(1) - cm.diag()
        iou = cm.diag() / union.clamp_min(1)
        valid = union > 0
        valid[0] = False
        if not valid.any():
            raise ValueError("No foreground")
        return {
            "foreground_mIoU": float(iou[valid].mean()),
            "support": cm.sum(1).tolist(),
            "iou": [float(v) if n else None for v, n in zip(iou, union, strict=True)],
        }
    if task == "ships":
        result = ap50(y, preds, False)
        return {"AP50": result["mean"], "hulls": result["counts"][0], "chips": len(y)}
    features = torch.cat(preds).numpy()
    report = retrieval(features, y, task, part)
    if task == "air":
        report["motion"] = tracking(features, y, 0.0)
        report["appearance_motion"] = tracking(features, y, 0.45)
    return report


def trial(bank, out, task, device, deadline):
    check(deadline)
    folder = out / task
    folder.mkdir(parents=True, exist_ok=True)
    metric = (
        "foreground_mIoU" if task in MODES else "AP50" if task == "ships" else "mAP"
    )
    cfg = {
        "task": task,
        "initialization": "random",
        "data": digest(bank / "ready.json"),
        "seed": 42,
        "epochs": 10,
        "batch": 64 if task in ("air", "sim") else 4,
        "metric": metric,
    }
    torch.manual_seed(cfg["seed"])
    net = model(task).to(device)
    best = folder / "best.safetensors"
    meta = folder / "fit.json"
    if not meta.exists():
        data = read(bank, task, "train")
        val = read(bank, task, "validation")
        pairs = triplets(data[1]) if task in ("sim", "air") else None
        opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.001)
        resume = folder / "resume.pt"
        epoch = (
            torch.load(resume, map_location="cpu", weights_only=True)["epoch"]
            if resume.exists()
            else 0
        )

        def step(ids):
            return loss(net, data, task, ids.cpu(), device, pairs)

        def validate():
            nonlocal epoch
            scores = evaluate(net, val, task, "validation", device, deadline)
            epoch += 1
            path = folder / f"epoch-{epoch:02d}.safetensors"
            snapshot(net, path)
            write(
                path.with_suffix(".json"), {"sha": digest(path), "validation": scores}
            )
            print(task, epoch, scores, flush=True)
            return scores[metric]

        record = train(
            net,
            opt,
            folder,
            deadline,
            config=cfg,
            count=len(pairs) if pairs is not None else len(data[0]),
            device=device,
            loss_fn=step,
            validate=validate,
            maximize=True,
        )
        snapshot(net, best)
        write(meta, dict(**record, config=cfg, sha=digest(best)))
        resume.unlink(missing_ok=True)
        del data, val, opt
    info = load(meta)
    if info["config"] != cfg or info["sha"] != digest(best):
        raise ValueError("Changed model or training data")
    if not (folder / "result.json").exists():
        net.load_state_dict(load_file(str(best)))
        report = evaluate(net, read(bank, task, "test"), task, "test", device, deadline)
        write(folder / "result.json", report)
    return verify(folder)


def execute(bank, out, lane, device, deadline):
    try:
        for task in LANES[lane]:
            trial(bank, out, task, device, deadline)
    except Pause:
        write(out / f"lane{lane}.json", {"complete": False})
        return
    write(out / f"lane{lane}.json", {"complete": True})


def summarize(out):
    results = {}
    weights = {}
    for lane in LANES:
        for task in lane:
            results[task], weights[task] = verify(out / task)
    write(out / "weights.json", weights)
    write(out / "summary.json", results)
