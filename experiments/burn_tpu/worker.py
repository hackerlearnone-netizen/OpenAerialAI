"""One independent training or evaluation job per isolated PJRT chip."""

import os
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from . import ARCHIVE, DATA, INPUT, STATE, read, sha, single, write


def loss(logits, target):
    # Static shapes for XLA. Same CE plus multiclass Dice, excluding label 2.
    valid = target != 2
    truth = torch.stack([target == 0, target == 1], 1).float()
    probs = logits.float().softmax(1) * valid[:, None]
    dims = (0, 2, 3)
    overlap = (truth * probs).sum(dims)
    dice = 2 * overlap / (truth + probs).sum(dims).clamp_min(1e-7)
    ce = F.cross_entropy(logits.float(), target, ignore_index=2, reduction="sum")
    return ce / valid.sum().clamp_min(1) + ((1 - dice) * (truth.sum(dims) > 0)).mean()


def confusion(pred, target):
    valid = target != 2
    return torch.bincount(
        (2 * target[valid] + pred[valid]).long(), minlength=4
    ).reshape(2, 2)


def miou(cm):
    tp = cm.diag()
    return float((tp.double() / (cm.sum(0) + cm.sum(1) - tp).clamp_min(1)).mean())


def atlas_samples(data):
    from hl.data import chunk, index, raster

    with (data / ARCHIVE).open("rb") as f:
        rows = [row for row in index(f) if row["tortilla:data_split"] == "test"]
        if len(rows) != 120:
            raise ValueError("Expected 120 test masks")
        for row in rows:
            sample = chunk(f, row)
            a, b = index(sample)
            x = raster(sample, a).nan_to_num().clamp(-1, 2)
            y = raster(sample, b).long()
            yield {
                "image": x.unsqueeze(0),
                "mask": y.masked_fill((y == -1) | (y == 255), 2),
            }


@torch.no_grad()
def evaluate(net, loader, device, folder, label, paused, atlas=False):
    from terratorch.tasks.tiled_inference import tiled_inference

    receipt = folder / "eval.json"
    current = read(receipt) if receipt.exists() else {}
    if current.get("label") != label:
        current = {"label": label, "offset": 0, "cm": [[0, 0], [0, 0]]}
    cm = torch.tensor(current["cm"], dtype=torch.long)

    def forward(x, **kwargs):
        n = len(x)
        if n < 4:
            x = torch.cat([x, x[:1].expand(4 - n, *x.shape[1:])])
        with torch.autocast("xla", dtype=torch.bfloat16):
            pred = net(x.to(device))
        return (pred if atlas else pred.output)[:n].float().cpu()

    net.eval()
    for i, batch in enumerate(loader):
        if i < current["offset"]:
            continue
        if paused():
            write(receipt, current)
            return None
        image = batch["image"]
        target = batch["mask"].reshape(1, 512, 512).long()
        if not ((target >= 0) & (target <= 2)).all():
            raise ValueError("Unexpected mask")
        pred = tiled_inference(
            forward,
            image,
            out_channels=2,
            crop=224,
            stride=192,
            batch_size=4,
            device="cpu",
        )
        if not torch.isfinite(pred).all():
            raise ValueError("Invalid prediction")
        cm += confusion(pred.argmax(1), target)
        current.update(offset=i + 1, cm=cm.tolist())
        if (i + 1) % 20 == 0:
            write(receipt, current)
            print(folder.name, label, i + 1, flush=True)
    if current["offset"] != (120 if label == "test" else 160):
        raise ValueError("Incomplete evaluation")
    return miou(cm)


def atomic_save(path, value):
    tmp = path.with_suffix(".pending")
    torch.save(value, tmp)
    tmp.replace(path)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    return value


def checkpoint(folder, net, opt, progress):
    # One writer at a time bounds peak disk use across workers.
    import fcntl

    with (folder.parent / "save.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        atomic_save(
            folder / "resume.pt",
            dict(
                progress, net=cpu_tree(net.state_dict()), opt=cpu_tree(opt.state_dict())
            ),
        )
    print(folder.name, "saved", progress["epoch"], progress["offset"], flush=True)


def fit(net, dm, config, seed, folder, device, paused, xm):
    from flagship.geobench import EPOCHS, PATIENCE, PHYSICAL_BATCH

    opt = torch.optim.AdamW(
        net.parameters(), lr=config["lr"], weight_decay=0.01, foreach=False
    )
    step = config["batch_size"] // PHYSICAL_BATCH
    p = {
        "epoch": 0,
        "offset": 0,
        "best": -1.0,
        "stale": 0,
        "winner": None,
        "history": [],
    }
    path = folder / "resume.pt"
    if path.exists():
        p = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        net.load_state_dict(p.pop("net"))
        opt.load_state_dict(p.pop("opt"))
        xm.mark_step()
    while p["epoch"] < EPOCHS and p["stale"] < PATIENCE:
        epoch = p["epoch"]
        net.train()
        # Replay the CPU shuffle/crops/flips up to the saved optimizer boundary.
        torch.manual_seed(10000 * seed + epoch)
        loader = dm.train_dataloader()
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader):
            batch = dm.train_augmentations(batch)
            if i < p["offset"]:
                continue
            if i == p["offset"] and paused():
                checkpoint(folder, net, opt, p)
                return None
            x = batch["image"].to(device)
            y = batch["mask"].reshape(-1, 224, 224).long().to(device)
            if device.type == "xla":
                xm.set_rng_state(seed * 1000000 + epoch * 1000 + i + 1, device)
            with torch.autocast(
                "xla", dtype=torch.bfloat16, enabled=device.type == "xla"
            ):
                logits = net(x).output
            (loss(logits, y) / step).backward()
            if (i + 1) % step == 0 or i + 1 == len(loader):
                opt.step()
                opt.zero_grad(set_to_none=True)
                p["offset"] = i + 1
            xm.mark_step()
        score = evaluate(
            net, dm.val_dataloader(), device, folder, f"val-{epoch}", paused
        )
        if score is None:
            checkpoint(folder, net, opt, p)
            return None
        p["history"].append(score)
        if score > p["best"]:
            p.update(best=score, stale=0, winner=cpu_tree(net.state_dict()))
        else:
            p["stale"] += 1
        p.update(epoch=epoch + 1, offset=0)
        checkpoint(folder, net, opt, p)
        print(folder.name, "epoch", epoch + 1, "val mIoU", score, flush=True)
    for name, weights in (
        ("best.pt", p["winner"]),
        ("last.pt", cpu_tree(net.state_dict())),
    ):
        atomic_save(folder / name, weights)
    net.load_state_dict(p["winner"])
    return {
        "validation_miou": p["best"],
        "history": p["history"],
        "config": config,
        "seed": seed,
        "weights": {name: sha(folder / name) for name in ("best.pt", "last.pt")},
    }


def run(data, out, job, end):
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    from flagship.geobench import BurnData, FlagshipBurn
    from lightning import seed_everything

    torch.set_num_threads(1)
    device = xm.xla_device()
    if xr.device_type() != "TPU" or xr.world_size() != 1:
        raise RuntimeError("Need an isolated single-process TPU worker")
    print(job, "TPU", os.environ["TPU_VISIBLE_CHIPS"], device, flush=True)
    folder = out / job
    folder.mkdir(exist_ok=True)
    state = read(out / STATE)

    def paused():
        return time.monotonic() >= end or (out / "PAUSE").exists()

    if paused():
        return
    if job.startswith("champions03-"):
        from flagship.runner import make_model
        from safetensors.torch import load_file

        from openaerialai.tracks.common import restore

        model = make_model(data, "burn", range(2), "full", float("inf"))
        restore(model, load_file(str(single(INPUT, job + "/best.safetensors"))))
        score = evaluate(
            model.to(device),
            atlas_samples(data),
            device,
            folder,
            "test",
            paused,
            atlas=True,
        )
        if score is not None:
            write(
                folder / "result.json",
                {
                    "test_miou": score,
                    "weights": {},
                    "input_sha": state["atlas"][job.split("-")[1]],
                },
            )
        return
    final = job.startswith("seed-")
    key = state["selection"] if final else job
    seed = int(job.split("-")[1]) if final else 0
    cfg = state["configs"][int(key.split("-")[1])]
    seed_everything(seed)
    dm = BurnData(
        root=str(data),
        img_size=512,
        batch_size=4,
        eval_batch_size=1,
        num_workers=0,
        train_augmentations="default",
        eval_augmentations="default",
        download=False,
    )
    dm.setup("fit")
    model = FlagshipBurn(data / read(data / DATA)["file"]).to(device)
    result = fit(model, dm, cfg, seed, folder, device, paused, xm)
    if result is None:
        return
    if final:
        dm.setup("test")
        score = evaluate(model, dm.test_dataloader(), device, folder, "test", paused)
        if score is None:
            return
        result["test_miou"] = score
    write(folder / "result.json", result)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], float(sys.argv[4]))
