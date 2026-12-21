"""Train one stage. Only validation selects an epoch. Test is evaluated once restored."""

from hashlib import sha256
from time import monotonic

import torch
from arena.batching import AutoBatch
from hl.checkpoint import check, train
from hl.data import LAND, load, write
from hl.seg import segment_loss
from safetensors.torch import load_file, save_file
from torch import nn

from openaerialai.tracks.common import resident, restore, trainable
from openaerialai.tracks.prepare import digest, read
from openaerialai_studies.public import SPLITS

from .data import HEIGHT, OBJECTS, WIDTH
from .evaluation import detect, segment
from .models import build, target, training

SEED = 20261221


def dataset(bank, ready, task, deadline):
    splits = {}
    for part in SPLITS:
        check(deadline)
        if task == "burn":
            splits[part] = read(
                bank.parents[1] / "hl-v1" / "data", "burn_" + part, ready[task]["files"][part]
            )
            continue
        manifest = bank / f"{task}_{part}.json"
        if digest(manifest) != ready[task][part]["manifest"]:
            raise ValueError("Changed split " + part)
        info = load(manifest)
        if task == "land":
            splits[part] = read(bank, "land_" + part, info["sha"])
        else:
            path = bank / info["file"]
            checksum = sha256()
            n = len(info["rows"])
            if path.stat().st_size != n * 3 * HEIGHT * WIDTH:
                raise ValueError("Invalid tensor length")
            images = torch.empty(n, 3, HEIGHT, WIDTH, dtype=torch.uint8, device="cuda")
            with path.open("rb") as f:
                for chunk in images.split(32):
                    check(deadline)
                    buf = bytearray(chunk.numel())
                    if f.readinto(buf) != len(buf):
                        raise EOFError(path)
                    checksum.update(buf)
                    chunk.copy_(torch.frombuffer(buf, dtype=torch.uint8).view_as(chunk))
            if checksum.hexdigest() != info["sha"]:
                raise ValueError("Damaged images")
            splits[part] = (images, info["rows"])
        print("Loaded", task, part, flush=True)
    if task == "drone":
        return splits, OBJECTS
    return resident(splits), LAND if task == "land" else ready["burn"]["labels"]


def det_loss(model, x, targets):
    with torch.autocast("cuda", enabled=False):
        return sum(model(x.float() / 255, targets).values())


class DetectorProbe(nn.Module):
    def __init__(self, model, rows):
        super().__init__()
        self.model = model
        self.rows = rows

    def forward(self, x):
        return det_loss(self.model, x, [target(row, x.device) for row in self.rows[: len(x)]])


def fit(model, data, labels, task, folder, auto, deadline):
    det = task == "drone"
    x, y = data["train"]
    config = dict(
        seed=SEED, batch=8 if det else 16, epochs={"land": 12, "burn": 18, "drone": 6}[task], task=task
    )
    training(model)
    if det:
        auto.select(
            "train", DetectorProbe(model, y), x, config["batch"], lambda z, t: z, torch.empty(8), True
        )
    else:
        auto.select("train", model, x, config["batch"], lambda z, t: segment_loss(z, t.long()), y, True)
    encoder = model.backbone.body if det else model.encoder
    slow = set(encoder.parameters())
    opt = torch.optim.AdamW(
        [
            dict(
                params=[p for p in model.parameters() if p.requires_grad and (p in slow) == group], lr=lr
            )
            for group, lr in [(True, 3e-5), (False, 2e-4 if det else 0.001)]
        ],
        foreach=False,
    )

    def backward(ids):
        flip = bool(torch.rand(()) < 0.5)
        inputs = x[ids]
        if flip:
            inputs = inputs.flip(-1)
        if not det:
            masks = y[ids].long()
            if flip:
                masks = masks.flip(-1)
            return auto.backward(
                model, inputs, masks, torch.arange(len(ids), device=x.device), segment_loss, True
            )
        targets = [target(y[i], x.device, flip) for i in ids.tolist()]
        rng = torch.cuda.get_rng_state() if x.is_cuda else None
        cpu_rng = torch.get_rng_state()

        def work(size):
            if rng is not None:
                torch.cuda.set_rng_state(rng)
            torch.set_rng_state(cpu_rng)
            value = 0.0
            for start in range(0, len(ids), size):
                check(deadline)
                batch = inputs[start : start + size]
                loss = det_loss(model, batch, targets[start : start + size]) * (len(batch) / len(ids))
                loss.backward()
                value = value + loss.detach()
            return value

        return auto.execute("train", model, work)

    def validate():
        score = (
            detect(model, data["validation"], deadline)["mAP"]
            if det
            else segment(model, data["validation"], labels, deadline)["mean_iou"]
        )
        print(task, "validation", round(score, 5), flush=True)
        training(model)
        return score

    result = train(
        model,
        opt,
        folder,
        deadline,
        config=config,
        count=len(x),
        device=x.device,
        loss_fn=None,
        backward_step=backward,
        validate=validate,
        maximize=True,
    )
    return dict(result, config=config, batch_profile=auto.report)


def stage(task, folder, bank, ready, deadline, rate, gpu):
    start = monotonic()
    torch.manual_seed(SEED)
    model = build(task, bank).cuda()
    data, labels = dataset(bank, ready, task, deadline)
    check(deadline)
    meta = folder / "fit.json"
    best = folder / "best.safetensors"
    if meta.exists():
        report = load(meta)
        if report["sha"] != digest(best):
            raise ValueError("Damaged checkpoint")
        restore(model, load_file(str(best)))
    else:
        auto = AutoBatch(bank.parent / "batch-cache" / ready["source"], task, task, "finetune", deadline)
        report = fit(model, data, labels, task, folder, auto, deadline)
        tmp = best.with_suffix(".tmp")
        save_file(trainable(model), str(tmp))
        tmp.replace(best)
        report.update(sha=digest(best))
        write(meta, report)
    (folder / "resume.pt").unlink(missing_ok=True)
    check(deadline)
    test = (
        detect(model, data["test"], deadline, folder)
        if task == "drone"
        else segment(model, data["test"], labels, deadline, folder)
    )
    elapsed = monotonic() - start
    return dict(
        task=task,
        labels=labels,
        fit=report,
        test=test,
        completed_on=gpu,
        seconds_last_attempt=elapsed,
        estimated_cu_last_attempt=rate * elapsed / 3600,
    )
