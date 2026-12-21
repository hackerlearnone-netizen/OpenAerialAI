"""Train one stage. Only validation selects an epoch. Test is evaluated once restored."""

from time import monotonic

import torch
from arena.batching import AutoBatch
from hl.checkpoint import check, train
from hl.data import load, write
from hl.seg import segment_loss
from safetensors.torch import load_file, save_file

from openaerialai.tracks.prepare import digest

from maps.runner import dataset, DetectorProbe, det_loss, SEED
from maps.evaluation import detect, segment
from maps.models import target, training
from .data import PARENTS, overlay, parent


def objective(task, z, y):
    loss = segment_loss(z, y.long())
    if task == "land":
        ce = torch.nn.functional.cross_entropy(z, y.long(), ignore_index=255, reduction="none")
        loss = loss + 0.5 * (ce * (y == 4)).mean()
    return loss


def snapshot(model, path):
    tmp = path.with_suffix(".tmp")
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(tmp))
    tmp.replace(path)
    return digest(path)


def fit(model, data, labels, task, folder, auto, deadline):
    det = task == "drone"
    x, y = data["train"]
    config = dict(
        seed=SEED,
        batch=8 if det else 16,
        epochs={"land": 6, "burn": 6, "drone": 4}[task],
        task=task,
        parent=PARENTS[task],
    )
    training(model)
    if det:
        auto.select(
            "train", DetectorProbe(model, y), x, config["batch"], lambda z, t: z, torch.empty(8), True
        )
    else:
        auto.select("train", model, x, config["batch"], lambda z, t: objective(task, z, t), y, True)
    encoder = model.backbone.body if det else model.encoder
    slow = set(encoder.parameters())
    opt = torch.optim.AdamW(
        [
            dict(
                params=[p for p in model.parameters() if p.requires_grad and (p in slow) == group], lr=lr
            )
            for group, lr in [(True, 1e-5), (False, 6e-5 if det else 0.0002)]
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
            if bool(torch.rand(()) < 0.5):
                inputs = inputs.flip(-2)
                masks = masks.flip(-2)
            return auto.backward(
                model,
                inputs,
                masks,
                torch.arange(len(ids), device=x.device),
                lambda z, t: objective(task, z, t),
                True,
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

    resume = folder / "resume.pt"
    epoch = torch.load(resume, map_location="cpu", weights_only=True)["epoch"] if resume.exists() else 0

    def validate():
        nonlocal epoch
        score = (
            detect(model, data["validation"], deadline)["mAP"]
            if det
            else segment(model, data["validation"], labels, deadline)["mean_iou"]
        )
        epoch += 1
        name = f"epoch-{epoch:02d}.safetensors"
        sha = snapshot(model, folder / name)
        write(folder / f"epoch-{epoch:02d}.json", dict(sha=sha, validation=score))
        print(task, epoch, "validation", round(score, 5), flush=True)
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


def stage(task, folder, root, ready, deadline, rate, gpu, baseline):
    start = monotonic()
    torch.manual_seed(SEED)
    bank = root / "maps-v1/data"
    extra = root / "maps23-v1/data"
    model = parent(bank, task).cuda()
    data, labels = dataset(bank, ready["original"], task, deadline)
    if labels != baseline["labels"]:
        raise ValueError("Changed label order")
    check(deadline)
    meta = folder / "fit.json"
    best = folder / "best.safetensors"
    if meta.exists():
        report = load(meta)
        if report["sha"] != digest(best):
            raise ValueError("Damaged checkpoint")
        model.load_state_dict(load_file(str(best)))
    else:
        if task == "drone":
            overlay(extra, ready, data["train"], deadline)
        auto = AutoBatch(
            extra.parent / "batch-cache" / ready["source"], task, task, "finetune", deadline
        )
        report = fit(model, data, labels, task, folder, auto, deadline)
        report["initial"] = baseline["fit"]["score"]
        if report["score"] <= report["initial"]:
            model.load_state_dict(parent(bank, task).state_dict())
            report.update(epoch=0, score=report["initial"])
        report["sha"] = snapshot(model, best)
        write(meta, report)
    check(deadline)
    test = (
        detect(model, data["test"], deadline, folder)
        if task == "drone"
        else segment(model, data["test"], labels, deadline, folder)
    )
    elapsed = monotonic() - start
    metrics = (
        ("mAP", "AP50", "AP75", "recall100")
        if task == "drone"
        else ("mean_iou", "dice", "pixel_accuracy")
    )
    delta = {k: test[k] - baseline["test"][k] for k in metrics}
    group, key = {"drone": ("per_class", "truck"), "land": ("iou", "road"), "burn": ("iou", "burned")}[
        task
    ]
    delta[key] = test[group][key] - baseline["test"][group][key]
    print(task, "change from Maps01", delta, flush=True)
    return dict(
        task=task,
        labels=labels,
        fit=report,
        test=test,
        delta=delta,
        completed_on=gpu,
        seconds_last_attempt=elapsed,
        estimated_cu_last_attempt=rate * elapsed / 3600,
    )
