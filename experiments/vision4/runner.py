"""Run a single specialist with recoverable optimizer and per-epoch weights."""

import torch
from hl.checkpoint import check, train
from hl.data import load, write
from maps.models import training
from safetensors.torch import load_file
from sensors02.training import atomic
from sensors913 import snapshot
from torch.nn import functional as F

from openaerialai.tracks.prepare import digest

from . import retrieval, tracking


def clips(bank, seqs, embedding, device, deadline):
    result = {}
    for seq in seqs:
        check(deadline)
        info = load(bank / (seq + ".json"))
        z = None
        if embedding is not None:
            x = load_file(str(bank / (seq + ".safetensors")))["x"]
            z = retrieval.encode(embedding, x, device, deadline).numpy()
        result[seq] = (info["events"], z)
    return result


def trial(bank, folder, task, kind, device, deadline):
    splits = load(bank / "ready.json")["splits"]
    is_track = task == "tracking"
    cfg = dict(
        task=task,
        kind=kind,
        seed=42,
        epochs=6,
        batch=512 if is_track else 8,
        lr=0.003 if is_track else 0.00015,
    )
    torch.manual_seed(cfg["seed"])
    if is_track:
        encoder = None
        if kind != "motion":
            parent = "avg" if kind == "hybrid" else "gem"
            prior = folder.parents[1] / "reid" / parent
            fit = load(prior / "fit.json")
            file = prior / "best.safetensors"
            if digest(file) != fit["sha"]:
                raise ValueError("Changed Re-ID parent")
            cfg.update(parent=parent, parent_sha=fit["sha"])
            encoder = retrieval.Encoder(bank, parent, fit["config"]["classes"])
            encoder.load_state_dict(load_file(str(file)))
            encoder.to(device).eval()
        net = tracking.network(kind).to(device)

        def evaluate(part):
            return tracking.evaluate(
                net,
                clips(bank, splits[part], encoder, device, deadline) if part == "test" else val,
                kind,
                deadline,
            )

        def loss(ids):
            return F.binary_cross_entropy_with_logits(net(x[ids]).squeeze(1), y[ids], pos_weight=ratio)
    else:
        x, y, _, _ = retrieval.samples(bank, task, "train", splits["train"], deadline)
        cfg["classes"] = int(y.max()) + 1
        net = retrieval.Encoder(bank, kind, cfg["classes"]).to(device)

        def evaluate(part):
            a, b, q, g = (
                val
                if part == "validation"
                else retrieval.samples(bank, task, part, splits[part], deadline)
            )
            return retrieval.evaluate(retrieval.encode(net, a, device, deadline), b, q, g)

        def loss(ids):
            training(net)
            idx = (ids.cpu()[:, None] * 4 + torch.arange(4)).flatten()
            return retrieval.loss(net, x[idx].to(device), y[idx].to(device))

    best = folder / "best.safetensors"
    meta = folder / "fit.json"
    if not meta.exists():
        if is_track:
            x, y = tracking.pairs(
                clips(bank, splits["train"], encoder, device, deadline), kind, device, deadline
            )
            ratio = (len(y) - y.sum()) / y.sum()
            count = len(x)
            val = clips(bank, splits["validation"], encoder, device, deadline)
        else:
            count = len(x) // 4
            val = retrieval.samples(bank, task, "validation", splits["validation"], deadline)
        opt = torch.optim.AdamW(
            [p for p in net.parameters() if p.requires_grad], lr=cfg["lr"], foreach=False
        )
        resume = folder / "resume.pt"
        epoch = (
            torch.load(resume, map_location="cpu", weights_only=True)["epoch"] if resume.exists() else 0
        )

        def validate():
            nonlocal epoch
            report, _ = evaluate("validation")
            epoch += 1
            file = folder / f"epoch-{epoch:02d}.safetensors"
            snapshot(net, file)
            write(file.with_suffix(".json"), dict(sha=digest(file), validation=report))
            print(task, kind, epoch, report, flush=True)
            return report["IDF1" if is_track else "mAP"]

        fit = train(
            net,
            opt,
            folder,
            deadline,
            config=cfg,
            count=count,
            device=device,
            loss_fn=loss,
            validate=validate,
            maximize=True,
        )
        snapshot(net, best)
        write(meta, dict(**fit, config=cfg, sha=digest(best)))
        resume.unlink(missing_ok=True)
    else:
        fit = load(meta)
        if fit["config"] != cfg or digest(best) != fit["sha"]:
            raise ValueError("Changed fit")
        net.load_state_dict(load_file(str(best)))
    report, pred = evaluate("test")
    if is_track:
        path = folder / "tracks.json"
        write(path, pred)
    else:
        path = folder / "index.safetensors"
        if task == "search":
            split = load_file(str(bank / "search.safetensors"))["split"]
            pred["source_row"] = (split == 2).nonzero().flatten()
        else:
            pred["sequence_frame_crop"] = torch.tensor(
                [
                    [int(seq[1:]), frame, index]
                    for seq in splits["test"]
                    for track in load(bank / (seq + ".json"))["tracks"]
                    for frame, index in track
                ]
            )
        atomic(pred, path)
    write(
        folder / "result.json",
        dict(
            test=report, epoch=fit["epoch"], score=fit["score"], prediction=path.name, sha=digest(path)
        ),
    )
