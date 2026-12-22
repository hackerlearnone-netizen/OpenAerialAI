"""Run a single specialist with recoverable optimizer and per-epoch weights."""

import torch
from hl.checkpoint import check, train
from hl.data import load, write
from maps.models import training
from safetensors.torch import load_file
from sensors02.training import atomic
from sensors913 import snapshot
from torch.nn import functional as F
from vision4 import retrieval, tracking

from openaerialai.tracks.prepare import digest

from .association import evaluate as association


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


def samples(bank, task, part):
    d = load_file(str(bank / (task + "-" + part + ".safetensors")))
    x, y = d["x"], d["y"]
    if part == "train":
        return x, y, None, None
    q = []
    g = []
    for k in y.unique():
        indices = (y == k).nonzero().flatten()
        n = 1 if task == "reid" else len(indices) // 2
        q.extend(indices[:n].tolist())
        g.extend(indices[n:].tolist())
        if task == "reid" and (d["camera"][indices[n:]] == d["camera"][indices[0]]).any():
            raise ValueError("Camera leakage")
    return x, y, torch.tensor(q), torch.tensor(g)


def vehicle(bank, device):
    state = load_file(str(bank / "vehicle.safetensors"))
    net = retrieval.Encoder(bank, "dual", state["head.weight"].shape[0])
    net.load_state_dict(state)
    return net.eval().to(device)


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
        mode = "motion" if kind == "motion" else "hybrid"
        encoder = None if mode == "motion" else vehicle(bank, device)
        net = tracking.network(mode).to(device)

        def evaluate(part):
            return association(
                net,
                clips(bank, splits[part], encoder, device, deadline) if part == "test" else val,
                kind,
                deadline,
            )

        def loss(ids):
            return F.binary_cross_entropy_with_logits(net(x[ids]).squeeze(1), y[ids], pos_weight=ratio)
    else:
        x, y, _, _ = samples(bank, task, "train")
        cfg["classes"] = int(y.max()) + 1
        net = retrieval.Encoder(bank, kind, cfg["classes"]).to(device)

        def evaluate(part):
            a, b, q, g = val if part == "validation" else samples(bank, task, part)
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
                clips(bank, splits["train"], encoder, device, deadline), mode, device, deadline
            )
            ratio = (len(y) - y.sum()) / y.sum()
            count = len(x)
            val = clips(bank, splits["validation"], encoder, device, deadline)
        else:
            count = len(x) // 4
            val = samples(bank, task, "validation")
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
        pred["source_row"] = torch.arange(len(pred["embedding"]))
        atomic(pred, path)
    write(
        folder / "result.json",
        dict(
            test=report, epoch=fit["epoch"], score=fit["score"], prediction=path.name, sha=digest(path)
        ),
    )
