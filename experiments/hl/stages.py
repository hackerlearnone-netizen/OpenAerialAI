"""H through J. Validation alone chooses checkpoints, experts and routing thresholds."""

import itertools
from statistics import median
from time import monotonic

import torch
from dg.spatial import Head
from safetensors.torch import load_file
from torch.nn import functional as F

from openaerialai.tracks.common import restore
from openaerialai.tracks.prepare import digest
from openaerialai_studies.engine import SEEDS, statistics
from openaerialai_studies.public import classification

from .checkpoint import fit, predict
from .data import load, write
from .models import scene, terra

H = {
    "lora8": (0, 112, False),
    "last2": (2, 112, False),
    "last4": (4, 112, False),
    "last6": (6, 112, False),
    "aug2": (2, 112, True),
    "aug2-224": (2, 224, True),
}
I = ("small-lora", "base-lora", "large-lora", "base-partial", "remote-frozen", "geo-frozen")


def resume(folder, build, run):
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "result.json"
    if not file.exists():
        model = build()
        result = run(model)
        write(file, result)
    return load(file)


def optimize(local, out, data, labels, deadline):
    def trial(name, seed):
        depth, size, aug = H[name]
        folder = out / f"{name}-{seed}"

        def run(model):
            meta = fit(
                model,
                data,
                folder,
                deadline,
                seed=seed,
                lr=1e-5 if depth else 3e-4,
                epochs=6,
                batch=16 if size == 224 else 32,
                aug=aug,
                calibrate=False,
            )
            p = predict(model, data["test"][0], deadline, 16).softmax(1)
            y = data["test"][1]
            test = classification(p, y, labels)
            confidence, pred = p.max(1)
            bins = (confidence * 10).long().clamp_max(9)
            test["ece10"] = sum(
                float((confidence[bins == i] - (pred == y)[bins == i].float()).sum().abs())
                for i in range(10)
            ) / len(y)
            return dict(fit=meta, test=test)

        return resume(folder, lambda: terra(local, depth, size, seed), run)

    panel = {name: trial(name, SEEDS[0]) for name in H}
    name = min(panel, key=lambda k: panel[k]["fit"]["validation_nll"])
    rows = [panel[name]] + [trial(name, s) for s in SEEDS[1:3]]
    return dict(
        selected=name,
        screen=panel,
        replicates=rows,
        accuracy=statistics([{"test": r["test"]} for r in rows])["test"],
    )


def batch(name):
    return 16 if name.startswith("large") else 32


def aerial(local, out, data, labels, deadline):
    panel = {}
    seed = SEEDS[0]
    for name in I:
        folder = out / name

        def train(model):
            size = batch(name)
            source = data
            if name.endswith("frozen"):
                source = {
                    k: (predict(model.encoder, x, deadline, size), y) for k, (x, y) in data.items()
                }
                probe = Head(model.head.in_features, len(labels)).cuda()
                probe.head = model.head
            else:
                probe = model
            meta = fit(
                probe,
                source,
                folder,
                deadline,
                seed=seed,
                lr=1e-5 if name.endswith("partial") else 5e-4,
                epochs=6,
                batch=size,
                calibrate=False,
            )
            x, y = source["test"]
            return dict(
                fit=meta, test=classification(predict(probe, x, deadline, size).softmax(1), y, labels)
            )

        panel[name] = resume(folder, lambda: scene(local, name, len(labels), seed, deadline), train)
    return dict(panel=panel, primary=min(panel, key=lambda k: panel[k]["fit"]["validation_nll"]))


def restored(local, out, name, n, deadline):
    folder = out.parent / "I" / name
    model = scene(local, name, n, SEEDS[0], deadline)
    file = folder / "best.safetensors"
    if digest(file) != load(folder / "result.json")["fit"]["sha256"]:
        raise ValueError("Changed I weights.")
    restore(model, load_file(str(file)))
    return model.eval()


def cascade(x, experts, thresholds):
    p = experts[0](x)
    active = torch.arange(len(x), device=x.device)
    calls = [len(x)]
    for i, t in enumerate(thresholds, 1):
        active = active[p[active].amax(1) < t]
        calls.append(len(active))
        if len(active):
            p[active] = (i * p[active] + experts[i](x[active])) / (i + 1)
    return p, calls


def choose(preds, y):
    def loss(p):
        return float(F.nll_loss(p.clamp_min(1e-12).log(), y))

    names = [min(preds, key=lambda k: loss(preds[k]))]
    while len(names) < min(3, len(preds)):
        current = sum(preds[n] for n in names)
        names.append(
            min(
                (k for k in preds if k not in names),
                key=lambda k: loss((current + preds[k]) / (len(names) + 1)),
            )
        )
    ids = torch.arange(len(y))
    experts = [lambda x, k=k: preds[k][x] for k in names]

    def score(ts):
        p, calls = cascade(ids, experts, ts)
        return (-int((p.argmax(1) == y).sum()), sum(calls), loss(p))

    ts = min(
        itertools.product((0.0, 0.5, 0.7, 0.85, 0.95, 0.99, 1.01), repeat=len(names) - 1), key=score
    )
    return names, ts


def route(local, out, data, labels, deadline):
    vx, vy = data["validation"]
    preds = {}
    for name in I:
        model = restored(local, out, name, len(labels), deadline)
        preds[name] = predict(model, vx, deadline, batch(name)).softmax(1).cpu()
        del model
    names, ts = choose(preds, vy.cpu())
    models = [restored(local, out, k, len(labels), deadline) for k in names]
    experts = [
        lambda x, k=k, m=m: predict(m, x, deadline, batch(k)).softmax(1) for k, m in zip(names, models)
    ]
    x, y = data["test"]
    results = {}
    for method, thresholds in (("single", ()), ("conditional", ts), ("all", (1.01, 1.01))):
        times = []
        torch.cuda.reset_peak_memory_stats()
        for _ in range(4):
            torch.cuda.synchronize()
            start = monotonic()
            p, calls = cascade(x, experts, thresholds)
            torch.cuda.synchronize()
            times.append(monotonic() - start)
        results[method] = dict(
            test=classification(p, y, labels),
            calls=calls,
            seconds_per_1000=1000 * median(times[1:]) / len(y),
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
    return dict(order=names, thresholds=ts, methods=results)
