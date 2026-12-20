"""Track A: locked RGB replay, rank/seed sweep and sequential escalation."""

from itertools import product
from statistics import median
from time import monotonic
import json
import re

import torch
from safetensors.torch import load_file

from ..adaptation.models import Classifier, FAMILY, LowRank, METHODS, registry
from ..adaptation.cache import HASHES
from ..environment_gpu import _write_json_atomic
from ..landcover_suite import EXPERTS, _paired, _metrics
from ..landcover_data import LABELS, SEED
from .common import (
    DEVICE,
    prepare_job,
    deliver,
    resident,
    predict,
    evaluate,
    fit,
    metrics,
    combinations_report,
    digest,
)


def previous(root, run):
    base = root / "runs"
    if run == "auto":
        found = [p for p in base.iterdir() if (p / "summary-all-full.json").is_file()]
        if len(found) != 1:
            raise ValueError("Set RGB_RUN to the original all+full folder name in Drive.")
        return found[0]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run):
        raise ValueError("Invalid source run.")
    return base / run


def original(expert, method, previous_run, cache, deadline):
    key = expert.name
    folder = previous_run / key / method
    path = folder / "best.safetensors"
    meta = json.loads((folder / "report.json").read_text())
    ident = meta["identity"]
    if (
        ident["expert"] != key
        or ident["method"] != method
        or ident["split_hashes"] != HASHES
        or ident["labels"] != list(LABELS)
        or ident["backbone_sha256"] != EXPERTS[key].cfg.MODEL_SHA256
        or digest(path) != meta["sha256"]
    ):
        raise ValueError("Mismatched original RGB adaptation.")
    model = Classifier(
        expert, expert.loader(cache / key, torch.device(DEVICE), deadline), method, len(LABELS)
    )
    model.restore(load_file(str(path)))
    return model.to(DEVICE).eval(), meta


def ranked(expert, encoder, rank, seed):
    torch.manual_seed(seed)
    model = Classifier(expert, encoder, "lora", len(LABELS))
    for name in model.targets:
        layer = encoder.get_submodule(name)
        weight = layer.parametrizations.weight.original
        layer.parametrizations.weight[0] = LowRank(weight, rank=rank)
        layer.parametrizations.weight[0].scale = 2.0
    torch.manual_seed(seed)
    model.head.reset_parameters()
    return model


def cascade(order, thresholds, rows, get):
    """Row indices allow identical policy simulation and real conditional inference."""
    calls = {key: 0 for key in order}
    p = get(order[0], rows).clone()
    calls[order[0]] = len(rows)
    active = torch.arange(len(rows), device=rows.device)
    for i, (key, cutoff) in enumerate(zip(order[1:], thresholds), 1):
        if cutoff == 0:
            break
        if cutoff <= 1:
            active = active[p[active].amax(1) < cutoff]
        if not len(active):
            break
        p[active] = (p[active] * i + get(key, rows[active])) / (i + 1)
        calls[key] = len(active)
    return p, calls


def choose(scores, y):
    candidates = []
    for second, third in (("terra", "mobile"), ("mobile", "terra")):
        order = ("dino", second, third)
        for cutoffs in product((0.0, 0.6, 0.7, 0.8, 0.9, 0.95), repeat=2):
            p, calls = cascade(order, cutoffs, torch.arange(len(y)), lambda k, r: scores[k]["policy"][r])
            candidates.append((-int((p.argmax(1) == y).sum()), sum(calls.values()), order, cutoffs))
    return min(candidates)[2:]


def run_a(root, local, run_id, deadline, rgb_run, sweep):
    prior = previous(root, rgb_run)
    _, _, data, out = prepare_job(root, local, "A", run_id, deadline)
    data = resident(data)
    experts = registry().select(FAMILY)
    report = dict(source_run=prior.name, trials={}, selected={}, routing={})
    chosen, scores = {}, {}
    for e in experts:
        best = float("inf")
        for method in METHODS:
            model, meta = original(e, method, prior, local, deadline)
            values = evaluate(model, data, meta["temperature"], deadline)
            report["trials"][e.name + "-" + method] = metrics(values, data)
            if meta["validation_nll"] < best:
                best = meta["validation_nll"]
                chosen[e.name] = model, meta["temperature"]
                scores[e.name] = values
                report["selected"][e.name] = method
            del model
    report["combinations"] = combinations_report(scores, data)
    order, thresholds = choose(scores, data["policy"][1].cpu())
    report.update(order=order, thresholds=thresholds)
    partial, meta = original(experts[0], "partial", prior, local, deadline)
    chosen["dino_partial"] = partial, meta["temperature"]
    for split in ("test", "fresh", "external"):
        x, y = data[split]
        rows = torch.arange(len(y), device=x.device)

        def get(key, ids):
            model, temp = chosen[key]
            return (predict(model, x[ids], deadline) / temp).softmax(1)

        jobs = {
            "primary": lambda: (get("dino", rows), {"dino": len(y)}),
            "partial": lambda: (get("dino_partial", rows), {"dino": len(y)}),
            "pair": lambda: cascade(order, (1.1, 0.0), rows, get),
            "triple": lambda: cascade(order, (1.1, 1.1), rows, get),
            "cascade": lambda: cascade(order, thresholds, rows, get),
        }
        times, preds, counts = {k: [] for k in jobs}, {}, {}
        for i in range(6):
            names = list(jobs)
            for k in names[i:] + names[:i]:
                torch.cuda.synchronize()
                start = monotonic()
                p, counts[k] = jobs[k]()
                torch.cuda.synchronize()
                if i:
                    times[k].append(monotonic() - start)
                else:
                    preds[k] = p.cpu()
        report["routing"][split] = {
            k: dict(
                **_metrics(p, y.cpu(), torch),
                calls=counts[k],
                median_seconds=median(times[k]),
                seconds=times[k],
                vs_partial=_paired(p, preds["partial"], y.cpu()),
            )
            for k, p in preds.items()
        }
    _write_json_atomic(out / "replay.json", report)
    if sweep:
        report["sweep"] = {}
        for e in (experts[0], experts[2]):
            for seed in (SEED, SEED + 1, SEED + 2):
                for rank in (4, 8, 16, 32):
                    tag = f"{e.name}-r{rank}-s{seed}"
                    enc = e.loader(local / e.name, torch.device(DEVICE), deadline)
                    model = ranked(e, enc, rank, seed).to(DEVICE)
                    info = fit(
                        model, data, out, tag, deadline, 24 if e.name == "terra" else 12, 0.0005, seed
                    )
                    report["sweep"][tag] = dict(
                        fit=info,
                        metrics=metrics(evaluate(model, data, info["temperature"], deadline), data),
                    )
                    _write_json_atomic(out / "sweep.json", report["sweep"])
                    del enc, model
    deliver(out, report)
