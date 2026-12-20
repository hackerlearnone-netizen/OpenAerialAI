"""K: classification transfer, unknown-class scores and GEO-Bench-2 multilabel probes."""

import torch
from dg.spatial import Head
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

from openaerialai.environment_gpu import _deadline_guard
from openaerialai.tracks.common import predict, restore, trainable
from openaerialai_studies.engine import SEEDS, fit
from openaerialai_studies.public import classification

from .data import load
from .models import vision
from .stages import batch, cascade, restored

MATCH = {
    "airport": "airport",
    "baseballfield": "baseball_diamond",
    "beach": "beach",
    "bridge": "bridge",
    "church": "church",
    "commercial": "commercial_area",
    "denseresidential": "dense_residential",
    "desert": "desert",
    "forest": "forest",
    "industrial": "industrial_area",
    "meadow": "meadow",
    "mediumresidential": "medium_residential",
    "mountain": "mountain",
    "parking": "parking_lot",
    "port": "harbor",
    "railwaystation": "railway_station",
    "river": "river",
    "sparseresidential": "sparse_residential",
    "stadium": "stadium",
    "storagetanks": "storage_tank",
}
UNKNOWN = ("resort", "school", "park", "center", "playground", "square")


def transfer(logits, y, labels, source):
    y = y.cpu()
    p = logits.float().cpu().softmax(1)
    table = torch.tensor([source.index(MATCH[k]) if k in MATCH else -1 for k in labels])
    mapped = table[y]
    known = mapped >= 0
    unknown = torch.tensor([labels[i] in UNKNOWN for i in y.tolist()])
    mask = known | unknown
    if not known.any() or not unknown.any():
        raise ValueError("AID coverage mismatch.")
    return dict(
        mapping=MATCH,
        known=int(known.sum()),
        unknown=int(unknown.sum()),
        excluded=int((~mask).sum()),
        accuracy_45way=float((p[known].argmax(1) == mapped[known]).float().mean()),
        unknown_classes=UNKNOWN,
        unknown_auroc=float(roc_auc_score(unknown[mask].numpy(), (1 - p[mask].amax(1)).numpy())),
    )


def aid(local, out, data, labels, deadline):
    name = load(out.parent / "I" / "summary.json")["primary"]
    source = load(out.parent / "I" / "summary.json")["labels"]
    model = restored(local, out, name, len(source), deadline)
    x, y = data["test"]
    report = transfer(predict(model, x, deadline, batch(name)), y, labels, source)
    routing = load(out.parent / "J" / "summary.json")
    models = [
        (k, model if k == name else restored(local, out, k, len(source), deadline))
        for k in routing["order"]
    ]
    experts = [
        lambda images, k=k, m=m: predict(m, images, deadline, batch(k)).softmax(1) for k, m in models
    ]
    probs, calls = cascade(x, experts, routing["thresholds"])
    routed = transfer(probs.clamp_min(1e-30).log(), y, labels, source)
    routed["calls"] = calls
    del experts, models
    features = {k: (predict(model.encoder, x, deadline, batch(name)), y) for k, (x, y) in data.items()}
    torch.manual_seed(SEEDS[0])
    probe = Head(features["train"][0].shape[1], len(labels)).cuda()
    info = fit(
        probe, features, out / "probe", deadline, seed=SEEDS[0], lr=0.003, epochs=20, calibrate=False
    )
    p = predict(probe, features["test"][0], deadline).softmax(1)
    return dict(
        encoder=name,
        without_aid_training=report,
        fixed_router_without_aid_training=routed,
        supervised_probe=classification(p, y, labels),
        fit=info,
    )


def multilabel(p, y, labels):
    y = y.cpu().bool()
    p = p.cpu().float()
    pred = p >= 0.5
    tp = (y & pred).sum(0)
    den = y.sum(0) + pred.sum(0)
    ap = {
        label: float(average_precision_score(y[:, i].numpy(), p[:, i].numpy()))
        for i, label in enumerate(labels)
        if y[:, i].any()
    }
    return dict(
        n=len(y),
        macro_ap=sum(ap.values()) / len(ap) if ap else None,
        per_class_ap=ap,
        micro_f1=float(2 * tp.sum() / den.sum().clamp_min(1)),
        macro_f1=float((2 * tp / den.clamp_min(1)).mean()),
    )


def ben(local, out, data, labels, deadline):
    from safetensors.torch import save_file

    encoder, width = vision("small", local / "small", "cuda:0", deadline)
    features = {k: (predict(encoder, x, deadline, 64), y.float()) for k, (x, y) in data.items()}
    torch.manual_seed(SEEDS[0])
    head = nn.Linear(width, len(labels)).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=0.01)
    x, y = features["train"]
    vx, vy = features["validation"]
    best = float("inf")
    for epoch in range(25):
        for idx in torch.randperm(len(x), device=x.device).split(256):
            _deadline_guard(deadline)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(head(x[idx]), y[idx])
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = float(F.binary_cross_entropy_with_logits(head(vx), vy))
        if val < best:
            best, state, chosen = val, trainable(head), epoch + 1
    restore(head, state)
    save_file(state, str(out / "probe.safetensors"))
    x, y = features["test"]
    p = predict(head, x, deadline).sigmoid()
    report = multilabel(p, y, labels)
    for key in ("country", "season"):
        groups = load(out.parent / "identity.json")["inputs"]["benv2"][key]
        report[key] = {}
        for group in sorted(set(groups)):
            ids = torch.tensor([i for i, v in enumerate(groups) if v == group], device=x.device)
            if len(ids) >= 20:
                report[key][group] = multilabel(p[ids], y[ids], labels)["micro_f1"]
    return dict(encoder="DINOv2-Small frozen RGB", epoch=chosen, val_bce=best, test=report)
