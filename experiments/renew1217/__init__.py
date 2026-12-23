"""Private two-domain FCOS continuation."""

import renew
import torch
from frontier import fit
from hl.data import load
from renew711 import evaluate, focus, restore
from safetensors.torch import load_file
from torch import nn

from openaerialai.tracks.prepare import digest

RECIPES = {
    "person12": ("parking", 0),
    "tiny13": ("songdo", 3),
    "truck14": ("songdo", 2),
    "shared16": ("both", None),
}
BASE = {"songdo": "small", "parking": "people"}


def build(name, paths):
    domain, _ = RECIPES[name]
    keys = list(BASE) if domain == "both" else [domain]
    nets = nn.ModuleDict({k: restore(BASE[k], paths[BASE[k]], "cpu") for k in keys})
    if domain == "both":
        nets["parking"].backbone = nets["songdo"].backbone
    return nets


def train(name, banks, paths, out, device, deadline):
    folder = out / name
    domain, preferred = RECIPES[name]
    keys = list(BASE) if domain == "both" else [domain]
    cfg = {
        "task": name,
        "parents": {k: digest(paths[BASE[k]]) for k in keys},
        "seed": 42,
        "epochs": 4,
        "batch": 2,
        "lr": 0.000035,
    }
    if (folder / "result.json").exists():
        if load(folder / "fit.json")["config"] != cfg:
            raise ValueError(name)
        return renew.verify(folder)
    data = {k: renew.read(banks[k], k, "train") for k in keys}
    count = min(len(v[1]) for v in data.values()) * len(keys)
    positive = {}
    for k, (_, rows) in data.items():
        label = preferred if preferred is not None else (0 if k == "parking" else 3)
        positive[k] = [
            i for i, r in enumerate(rows) if any(b[0] == label + 1 for b in r["boxes"])
        ]
        if not positive[k]:
            raise ValueError(k)

    def loss(nets, ids):
        total = 0
        for k in keys:
            images, targets = [], []
            label = preferred if preferred is not None else (0 if k == "parking" else 3)
            for idx in ids.tolist():
                if k != keys[idx % len(keys)]:
                    continue
                i = idx
                if domain == "both":
                    i = int(torch.randint(len(data[k][1]), ()))
                if torch.rand(()).item() < 0.35:
                    i = positive[k][int(torch.randint(len(positive[k]), ()))]
                a, b = renew.batch(data[k], torch.tensor([i]), device)
                im, t = a[0], b[0]
                if torch.rand(()).item() < 0.55:
                    im, t = focus(im, t, label)
                if torch.rand(()).item() < 0.5:
                    im = (im * (0.75 + torch.rand(()).item() * 0.5)).clamp(0, 1)
                images.append(im)
                targets.append(t)
            if images:
                total = total + sum(nets[k](images, targets).values()) * (
                    len(images) / len(ids)
                )
        return total

    def metrics(nets, part):
        reports = {
            k: evaluate(nets[k], renew.read(banks[k], k, part), device, deadline, k)
            for k in keys
        }
        score = sum(v["AP50"] for v in reports.values()) / len(keys)
        if preferred is not None:
            score = (
                score + reports[domain]["classes"][renew.LABELS[domain][preferred]]
            ) / 2
        return {"score": score, "domains": reports}

    torch.manual_seed(42)
    return fit(
        folder, cfg, lambda: build(name, paths), device, deadline, count, loss, metrics
    )


def expert(name, domain, paths, out, device):
    if name not in RECIPES:
        return restore(name, paths[name], device)
    nets = build(name, paths)
    nets.load_state_dict(load_file(str(out / name / "best.safetensors")))
    return nets[domain].to(device).eval()
