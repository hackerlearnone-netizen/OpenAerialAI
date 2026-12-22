"""Shared scene and vehicle embedding models and query-to-gallery ranking."""

import torch
from hl.checkpoint import check
from hl.data import load
from maps.data import WEIGHTS
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from openaerialai.tracks.prepare import digest


class Encoder(nn.Module):
    def __init__(self, bank, kind, classes):
        super().__init__()
        name, sha = WEIGHTS["seg"]
        if digest(bank / name) != sha:
            raise ValueError("Changed pretrained weights")
        base = resnet18(weights=None)
        base.load_state_dict(torch.load(bank / name, map_location="cpu", weights_only=True))
        self.stem = nn.Sequential(*list(base.children())[:-3]).requires_grad_(False)
        self.last = base.layer4
        self.kind = kind
        self.project = nn.Linear(1024 if kind == "dual" else 512, 128)
        self.head = nn.Linear(128, classes, bias=False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, x):
        z = self.last(self.stem((x.float() / 255 - self.mean) / self.std))
        pooled = z.mean((2, 3))
        if self.kind == "gem":
            pooled = z.clamp_min(1e-6).pow(3).mean((2, 3)).pow(1 / 3)
        if self.kind == "dual":
            pooled = torch.cat([pooled, z.amax((2, 3))], 1)
        return F.normalize(self.project(pooled), dim=1)


def loss(net, x, y):
    if torch.rand(()) < 0.5:
        x = x.flip(-1)
    z = net(x)
    clf = F.cross_entropy(20 * F.linear(z, F.normalize(net.head.weight, dim=1)), y)
    same = y[:, None] == y[None]
    sim = z @ z.T
    positive = sim.masked_fill(~same, 2.0).amin(1)
    negative = sim.masked_fill(same, -2.0).amax(1)
    return clf + F.relu(0.2 + negative - positive).mean()


@torch.no_grad()
def encode(net, x, device, deadline):
    net.eval()
    out = []
    for batch in x.split(64):
        check(deadline)
        out.append(net(batch.to(device)).cpu())
    return torch.cat(out) if out else torch.empty((0, 128))


def lookup(query, gallery, k):
    """Accept 2D embedding tensors. Return gallery indices and cosine scores."""
    if k <= 0 or not len(gallery):
        raise ValueError("Empty search")
    sim = F.normalize(query, dim=1) @ F.normalize(gallery, dim=1).T
    if not torch.isfinite(sim).all():
        raise ValueError("Invalid embeddings")
    rank = torch.argsort(sim, dim=1, descending=True, stable=True)[:, :k]
    return rank, sim.gather(1, rank)


def evaluate(z, y, q, g):
    if set(q.tolist()) & set(g.tolist()):
        raise ValueError("Query leakage")
    # Shuffle the gallery independently to avoid tie advantages from class ordering.
    g = g[torch.randperm(len(g), generator=torch.Generator().manual_seed(404))]
    rank, sim = lookup(z[q], z[g], len(g))
    hits = y[g[rank]] == y[q, None]
    if not hits.any(1).all():
        raise ValueError("Missing gallery positives")
    precision = hits.float().cumsum(1) / torch.arange(1, len(g) + 1)
    ap = (precision * hits).sum(1) / hits.sum(1)
    report = dict(
        mAP=float(ap.mean()),
        rank1=float(hits[:, 0].float().mean()),
        rank5=float(hits[:, :5].any(1).float().mean()),
        queries=len(q),
        gallery=len(g),
    )
    return report, dict(
        embedding=z, labels=y, query=q, gallery=g, top20=g[rank[:, :20]], cosine=sim[:, :20]
    )


def samples(bank, task, part, seqs, deadline):
    if task == "search":
        data = load_file(str(bank / "search.safetensors"))
        mask = data["split"] == ("train", "validation", "test").index(part)
        x, y = data["x"][mask], data["y"][mask]
        width = 20
    else:
        images = []
        for seq in seqs:
            check(deadline)
            meta = load(bank / (seq + ".json"))
            idx = [i for track in meta["tracks"] for t, i in track]
            if idx:
                images.append(load_file(str(bank / (seq + ".safetensors")))["x"][idx])
        x = torch.cat(images)
        y = torch.arange(len(x) // 4).repeat_interleave(4)
        width = 4
    if part == "train":
        return x, y, None, None
    ids = torch.arange(len(y)).reshape(-1, width)
    q = 10 if task == "search" else 1
    return x, y, ids[:, :q].flatten(), ids[:, q:].flatten()
