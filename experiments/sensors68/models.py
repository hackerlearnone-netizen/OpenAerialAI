"""Frozen Chronos T5 embeddings and fresh spatial baselines."""

import torch
from torch import nn
from safetensors.torch import load_file
from sensors import model
from sensors02 import backbone
from sensors34.models import Normalize
from maps.data import WEIGHTS
from hl.checkpoint import check
from openaerialai.tracks.prepare import digest
from .data import REMOTE


def classifier(bank, task, kind, n):
    if kind == "moco":
        return nn.Sequential(
            backbone(bank / "moco.pth").requires_grad_(True), Normalize(), nn.Linear(2048, n)
        )
    if kind == "imagenet":
        from torchvision.models import resnet18

        name, sha = WEIGHTS["seg"]
        if digest(bank / name) != sha:
            raise ValueError("Changed ResNet18")
        net = resnet18(weights=None)
        net.load_state_dict(torch.load(bank / name, map_location="cpu", weights_only=True))
        conv = nn.Conv2d(2, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            conv.weight.copy_(net.conv1.weight.mean(1, keepdim=True).expand_as(conv.weight) * 1.5)
        net.conv1 = conv
        net.fc = nn.Linear(512, n)
        return net
    if kind in ("tiny", "small"):
        width = 256 if kind == "tiny" else 512
        return nn.Sequential(
            nn.LayerNorm(2 * width), nn.Linear(2 * width, 128), nn.GELU(), nn.Linear(128, n)
        )
    return model("sar" if task == "sar" else "temporal", kind, n)


def tokens(x):
    centers = torch.linspace(-15, 15, 4093, device=x.device)
    bounds = torch.cat([x.new_tensor([-1e20]), (centers[1:] + centers[:-1]) / 2, x.new_tensor([1e20])])
    scale = x.abs().mean(-1, keepdim=True)
    z = x / torch.where(scale > 0, scale, 1.0)
    ids = (torch.bucketize(z.contiguous(), bounds, right=True) + 2).clamp_max(4095)
    return torch.cat([ids, torch.ones_like(ids[:, :1])], 1)


def encoder(bank, kind):
    from transformers import T5Config, T5EncoderModel

    prefix = "" if kind == "tiny" else "small-"
    config = bank / (prefix + "config.json")
    weights = bank / (prefix + "model.safetensors")
    for path in (config, weights):
        if digest(path) != REMOTE[path.name][1]:
            raise ValueError("Changed Chronos files")
    net = T5EncoderModel(T5Config.from_json_file(str(config)))
    state = load_file(str(weights))
    state["encoder.embed_tokens.weight"] = state["shared.weight"]
    net.load_state_dict({k: state[k] for k in net.state_dict()})
    return net.requires_grad_(False).eval()


@torch.no_grad()
def embed(bank, kind, data, device, deadline):
    net = encoder(bank, kind).to(device)
    result = {}
    for split, (x, y) in data.items():
        parts = []
        for batch in x.split(128):
            check(deadline)
            z = net(input_ids=tokens(batch[:, 0])).last_hidden_state
            parts.append(torch.cat([z[:, :-1].mean(1), z[:, -1]], dim=1))
        result[split] = torch.cat(parts), y
    return result
