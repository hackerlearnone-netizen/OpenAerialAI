"""Source-specific architectures for Router V3."""

import torch
from safetensors.torch import load_file
from sensors import model
from sensors34 import detector
from sensors68.models import classifier, encoder, tokens
from torch import nn

from .data import IMAGENET


class Points(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.local = nn.Sequential(
            nn.Conv1d(5, 32, 1), nn.GroupNorm(4, 32), nn.GELU(), nn.Conv1d(32, 48, 1), nn.GELU()
        )
        if kind == "attention":
            self.attn = nn.Conv1d(48, 1, 1)
        self.head = nn.Sequential(
            nn.Linear(48 * (3 if kind == "multiscale" else 2), 64), nn.GELU(), nn.Linear(64, 2)
        )

    def forward(self, x):
        z = self.local(x)
        pools = [z.amax(-1)]
        if self.kind == "multiscale":
            pools.extend([z[:, :, :16].amax(-1), z[:, :, :48].amax(-1)])
        elif self.kind == "attention":
            pools.append((self.attn(z).softmax(-1) * z).sum(-1))
        else:
            pools.append(z.mean(-1))
        return self.head(torch.cat(pools, 1))


class Contrast(nn.Module):
    def forward(self, x):
        std, mean = torch.std_mean(x, dim=(-2, -1), keepdim=True)
        return (x - mean) / std.clamp_min(1e-4)


class Temporal(nn.Module):
    def __init__(self, bank, kind, n, c, seed):
        super().__init__()
        self.encoder = encoder(bank, kind)
        self.encoder.encoder.block[-1].requires_grad_(True)
        self.encoder.encoder.final_layer_norm.requires_grad_(True)
        self.head = classifier(bank, "crop", kind, n)
        if c == 1:
            self.head.load_state_dict(load_file(str(bank / f"{seed}-crop-{kind}.safetensors")))
        self.channels = nn.Parameter(torch.zeros(c))

    def forward(self, x):
        # Each band is tokenized along time. Combine embeddings with learned band weights.
        b, c, t = x.shape
        z = self.encoder(input_ids=tokens(x.reshape(b * c, t))).last_hidden_state
        z = torch.cat([z[:, :-1].mean(1), z[:, -1]], 1).view(b, c, -1)
        return self.head((z * self.channels.softmax(0)[None, :, None]).sum(1))


def build(bank, task, kind, seed, n):
    if task == "detection":
        net = detector(bank)
        net.load_state_dict(load_file(str(bank / f"{seed}-detection-frcnn.safetensors")))
        net.transform.min_size = (512,)
        net.transform.max_size = 640
        return net
    if task == "lidar":
        return Points(kind)
    if task == "pan":
        return nn.Sequential(
            Contrast() if kind != "raw" else nn.Identity(),
            model("thermal", "dilated" if kind == "dilated" else "cnn", 3),
        )
    if task == "sar":
        if kind == "imagenet":
            net = classifier(bank, task, kind, n)
            net.load_state_dict(load_file(str(bank / f"{seed}-sar-imagenet.safetensors")))
            return net
        from torchvision.models import efficientnet_b0, mobilenet_v3_small

        net = (mobilenet_v3_small if kind == "mobile" else efficientnet_b0)(weights=None)
        net.load_state_dict(torch.load(bank / IMAGENET[kind], map_location="cpu", weights_only=True))
        layer = net.features[0][0]
        conv = nn.Conv2d(
            2, layer.out_channels, layer.kernel_size, layer.stride, layer.padding, bias=False
        )
        with torch.no_grad():
            conv.weight.copy_(layer.weight.mean(1, keepdim=True).expand_as(conv.weight) * 1.5)
        net.features[0][0] = conv
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, n)
        return net
    c = 1 if task == "crop" else 10
    if kind == "tcn":
        return nn.Sequential(
            nn.Conv1d(c, 64, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 96, 5, padding=4, dilation=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(5),
            nn.Flatten(),
            nn.Linear(480, n),
        )
    return Temporal(bank, kind, n, c, seed)
