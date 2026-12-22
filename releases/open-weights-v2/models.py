"""Small trainable specialists with no running-statistic buffers."""

import torch
from torch import nn

EXPERTS = {
    "sar": ("cnn", "residual", "dilated"),
    "thermal": ("cnn", "residual", "dilated"),
    "temporal": ("conv1d", "gru", "transformer"),
}


class Block(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        d = 2 if kind == "dilated" else 1
        self.net = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=d, dilation=d, bias=False),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
        self.skip = kind == "residual"

    def forward(self, x):
        y = self.net(x)
        return x + y if self.skip else y


class Sequence(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "gru":
            self.encoder = nn.GRU(1, 48, batch_first=True, bidirectional=True)
        else:
            self.project = nn.Linear(1, 96)
            self.position = nn.Parameter(torch.randn(1, 46, 96) * 0.02)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(96, 4, 192, batch_first=True), 2
            )

    def forward(self, x):
        x = x.transpose(1, 2)
        if self.kind == "gru":
            _, h = self.encoder(x)
            return torch.cat((h[0], h[1]), 1)
        return self.encoder(self.project(x) + self.position).mean(1)


def model(task, kind, classes):
    if kind not in EXPERTS[task]:
        raise ValueError("Unknown expert")
    if task == "temporal":
        body = (
            Sequence(kind)
            if kind != "conv1d"
            else nn.Sequential(
                nn.Conv1d(1, 48, 5, padding=2),
                nn.GELU(),
                nn.Conv1d(48, 96, 5, padding=2),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(6),
                nn.Flatten(),
                nn.Linear(576, 96),
                nn.GELU(),
            )
        )
    else:
        channels = 2 if task == "sar" else 1
        layers = []
        for width in (24, 48, 96):
            stride = 4 if task == "thermal" and width == 24 else 2
            layers.extend(
                [
                    nn.Conv2d(channels, width, 5, stride=stride, padding=2, bias=False),
                    nn.GroupNorm(8, width),
                    nn.GELU(),
                    Block(width, kind),
                ]
            )
            channels = width
        body = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    return nn.Sequential(body, nn.Linear(96, classes))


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


class Recurrent(torch.nn.Module):
    def __init__(self, n, hybrid):
        super().__init__()
        nn = torch.nn
        self.front = (
            nn.Sequential(nn.Conv1d(10, 48, 3, padding=1), nn.GELU()) if hybrid else nn.Identity()
        )
        self.gru = nn.GRU(48 if hybrid else 10, 64, batch_first=True, bidirectional=True)
        self.head = nn.Linear(128, n)

    def forward(self, x):
        z, _ = self.gru(self.front(x).transpose(1, 2).contiguous())
        return self.head(z.mean(1))


def tokens(x):
    centers = torch.linspace(-15, 15, 4093, device=x.device)
    bounds = torch.cat([x.new_tensor([-1e20]), (centers[1:] + centers[:-1]) / 2, x.new_tensor([1e20])])
    scale = x.abs().mean(-1, keepdim=True)
    z = x / torch.where(scale > 0, scale, 1.0)
    ids = (torch.bucketize(z.contiguous(), bounds, right=True) + 2).clamp_max(4095)
    return torch.cat([ids, torch.ones_like(ids[:, :1])], 1)


class Temporal(nn.Module):
    def __init__(self, kind, n, c):
        super().__init__()
        self.encoder = t5(kind)
        self.encoder.encoder.block[-1].requires_grad_(True)
        self.encoder.encoder.final_layer_norm.requires_grad_(True)
        self.head = chrono_head(kind, n)
        self.channels = nn.Parameter(torch.zeros(c))

    def forward(self, x):
        # Each band is tokenized along time. Combine embeddings with learned band weights.
        b, c, t = x.shape
        z = self.encoder(input_ids=tokens(x.reshape(b * c, t))).last_hidden_state
        z = torch.cat([z[:, :-1].mean(1), z[:, -1]], 1).view(b, c, -1)
        return self.head((z * self.channels.softmax(0)[None, :, None]).sum(1))


def tcn(c, n):
    return nn.Sequential(
            nn.Conv1d(c, 64, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 96, 5, padding=4, dilation=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(5),
            nn.Flatten(),
            nn.Linear(480, n),
        )


def t5(kind):
    from transformers import T5Config, T5EncoderModel

    width, layers = (256, 4) if kind == "tiny" else (512, 6)
    config = T5Config(vocab_size=4096, d_model=width, d_ff=4 * width, d_kv=64,
                      num_heads=width // 64, num_layers=layers, decoder_start_token_id=0,
                      initializer_factor=0.05, n_positions=512)
    return T5EncoderModel(config)


def chrono_head(kind, n):
    width = 256 if kind == "tiny" else 512
    return nn.Sequential(
        nn.LayerNorm(2 * width), nn.Linear(2 * width, 128), nn.GELU(), nn.Linear(128, n)
    )


class FrozenChronos(nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, x):
        z = self.encoder(input_ids=tokens(x[:, 0])).last_hidden_state
        return self.head(torch.cat([z[:, :-1].mean(1), z[:, -1]], 1))


class Normalize(nn.Module):
    def forward(self, x):
        return nn.functional.normalize(x, dim=1)


def radar():
    from torchvision.models import resnet50

    net = resnet50(weights=None)
    net.conv1 = nn.Conv2d(2, 64, 7, 2, 3, bias=False)
    net.fc = nn.Identity()
    return net


def architecture(record):
    task, kind = record["task"], record["kind"]
    n = len(record["labels"])
    if kind == "moco":
        if record["head_only"]:
            return nn.Linear(2048, n)
        return nn.Sequential(radar(), Normalize(), nn.Linear(2048, n))
    if kind in ("tiny", "small"):
        if record["head_only"]:
            return chrono_head(kind, n)
        return Temporal(kind, n, record["shape"][0])
    if task == "lidar":
        return Points(kind)
    if kind == "tcn":
        return tcn(record["shape"][0], n)
    if task == "multi":
        return Recurrent(n, kind == "hybrid")
    return model("temporal" if task in ("crop", "breizh") else task, kind, n)
