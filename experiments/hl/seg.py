"""L: multiclass aerial segmentation and six-band burn scars."""

import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from openaerialai.environment_gpu import _deadline_guard
from openaerialai.tracks.common import autocast, restore, trainable
from openaerialai_studies.engine import SEEDS


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.GroupNorm(4, b),
        nn.GELU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.GroupNorm(4, b),
        nn.GELU(),
    )


class UNet(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        self.down1 = block(channels, 24)
        self.down2 = block(24, 48)
        self.center = block(48, 96)
        self.up2 = block(144, 48)
        self.up1 = block(72, 24)
        self.head = nn.Conv2d(24, classes, 1)

    def forward(self, x):
        a = self.down1(x)
        b = self.down2(F.max_pool2d(a, 2))
        c = self.center(F.max_pool2d(b, 2))
        d = self.up2(torch.cat([b, F.interpolate(c, size=b.shape[-2:])], 1))
        return self.head(self.up1(torch.cat([a, F.interpolate(d, size=a.shape[-2:])], 1)))


def segment_loss(logits, y):
    valid = y != 255
    true = F.one_hot(y.masked_fill(~valid, 0), logits.shape[1]).movedim(-1, 1).float() * valid[:, None]
    probs = logits.softmax(1) * valid[:, None]
    axes = (0, 2, 3)
    dice = (2 * (true * probs).sum(axes) + 1) / ((true + probs).sum(axes) + 1)
    ce = F.cross_entropy(logits, y, ignore_index=255, reduction="sum") / valid.sum().clamp_min(1)
    return ce + 1 - dice.mean()


def confusion(pred, y, n):
    valid = y != 255
    return torch.bincount(n * y[valid].long() + pred[valid], minlength=n * n).reshape(n, n)


def metrics(cm, labels):
    cm = cm.cpu().double()
    hits = cm.diag()
    total = cm.sum(0) + cm.sum(1)
    keep = total > 0
    if not keep.any():
        raise ValueError("No labeled pixels.")
    iou = hits / (total - hits).clamp_min(1)
    return dict(
        mean_iou=float(iou[keep].mean()),
        dice=float((2 * hits / total.clamp_min(1))[keep].mean()),
        pixel_accuracy=float(hits.sum() / cm.sum()),
        iou={label: float(iou[i]) if keep[i] else None for i, label in enumerate(labels)},
        predicted_fraction=dict(zip(labels, (cm.sum(0) / cm.sum()).tolist())),
        confusion=cm.long().tolist(),
    )


def segment(local, out, data, labels, deadline):
    torch.manual_seed(SEEDS[0])
    x, y = data["train"]
    n = len(labels)
    net = UNet(x.shape[1], n).to(x.device)
    scale = 255 if n == 5 else 1

    def norm(a):
        return (a.float() / scale - mean) / std

    std, mean = torch.std_mean(x.float() / scale, dim=(0, 2, 3), keepdim=True)
    std = std.clamp_min(1e-4)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)

    @torch.no_grad()
    def evaluate(split):
        net.eval()
        images, masks = data[split]
        cm = torch.zeros(n, n, dtype=torch.long, device=x.device)
        for i in range(0, len(images), 8):
            _deadline_guard(deadline)
            with autocast(x):
                p = net(norm(images[i : i + 8])).argmax(1)
            cm += confusion(p, masks[i : i + 8], n)
            if i == 0 and split == "test":
                Image.fromarray(p[0].byte().cpu().numpy()).save(out / "prediction_ids.png")
        return metrics(cm, labels)

    best = -1
    history = []
    for epoch in range(24 if n == 5 else 14):
        net.train()
        for ids in torch.randperm(len(x), device=x.device).split(8):
            _deadline_guard(deadline)
            a, b = norm(x[ids]), y[ids].long()
            k = int(torch.randint(4, ()))
            a, b = torch.rot90(a, k, (-2, -1)), torch.rot90(b, k, (-2, -1))
            if torch.rand(()) < 0.5:
                a, b = a.flip(-1), b.flip(-1)
            opt.zero_grad(set_to_none=True)
            with autocast(x):
                logits = net(a)
            loss = segment_loss(logits.float(), b)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        val = evaluate("validation")["mean_iou"]
        history.append(val)
        if val > best:
            best, state, chosen = val, trainable(net), epoch + 1
        print(out.name, epoch + 1, "mIoU", round(val, 4), flush=True)
    restore(net, state)
    save_file(state, str(out / "unet.safetensors"))
    return dict(
        epoch=chosen,
        validation_iou=history,
        mean=mean.flatten().tolist(),
        std=std.flatten().tolist(),
        scale=scale,
        test=evaluate("test"),
    )
