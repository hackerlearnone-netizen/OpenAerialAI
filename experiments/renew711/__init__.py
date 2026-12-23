"""Private detector adaptation, paired fusion and transfer."""

import renew
import torch
from frontier import fit
from frontier.detection import detector
from hl.checkpoint import check
from hl.data import load
from safetensors.torch import load_file
from torch import nn

from openaerialai.tracks.prepare import digest

TASKS = {
    "small": ("dense", "songdo", 4),
    "people": ("dense", "parking", 2),
    "joint": ("pyramid", "cars", 1),
}
LABELS = {
    "songdo": renew.LABELS["songdo"],
    "parking": renew.LABELS["parking"],
    "cars": ["car"],
}


def architecture(name, parent=None):
    base, _, k = TASKS.get(name, (name, "songdo", 4))
    net = detector(base)
    if parent is not None:
        net.load_state_dict(load_file(str(parent)))
    if k != 4:
        head = net.head.classification_head
        old = head.cls_logits
        head.num_classes = k
        layer = nn.Conv2d(old.in_channels, k, 3, padding=1)
        nn.init.normal_(layer.weight, std=0.01)
        nn.init.constant_(layer.bias, -4.595)
        with torch.no_grad():
            layer.weight[-1].copy_(old.weight[0])
            layer.bias[-1].copy_(old.bias[0])
        head.cls_logits = layer
    return net


def focus(image, target, preferred):
    """Retain the selected small object, clip partial boxes and keep valid labels."""
    boxes = target["boxes"]
    h, w = image.shape[-2:]
    candidates = torch.where(target["labels"] == preferred)[0]
    if not len(candidates):
        if not len(boxes):
            return image, target
        candidates = (boxes[:, 2:] - boxes[:, :2]).prod(1).argsort()[:5]
    chosen = boxes[candidates[int(torch.randint(len(candidates), ()))]]
    center = (chosen[:2] + chosen[2:]) / 2
    cw, ch = w // 2, h // 2
    left, top = [
        max(
            0,
            min(
                dim - crop, int(float(c) - crop * (0.25 + 0.5 * torch.rand(()).item()))
            ),
        )
        for c, dim, crop in zip(center, [w, h], [cw, ch], strict=True)
    ]
    local = boxes - boxes.new_tensor([left, top] * 2)
    local[:, ::2].clamp_(0, cw)
    local[:, 1::2].clamp_(0, ch)
    keep = ((local[:, 2:] - local[:, :2]) >= 1).all(1)
    return image[:, top : top + ch, left : left + cw], {
        "boxes": local[keep],
        "labels": target["labels"][keep],
    }


def cars(rows, domain):
    cls = LABELS[domain].index("car") + 1
    return [{"boxes": [[1, *b[1:]] for b in r["boxes"] if b[0] == cls]} for r in rows]


def dataset(banks, domain, part):
    x, y = renew.read(banks[domain], domain, part)
    return x, y


@torch.no_grad()
def evaluate(net, data, device, deadline, domain, car_only=False):
    x, y = data
    preds = []
    for batch in x.split(2):
        check(deadline)
        for d in net(batch.to(device).float() / 255):
            boxes = d["boxes"]
            valid = (
                torch.isfinite(boxes).all(1)
                & (boxes[:, 2:] > boxes[:, :2]).all(1)
                & torch.isfinite(d["scores"])
            )
            if car_only:
                valid &= d["labels"] == LABELS[domain].index("car")
            preds.append(
                {
                    "boxes": boxes[valid].cpu().tolist(),
                    "scores": d["scores"][valid].cpu().tolist(),
                    "labels": (
                        [1] * int(valid.sum())
                        if car_only
                        else (d["labels"][valid] + 1).cpu().tolist()
                    ),
                }
            )
    result = renew.ap50(y, preds, False)
    names = ["car"] if car_only else LABELS[domain]
    ap = dict(zip(names, list(result["per_class"].values())[: len(names)], strict=True))
    return {"AP50": result["mean"], "classes": ap, "images": len(x)}


def train(banks, out, name, parent, device, deadline):
    _base, domain, _ = TASKS[name]
    domains = ["songdo", "parking"] if domain == "cars" else [domain]
    folder = out / name
    cfg = {
        "task": name,
        "initialization": "renew36",
        "parent": digest(parent),
        "data": {k: digest(banks[k] / "ready.json") for k in domains},
        "epochs": 5,
        "batch": 2,
        "seed": 42,
        "lr": 0.00008,
        "labels": LABELS[domain],
    }
    if (folder / "result.json").exists():
        if load(folder / "fit.json")["config"] != cfg:
            raise ValueError("Changed training input")
        return renew.verify(folder)
    data = {}
    for key in domains:
        x, y = dataset(banks, key, "train")
        data[key] = (x, cars(y, key) if domain == "cars" else y)
    count = max(len(y) for _, y in data.values())
    if domain == "cars":
        count = 2 * min(len(y) for _, y in data.values())

    def loss(net, ids):
        images, targets = [], []
        for idx in ids.tolist():
            key = domains[idx % len(domains)]
            pair = data[key]
            pos = idx // len(domains)
            if domain == "cars":
                pos = int(torch.randint(len(pair[0]), ()))
            a, b = renew.batch(pair, torch.tensor([pos]), device)
            image, target = a[0], b[0]
            if torch.rand(()).item() < 0.65:
                image, target = focus(image, target, 3 if name == "small" else 0)
            images.append(image)
            targets.append(target)
        return sum(net(images, targets).values())

    def metrics(net, part):
        results = {}
        for key in domains:
            x, y = dataset(banks, key, part)
            if domain == "cars":
                y = cars(y, key)
            results[key] = evaluate(net, (x, y), device, deadline, domain)
            del x, y
        if domain == "cars":
            a, b = [r["AP50"] for r in results.values()]
            score = 2 * a * b / max(a + b, 1e-8)
        else:
            m = results[domain]
            target = "motorcycle" if name == "small" else "person"
            score = 0.5 * m["AP50"] + 0.5 * m["classes"][target]
        return {"score": score, "domains": results}

    torch.manual_seed(42)
    return fit(
        folder,
        cfg,
        lambda: architecture(name, parent),
        device,
        deadline,
        count,
        loss,
        metrics,
    )


def restore(name, path, device):
    net = architecture(name)
    net.load_state_dict(load_file(str(path)))
    return net.to(device).eval()


def transfer(banks, out, weights, device, deadline):
    result = {}
    for name, domain in [("dense", "parking"), ("people", "songdo")]:
        check(deadline)
        net = restore(name, weights[name], device)
        x, y = dataset(banks, domain, "test")
        origin = "songdo" if name == "dense" else "parking"
        result[name + "_on_" + domain] = evaluate(
            net, (x, cars(y, domain)), device, deadline, origin, True
        )
        del x, y, net
    return result
