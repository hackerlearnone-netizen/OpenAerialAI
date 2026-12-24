"""Pixel-only evaluation candidate. No dataset IDs, file names or answers in predict()."""

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch.nn import functional as F

RGB = ("eurosat", "aid", "ucmerced", "resisc45")
BURN = "burn"
PANELS = (*RGB, BURN)


@dataclass
class Answer:
    family: str | None
    value: str | torch.Tensor | None
    calls: tuple[str, ...] = ()
    confidence: float | None = None


def canonical(image):
    if (
        not isinstance(image, torch.Tensor)
        or image.ndim != 3
        or min(image.shape[-2:]) < 32
    ):
        return None
    if image.shape[0] == 3 and image.dtype == torch.uint8:
        return F.interpolate(
            image[None].float(), 224, mode="bilinear", align_corners=False
        )[0]
    if (
        image.shape == (6, 224, 224)
        and image.is_floating_point()
        and torch.isfinite(image).all()
    ):
        return image.float()
    return None


class Gate:
    """Balanced training exemplars. At least four of seven neighbors must agree."""

    def __init__(self, encoder, bank):
        if (
            bank.ndim != 3
            or bank.size(0) != len(RGB)
            or bank.size(1) < 7
            or not torch.isfinite(bank).all()
        ):
            raise ValueError("Invalid training reference bank")
        self.encoder = encoder
        self.bank = F.normalize(bank.float(), dim=-1)

    def __call__(self, images):
        z = F.normalize(self.encoder(images).float(), dim=-1)
        sim = z @ self.bank.flatten(0, 1).T
        ids = sim.topk(7, dim=1).indices // self.bank.size(1)
        votes = F.one_hot(ids, len(RGB)).sum(1)
        count, index = votes.max(1)
        return [
            RGB[k] if n >= 4 and ok else None
            for k, n, ok in zip(
                index.tolist(),
                count.tolist(),
                torch.isfinite(z).all(1).tolist(),
                strict=True,
            )
        ]


class Auto:
    def __init__(self, gate, experts, policies, labels, device):
        self.gate = gate
        self.experts = experts
        self.policies = policies
        self.labels = labels
        self.device = device

    def _family(self, key, images, single):
        p = self.policies[key]
        order = [p["baseline"]] if single else p["order"]
        if key == BURN:
            logits = self.experts[key, order[0]](images)
            masks = logits.argmax(1).cpu()
            return [
                Answer(key, m, (order[0],)) if ok else Answer(None, None, (order[0],))
                for m, ok in zip(
                    masks,
                    torch.isfinite(logits).flatten(1).all(1).tolist(),
                    strict=True,
                )
            ]
        # Execute conditional branches only for unresolved images.
        ids = torch.arange(len(images), device=images.device)
        scores = torch.zeros(len(images), len(self.labels[key]), device=images.device)
        history = [[] for _ in images]
        for i, name in enumerate(order):
            if i:
                ids = ids[scores[ids].amax(1) < p["thresholds"][i - 1]]
                if not len(ids):
                    break
            logits = self.experts[key, name](images[ids])
            scores[ids] = (scores[ids] * i + logits.float().softmax(1)) / (i + 1)
            for j in ids.tolist():
                history[j].append(name)
        confidence, chosen = scores.max(1)
        return [
            Answer(key, self.labels[key][k], tuple(trace), c)
            if 0 <= c <= 1
            else Answer(None, None, tuple(trace))
            for c, k, trace in zip(
                confidence.tolist(), chosen.tolist(), history, strict=True
            )
        ]

    @torch.inference_mode()
    def predict(self, images):
        """Input sequence of CHW uint8 RGB or prepared HLS reflectance. Preserve order."""
        answers = [Answer(None, None) for _ in images]
        groups = defaultdict(list)
        for i, image in enumerate(images):
            x = canonical(image)
            if x is not None:
                groups[len(x)].append((i, x))
        for channels, entries in groups.items():
            x = torch.stack([v for _, v in entries]).to(self.device)
            keys = self.gate(x) if channels == 3 else [BURN] * len(x)
            if len(keys) != len(entries):
                raise ValueError("Gate length mismatch")
            for key in PANELS:
                ids = [i for i, k in enumerate(keys) if k == key]
                if ids:
                    for i, ans in zip(
                        ids, self._family(key, x[ids], False), strict=True
                    ):
                        answers[entries[i][0]] = ans
        return answers

    @torch.inference_mode()
    def known(self, key, images, single=False):
        """Controls only. Supply the expected family externally."""
        x = torch.stack([canonical(v) for v in images]).to(self.device)
        return self._family(key, x, single)
