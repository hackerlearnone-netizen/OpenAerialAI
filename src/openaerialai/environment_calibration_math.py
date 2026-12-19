"""Internal math for the fixed coarse environmental comparison.

The only runner is the gated, fixed-data study. No ML imports, file I/O,
network, model loading, arbitrary-image interface or persisted predictions.
"""
from math import isfinite
from typing import Any

from . import environment_calibration_plan as cfg
from . import environment_gpu_plan as data
from . import environment_spatial_plan as spatial_cfg
from .environment_gpu import _deadline_guard


def temperature_scale(log_probs: Any, temperature: float, torch: Any) -> Any:
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite.")
    if log_probs.ndim != 2 or log_probs.shape[1] != len(data.LABELS) or not torch.isfinite(log_probs).all():
        raise ValueError("Unexpected fixed class log probabilities.")
    return torch.nn.functional.log_softmax(log_probs / temperature, dim=1)


def select_temperature(log_probs: Any, y: Any, torch: Any, *, spatial: bool = False,
                       extended: bool = False) -> tuple[float, dict]:
    """Fit only on the fixed calibration partition; 1.0 is included."""
    expected = (spatial_cfg if spatial else cfg).PER_CLASS["calibration"] * len(data.LABELS)
    if tuple(y.shape) != (expected,) or tuple(log_probs.shape) != (expected, len(data.LABELS)):
        raise ValueError("Temperature fit accepts only the fixed calibration split.")
    nll = {}
    grid = ((0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45) if extended else ()) + cfg.TEMPERATURES
    for t in grid:
        value = -temperature_scale(log_probs, t, torch)[torch.arange(len(y)), y].mean().item()
        if not isfinite(value):
            raise ValueError("Nonfinite calibration NLL.")
        nll[t] = value
    # Prefer identity for exact ties, then the earlier temperature.
    best = min(grid, key=lambda t: (nll[t], abs(t - 1), t))
    return best, {"before_nll": nll[1.0], "after_nll": nll[best]}


def probability_metrics(log_probs: Any, y: Any, torch: Any) -> dict:
    """NLL, multiclass Brier (sum across classes), 10-bin top-label ECE."""
    if tuple(log_probs.shape) != (len(y), len(data.LABELS)) or not torch.isfinite(log_probs).all():
        raise ValueError("Invalid fixed score matrix.")
    probs = log_probs.exp()
    if not torch.allclose(probs.sum(1), torch.ones(len(y), dtype=probs.dtype), atol=1e-5, rtol=1e-5):
        raise ValueError("Probabilities must sum to one.")
    target = torch.nn.functional.one_hot(y, num_classes=len(data.LABELS)).to(probs.dtype)
    confidence, prediction = probs.max(1)
    correct = prediction == y
    bins = (confidence * 10).long().clamp(0, 9)
    ece = 0.0
    for i in range(10):
        idx = bins == i
        n = idx.sum().item()
        if n:
            ece += n / len(y) * abs(correct[idx].float().mean().item() - confidence[idx].mean().item())
    return {
        "cross_entropy": float(-log_probs[torch.arange(len(y)), y].mean().item()),
        "brier_multiclass": float(((probs - target) ** 2).sum(1).mean().item()),
        "ece_10_bins": float(ece),
    }


def gate_features(x: Any, split: str, torch: Any, *, spatial: bool = False) -> Any:
    """The same six global values as v1, restricted to fixed study splits."""
    if split not in ("router_train", "router_dev", "test"):
        raise ValueError("Unexpected router partition.")
    expected = (spatial_cfg if spatial else cfg).PER_CLASS[split] * len(data.LABELS)
    if (tuple(x.shape) != (expected, 3, data.IMAGE_SIZE, data.IMAGE_SIZE)
            or x.dtype != torch.uint8 or x.device.type != "cpu"):
        raise ValueError("Unexpected fixed coarse input.")
    pixels = x.float() / 255
    return torch.cat([pixels.mean(dim=(2, 3)), pixels.std(dim=(2, 3), unbiased=False)], dim=1)


def correctness_targets(scores: list, y: Any, torch: Any) -> Any:
    """Multi-label target: every correct choice is positive; ties preserved."""
    if len(scores) != len(cfg.EXPERTS) or any(tuple(x.shape) != (len(y), len(data.LABELS)) for x in scores):
        raise ValueError("Expected exactly three fixed choice score arrays.")
    return torch.stack([(x.argmax(1) == y).float() for x in scores], dim=1)


def fit_gate(train_x: Any, train_targets: Any, dev_x: Any, dev_targets: Any,
             seed: int, torch: Any, deadline: float, *, spatial: bool = False) -> tuple:
    """Train a small correctness classifier; select on disjoint development."""
    counts = (spatial_cfg if spatial else cfg).PER_CLASS
    n_train = counts["router_train"] * len(data.LABELS)
    n_dev = counts["router_dev"] * len(data.LABELS)
    if (tuple(train_x.shape) != (n_train, cfg.GATE_FEATURES)
            or tuple(dev_x.shape) != (n_dev, cfg.GATE_FEATURES)
            or tuple(train_targets.shape) != (n_train, len(cfg.EXPERTS))
            or tuple(dev_targets.shape) != (n_dev, len(cfg.EXPERTS))):
        raise ValueError("Unexpected separate router fitting/development shapes.")
    center = train_x.mean(0)
    scale = train_x.std(0, unbiased=False).clamp_min(1e-6)
    train, dev = (train_x - center) / scale, (dev_x - center) / scale
    torch.manual_seed(seed)
    gate = torch.nn.Linear(cfg.GATE_FEATURES, len(cfg.EXPERTS), device="cpu", dtype=torch.float32)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=cfg.GATE_LR)
    criterion = torch.nn.BCEWithLogitsLoss()
    best_state, best_key, best_epoch = None, None, 0
    history = []
    for epoch in range(1, cfg.GATE_EPOCHS + 1):
        _deadline_guard(deadline)
        gate.train()
        optimizer.zero_grad()
        loss = criterion(gate(train), train_targets)
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite router loss.")
        loss.backward()
        optimizer.step()
        gate.eval()
        with torch.no_grad():
            logits = gate(dev)
            dev_loss = criterion(logits, dev_targets).item()
            chosen = logits.argmax(1)
            n_correct = int(dev_targets[torch.arange(n_dev), chosen].sum().item())
        if not isfinite(dev_loss):
            raise ArithmeticError("Nonfinite development loss.")
        key = (-n_correct, dev_loss, epoch)
        history.append({"epoch": epoch, "train_bce": float(loss.item()), "dev_bce": dev_loss,
                        "dev_routed_accuracy": n_correct / n_dev})
        if best_key is None or key < best_key:
            best_key, best_epoch = key, epoch
            best_state = {name: v.detach().clone() for name, v in gate.state_dict().items()}
    if best_state is None or not all(torch.isfinite(v).all() for v in best_state.values()):
        raise RuntimeError("No finite selected gate.")
    gate.load_state_dict(best_state, strict=True)
    gate.requires_grad_(False)
    return gate, center, scale, best_epoch, history
