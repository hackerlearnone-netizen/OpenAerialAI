"""Shared fixed frozen-head training logic for the three environmental pilots.

No imports of ML libraries at module load, network, configuration-driven
model selection, or new data inputs. Only the existing fixed wrappers call
this internal routine after their separate approval and identity checks.
"""
from math import isfinite
from pathlib import Path
from typing import Any

from . import environment_gpu_plan as data
from .environment_gpu import _deadline_guard, _metrics, _write_json_atomic


def evaluate_head(head: Any, x: Any, y: Any, torch: Any, device: Any,
                  loss_fn: Any, deadline: float) -> dict[str, Any]:
    head.eval()
    confusion = [[0] * len(data.LABELS) for _ in data.LABELS]
    total_loss = 0.0
    with torch.no_grad():
        for start in range(0, len(y), data.BATCH_SIZE):
            _deadline_guard(deadline)
            yb = y[start:start + data.BATCH_SIZE].to(device)
            logits = head(x[start:start + data.BATCH_SIZE].to(device))
            value = float(loss_fn(logits, yb).item())
            if not isfinite(value):
                raise ArithmeticError("Nonfinite validation/test loss; stop without retry.")
            total_loss += value * len(yb)
            for target, prediction in zip(yb.cpu().tolist(), logits.argmax(1).cpu().tolist()):
                confusion[target][prediction] += 1
    return _metrics(confusion, total_loss, len(y))


def _save_head(torch: Any, output: Path, name: str, head_state: dict, epoch: int,
               plan: Any) -> None:
    path = output / name
    tmp = path.with_suffix(".pt.tmp")
    torch.save({
        "experiment_id": plan.EXPERIMENT_ID, "epoch": epoch,
        "backbone": plan.MODEL_ID, "backbone_sha256": plan.MODEL_SHA256,
        "labels": list(data.LABELS), "source_image_size": getattr(plan, "SOURCE_SIZE", data.IMAGE_SIZE),
        "model_state": head_state,
    }, tmp)
    tmp.replace(path)


def fit_fixed_head(*, plan: Any, x_train: Any, y_train: Any, x_val: Any, y_val: Any,
                   torch: Any, device: Any, shuffle: Any, output: Path,
                   deadline: float) -> tuple[Any, int, list[dict]]:
    """Optimize the original linear head; preserve epochs, seed and validation selection.

    The tiny fixed feature matrices fit comfortably in memory. Move each once
    instead of copying every minibatch in every epoch. No held-out test data
    enters this routine.
    """
    n_train, n_val = data.TRAIN_PER_CLASS * len(data.LABELS), data.VALIDATION_PER_CLASS * len(data.LABELS)
    if (tuple(x_train.shape) != (n_train, plan.FEATURE_SIZE) or tuple(y_train.shape) != (n_train,)
            or tuple(x_val.shape) != (n_val, plan.FEATURE_SIZE) or tuple(y_val.shape) != (n_val,)):
        raise ValueError("Unexpected shapes for the fixed coarse training/validation data.")
    _deadline_guard(deadline)
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_val, y_val = x_val.to(device), y_val.to(device)
    head = torch.nn.Linear(plan.FEATURE_SIZE, len(data.LABELS), dtype=torch.float32).to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(head.parameters(), lr=plan.HEAD_LR)
    history = []
    best_state, best_loss, best_epoch = None, float("inf"), 0
    for epoch in range(1, plan.HEAD_EPOCHS + 1):
        _deadline_guard(deadline)
        head.train()
        # Keep the original CPU-seeded shuffle sequence.
        order = torch.randperm(len(y_train), generator=shuffle).to(device)
        total_loss = 0.0
        for start in range(0, len(order), data.BATCH_SIZE):
            _deadline_guard(deadline)
            idx = order[start:start + data.BATCH_SIZE]
            xb, yb = x_train[idx], y_train[idx]
            optimizer.zero_grad()
            loss = loss_fn(head(xb), yb)
            value = float(loss.item())
            if not isfinite(value):
                raise ArithmeticError("Nonfinite training loss; stop without retry.")
            loss.backward()
            optimizer.step()
            total_loss += value * len(yb)
        val = evaluate_head(head, x_val, y_val, torch, device, loss_fn, deadline)
        history.append({"epoch": epoch, "train_cross_entropy": total_loss / len(y_train),
                        "validation": val})
        state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        if not all(torch.isfinite(value).all() for value in state.values()):
            raise ArithmeticError("Nonfinite head parameters; no checkpoint written.")
        _save_head(torch, output, "last_head.pt", state, epoch, plan)
        if val["cross_entropy"] < best_loss:
            best_loss, best_epoch, best_state = val["cross_entropy"], epoch, state
            _save_head(torch, output, "best_head.pt", state, epoch, plan)
        _write_json_atomic(output / "history.json", history)
        print(f"Head epoch {epoch}/{plan.HEAD_EPOCHS}; validation F1={val['macro_f1']:.3f}")
    if best_state is None:
        raise RuntimeError("No complete checkpoint. Do not retry automatically.")
    head.load_state_dict(best_state, strict=True)
    head.eval()
    head.requires_grad_(False)
    return head, best_epoch, history
