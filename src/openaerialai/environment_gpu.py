"""Bounded, real-image environmental research pilot on Colab only.

The original author-published EuroSAT RGB archive is the only accepted input.
Only three natural cover categories are used; other classes, coordinates,
metadata, detection and operational inference are not supported. No external
download, network transfer, pretrained weights or automatic execution.
"""
from collections import Counter
from hashlib import md5, sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path, PurePosixPath
from random import Random
import re
from time import monotonic
from typing import Any
from uuid import uuid4
import zipfile

from . import environment_gpu_plan as cfg


def _deadline_guard(deadline: float) -> None:
    if monotonic() >= deadline:
        raise TimeoutError("Pilot time allowance reached; do not retry automatically.")


def _archive_identity(path: Path, deadline: float) -> str:
    if not path.is_file() or not 0 < path.stat().st_size <= cfg.MAX_ARCHIVE_BYTES:
        raise ValueError("Supply the original, unmodified EuroSAT_RGB.zip from the cited record.")
    digest = md5(usedforsecurity=False)  # Published file identity, not a security signature.
    with path.open("rb") as handle:
        while True:
            _deadline_guard(deadline)
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    actual = digest.hexdigest()
    if actual != cfg.ARCHIVE_MD5:
        raise ValueError("Archive does not match the release's published checksum. Stop for review.")
    return actual


def _candidate_label(name: str) -> str | None:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or path.parent.name not in cfg.LABELS:
        return None
    label = path.parent.name
    if not re.fullmatch(re.escape(label) + r"_\d+\.jpg", path.name, flags=re.IGNORECASE):
        return None
    return label


def _read_splits(archive: Path, torch: Any, Image: Any, deadline: float) -> dict[str, tuple[Any, Any]]:
    """Only read fixed-label examples. Never extract archives or persist images."""
    groups: dict[str, list] = {label: [] for label in cfg.LABELS}
    required = cfg.TRAIN_PER_CLASS + cfg.VALIDATION_PER_CLASS + cfg.TEST_PER_CLASS
    seen: set[str] = set()
    splits = {name: ([], []) for name in ("train", "validation", "test")}
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            label = _candidate_label(member.filename)
            if label is not None and not member.is_dir():
                if not 0 < member.file_size <= 256 * 1024:
                    raise ValueError("Unexpected image size; stop for dataset review.")
                groups[label].append(member)
        for class_id, label in enumerate(cfg.LABELS):
            members = sorted(groups[label], key=lambda item: item.filename)
            Random(cfg.SEED + class_id).shuffle(members)
            accepted = 0
            for member in members:
                _deadline_guard(deadline)
                data = handle.read(member)
                digest = sha256(data).hexdigest()
                if digest in seen:
                    continue
                with Image.open(BytesIO(data)) as im:
                    if im.format != "JPEG" or im.size != (64, 64):
                        raise ValueError("Unexpected image format or resolution; stop for review.")
                    rgb = im.convert("RGB").resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), Image.Resampling.BILINEAR)
                    pixels = torch.tensor(list(rgb.getdata()), dtype=torch.uint8)
                    pixels = pixels.reshape(cfg.IMAGE_SIZE, cfg.IMAGE_SIZE, 3).permute(2, 0, 1)
                seen.add(digest)
                if accepted < cfg.TRAIN_PER_CLASS:
                    split = "train"
                elif accepted < cfg.TRAIN_PER_CLASS + cfg.VALIDATION_PER_CLASS:
                    split = "validation"
                else:
                    split = "test"
                splits[split][0].append(pixels)
                splits[split][1].append(class_id)
                accepted += 1
                if accepted == required:
                    break
            if accepted != required:
                raise ValueError("Insufficient distinct permitted examples; do not broaden the input.")
    return {
        name: (torch.stack(images), torch.tensor(labels, dtype=torch.long))
        for name, (images, labels) in splits.items()
    }


def _model(nn: Any) -> Any:
    """Small, coarse scene classifier trained from scratch, not an object detector."""
    return nn.Sequential(
        nn.Conv2d(3, 12, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AvgPool2d(2),
        nn.Conv2d(12, 24, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(24, len(cfg.LABELS)),
    )


def _metrics(confusion: list[list[int]], total_loss: float, total: int) -> dict[str, Any]:
    scores = {}
    for i, label in enumerate(cfg.LABELS):
        tp = confusion[i][i]
        fp = sum(row[i] for j, row in enumerate(confusion) if j != i)
        fn = sum(x for j, x in enumerate(confusion[i]) if j != i)
        denom = 2 * tp + fp + fn
        scores[label] = 2 * tp / denom if denom else 0.0
    return {
        "sample_count": total,
        "accuracy": sum(confusion[i][i] for i in range(len(cfg.LABELS))) / total,
        "macro_f1": sum(scores.values()) / len(scores),
        "cross_entropy": total_loss / total,
        "per_class_f1": scores,
        "confusion_matrix": confusion,
    }


def _evaluate(model: Any, x: Any, y: Any, torch: Any, device: Any,
              loss_fn: Any, deadline: float) -> dict[str, Any]:
    model.eval()
    confusion = [[0] * len(cfg.LABELS) for _ in cfg.LABELS]
    loss = 0.0
    with torch.no_grad():
        for start in range(0, len(y), cfg.BATCH_SIZE):
            _deadline_guard(deadline)
            xb = x[start:start + cfg.BATCH_SIZE].to(device=device, dtype=torch.float32) / 255.0
            yb = y[start:start + cfg.BATCH_SIZE].to(device)
            logits = model(xb)
            value = float(loss_fn(logits, yb).item())
            if not isfinite(value):
                raise ArithmeticError('Nonfinite evaluation loss; stop.')
            loss += value * len(yb)
            for target, predicted in zip(yb.cpu().tolist(), logits.argmax(1).cpu().tolist()):
                confusion[target][predicted] += 1
    return _metrics(confusion, loss, len(y))


def _write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_checkpoint(torch: Any, output: Path, filename: str, state: dict, epoch: int) -> None:
    path = output / filename
    tmp = path.with_suffix(".pt.tmp")
    # Own model weights only, no input imagery or locations.
    torch.save({"experiment_id": cfg.EXPERIMENT_ID, "epoch": epoch,
                "labels": list(cfg.LABELS), "image_size": cfg.IMAGE_SIZE,
                "model_state": state}, tmp)
    tmp.replace(path)


def run_environment_gpu_pilot(
    *, archive_path: str | Path, approval: str, source_review: str,
    approval_reference: str, compute_units_checked: bool, output_root: str | Path
) -> Path:
    """One manual Colab pilot; no import of ML dependencies until approval."""
    cfg.validate_approval(approval, source_review, approval_reference, compute_units_checked)
    started = monotonic()
    deadline = started + cfg.MAX_SECONDS
    import torch
    from torch import nn
    from PIL import Image, __version__ as pillow_version

    if not torch.cuda.is_available():
        raise RuntimeError("Select an L4 or A100 CUDA runtime. CPU fallback is disabled.")
    gpu_name = torch.cuda.get_device_name(0)
    name_upper = gpu_name.upper()
    if not any(re.search(r"\b" + gpu + r"\b", name_upper) for gpu in cfg.SUPPORTED_GPU):
        raise RuntimeError(f"GPU is not one of the approved L4/A100 types: {gpu_name}")
    device = torch.device("cuda:0")
    output = Path(output_root) / f"eurosat-environment-{uuid4()}"
    output.mkdir(parents=True, exist_ok=False)
    _write_json_atomic(output / "proposal.json", {
        "proposal": cfg.proposal(),
        "approval_reference": approval_reference,
        "gpu": gpu_name,
        "torch_version": str(torch.__version__),
        "pillow_version": pillow_version,
        "cuda_version": torch.version.cuda,
    })
    history: list[dict] = []
    best_state = None
    best_val_loss = float("inf")
    best_epoch = 0
    try:
        archive = Path(archive_path)
        checksum = _archive_identity(archive, deadline)
        splits = _read_splits(archive, torch, Image, deadline)
        torch.manual_seed(cfg.SEED)
        torch.cuda.manual_seed_all(cfg.SEED)
        shuffle = torch.Generator().manual_seed(cfg.SEED)
        model = _model(nn).to(device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        x_train, y_train = splits["train"]
        for epoch in range(1, cfg.MAX_EPOCHS + 1):
            _deadline_guard(deadline)
            model.train()
            order = torch.randperm(len(y_train), generator=shuffle)
            train_loss = 0.0
            for start in range(0, len(order), cfg.BATCH_SIZE):
                _deadline_guard(deadline)
                idx = order[start:start + cfg.BATCH_SIZE]
                xb = x_train[idx].to(device=device, dtype=torch.float32) / 255.0
                yb = y_train[idx].to(device)
                optimizer.zero_grad()
                loss = loss_fn(model(xb), yb)
                value = float(loss.item())
                if not isfinite(value):
                    raise ArithmeticError('Nonfinite training loss; stop.')
                loss.backward()
                optimizer.step()
                train_loss += value * len(yb)
            val = _evaluate(model, *splits["validation"], torch, device, loss_fn, deadline)
            history.append({"epoch": epoch, "train_cross_entropy": train_loss / len(y_train),
                            "validation": val})
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            _write_checkpoint(torch, output, "last.pt", state, epoch)
            if val["cross_entropy"] < best_val_loss:
                best_val_loss, best_epoch, best_state = val["cross_entropy"], epoch, state
                _write_checkpoint(torch, output, "best.pt", state, epoch)
            _write_json_atomic(output / "history.json", history)
            print(f"Epoch {epoch}/{cfg.MAX_EPOCHS}; validation F1={val['macro_f1']:.3f}")
        if best_state is None:
            raise RuntimeError("No completed checkpoint. Do not automatically retry.")
        model.load_state_dict(best_state)
        test = _evaluate(model, *splits["test"], torch, device, loss_fn, deadline)
        from .environment_artifacts import test_split_sha256, validation_split_sha256
        report = {
            "schema": "openaerialai/environment-gpu-report/1",
            "experiment_id": cfg.EXPERIMENT_ID,
            "gpu": gpu_name,
            "source": cfg.ARCHIVE_RECORD,
            "archive_md5": checksum,
            "labels": list(cfg.LABELS),
            "seed": cfg.SEED,
            "counts": {name: dict(Counter(cfg.LABELS[int(x)] for x in y.tolist()))
                       for name, (_, y) in splits.items()},
            "best_epoch": best_epoch,
            "completed_epochs": len(history),
            "test_split_sha256": test_split_sha256(*splits["test"], torch),
            "validation_split_sha256": validation_split_sha256(*splits["validation"], torch),
            "test": test,
            "elapsed_seconds": round(monotonic() - started, 3),
            "limitation": "Internal random hold-out of one dataset with exact-byte deduplication; not a geographic independent test or real-world generalization result.",
            "license_note": "Review EuroSAT MIT and original Copernicus terms before sharing weights or data.",
        }
        _write_json_atomic(output / "report.json", report)
    except BaseException:
        (output / "status.txt").write_text(
            "Interrupted or failed. Preserve existing completed-epoch files. Do not retry without new approval.\n",
            encoding="utf-8",
        )
        raise
    (output / "status.txt").write_text("Pilot finished; review results, limits and usage.\n", encoding="utf-8")
    return output
