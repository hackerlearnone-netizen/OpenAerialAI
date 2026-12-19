"""One local-weight, frozen-backbone environmental research pilot.

Uses exactly the original EuroSAT RGB archive, three natural cover categories
and the existing 16 x 16 representation. No arbitrary-image interface, external
downloads, model-code downloads, spatial outputs, persisted embeddings or
backbone redistribution. The pretrained backbone is never optimized.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from time import monotonic
from typing import Any
from uuid import uuid4

from . import environment_gpu_plan as data
from . import environment_transfer_plan as cfg
from .environment_artifacts import head_sha256, test_split_sha256, validation_split_sha256
from .environment_gpu import (
    _archive_identity, _deadline_guard, _metrics, _read_splits, _write_json_atomic,
)


def _weight_identity(folder: Path, deadline: float) -> str:
    if not folder.is_dir() or {p.name for p in folder.iterdir()} != {cfg.MODEL_FILENAME}:
        raise ValueError("Use a dedicated directory containing only the reviewed weight file.")
    weight = folder / cfg.MODEL_FILENAME
    if not weight.is_file() or not 0 < weight.stat().st_size <= cfg.MAX_WEIGHT_BYTES:
        raise ValueError("Provide the exact, manually reviewed model.safetensors.")
    digest = sha256()
    with weight.open("rb") as handle:
        while True:
            _deadline_guard(deadline)
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    actual = digest.hexdigest()
    if actual != cfg.MODEL_SHA256:
        raise ValueError("Model checksum mismatch; stop for review, do not fetch another file.")
    return actual


def _load_encoder(weight_folder: Path, device: Any, deadline: float) -> Any:
    from transformers import Dinov2Config, Dinov2Model

    _deadline_guard(deadline)
    # Architecture values from the official facebook/dinov2-small config.json.
    # Explicit configuration, no remote or user-provided model code.
    config = Dinov2Config(
        image_size=518, patch_size=14, num_channels=3, hidden_size=384,
        num_hidden_layers=12, num_attention_heads=6, mlp_ratio=4,
        hidden_act="gelu", hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        initializer_range=0.02, layer_norm_eps=1e-6, layerscale_value=1.0,
        drop_path_rate=0.0, qkv_bias=True, use_swiglu_ffn=False,
    )
    encoder, info = Dinov2Model.from_pretrained(
        str(weight_folder), config=config, use_safetensors=True,
        local_files_only=True, output_loading_info=True,
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("Weight/config compatibility could not be verified; stop for review.")
    encoder.requires_grad_(False)
    encoder.eval()
    return encoder.to(device)


def _encode_fixed_split(encoder: Any, x: Any, torch: Any, device: Any, deadline: float) -> Any:
    """Only consume already-coarsened tensors from the fixed archive reader."""
    if x.ndim != 4 or tuple(x.shape[1:]) != (3, data.IMAGE_SIZE, data.IMAGE_SIZE):
        raise ValueError("Only the fixed coarse RGB representation is accepted.")
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    parts = []
    with torch.no_grad():
        for start in range(0, len(x), cfg.ENCODER_BATCH_SIZE):
            _deadline_guard(deadline)
            batch = x[start:start + cfg.ENCODER_BATCH_SIZE].to(device=device, dtype=torch.float32) / 255.0
            batch = torch.nn.functional.interpolate(
                batch, size=(cfg.ENCODER_INPUT_SIZE, cfg.ENCODER_INPUT_SIZE),
                mode="bilinear", align_corners=False,
            )
            batch = (batch - mean) / std
            # Fixed RGB scene-level feature; no patch/spatial outputs retained.
            cls = encoder(pixel_values=batch).last_hidden_state[:, 0, :]
            parts.append(torch.nn.functional.normalize(cls.float(), dim=1).cpu())
    features = torch.cat(parts)
    if features.shape != (len(x), cfg.FEATURE_SIZE) or not torch.isfinite(features).all():
        raise RuntimeError("Unexpected or nonfinite features; stop.")
    return features


def _evaluate_head(head: Any, x: Any, y: Any, torch: Any, device: Any,
                   loss_fn: Any, deadline: float) -> dict[str, Any]:
    head.eval()
    confusion = [[0] * len(data.LABELS) for _ in data.LABELS]
    total_loss = 0.0
    with torch.no_grad():
        for start in range(0, len(y), data.BATCH_SIZE):
            _deadline_guard(deadline)
            yb = y[start:start + data.BATCH_SIZE].to(device)
            logits = head(x[start:start + data.BATCH_SIZE].to(device))
            total_loss += float(loss_fn(logits, yb).item()) * len(yb)
            for target, prediction in zip(yb.cpu().tolist(), logits.argmax(1).cpu().tolist()):
                confusion[target][prediction] += 1
    return _metrics(confusion, total_loss, len(y))


def _save_head(torch: Any, output: Path, name: str, head_state: dict, epoch: int) -> None:
    # Only the three-class linear head; no pretrained model or embeddings.
    path = output / name
    tmp = path.with_suffix(".pt.tmp")
    torch.save({
        "experiment_id": cfg.EXPERIMENT_ID, "epoch": epoch,
        "backbone": cfg.MODEL_ID, "backbone_sha256": cfg.MODEL_SHA256,
        "labels": list(data.LABELS), "source_image_size": data.IMAGE_SIZE,
        "model_state": head_state,
    }, tmp)
    tmp.replace(path)


def run_environment_transfer_pilot(
    *, archive_path: str | Path, weight_folder: str | Path, approval: str,
    source_review: str, model_review: str, approval_reference: str,
    compute_units_checked: bool, output_root: str | Path,
) -> Path:
    """One individually approved Colab run, using only manually supplied inputs."""
    cfg.validate_approval(
        approval, source_review, model_review, approval_reference, compute_units_checked
    )
    started = monotonic()
    deadline = started + cfg.MAX_SECONDS
    import torch
    from torch import nn
    from PIL import Image, __version__ as pillow_version
    from transformers import __version__ as transformers_version

    if not torch.cuda.is_available():
        raise RuntimeError("Select a reviewed L4 or A100 runtime. No CPU fallback.")
    gpu = torch.cuda.get_device_name(0)
    if not any(re.search(r"\b" + name + r"\b", gpu.upper()) for name in data.SUPPORTED_GPU):
        raise RuntimeError(f"Unsupported GPU: {gpu}")
    device = torch.device("cuda:0")
    output = Path(output_root) / f"eurosat-transfer-{uuid4()}"
    output.mkdir(parents=True, exist_ok=False)
    _write_json_atomic(output / "proposal.json", {
        "proposal": cfg.proposal(), "approval_reference": approval_reference,
        "gpu": gpu, "torch_version": str(torch.__version__),
        "pillow_version": pillow_version, "transformers_version": transformers_version,
        "cuda_version": torch.version.cuda,
    })
    try:
        archive = Path(archive_path)
        weights = Path(weight_folder).resolve()
        archive_hash = _archive_identity(archive, deadline)
        model_hash = _weight_identity(weights, deadline)
        splits = _read_splits(archive, torch, Image, deadline)
        torch.manual_seed(data.SEED)
        torch.cuda.manual_seed_all(data.SEED)
        shuffle = torch.Generator().manual_seed(data.SEED)
        encoder = _load_encoder(weights, device, deadline)
        x_train = _encode_fixed_split(encoder, splits["train"][0], torch, device, deadline)
        x_val = _encode_fixed_split(encoder, splits["validation"][0], torch, device, deadline)
        y_train, y_val = splits["train"][1], splits["validation"][1]
        head = nn.Linear(cfg.FEATURE_SIZE, len(data.LABELS)).to(device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.HEAD_LR)
        history = []
        best_state, best_loss, best_epoch = None, float("inf"), 0
        for epoch in range(1, cfg.HEAD_EPOCHS + 1):
            _deadline_guard(deadline)
            head.train()
            order = torch.randperm(len(y_train), generator=shuffle)
            total_loss = 0.0
            for start in range(0, len(order), data.BATCH_SIZE):
                _deadline_guard(deadline)
                idx = order[start:start + data.BATCH_SIZE]
                xb, yb = x_train[idx].to(device), y_train[idx].to(device)
                optimizer.zero_grad()
                loss = loss_fn(head(xb), yb)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(yb)
            val = _evaluate_head(head, x_val, y_val, torch, device, loss_fn, deadline)
            history.append({"epoch": epoch, "train_cross_entropy": total_loss / len(y_train), "validation": val})
            state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            _save_head(torch, output, "last_head.pt", state, epoch)
            if val["cross_entropy"] < best_loss:
                best_loss, best_epoch, best_state = val["cross_entropy"], epoch, state
                _save_head(torch, output, "best_head.pt", state, epoch)
            _write_json_atomic(output / "history.json", history)
            print(f"Head epoch {epoch}/{cfg.HEAD_EPOCHS}; validation F1={val['macro_f1']:.3f}")
        if best_state is None:
            raise RuntimeError("No complete checkpoint. Do not retry automatically.")
        head.load_state_dict(best_state)
        # Touch test representations only after validation-based selection is complete.
        x_test = _encode_fixed_split(encoder, splits["test"][0], torch, device, deadline)
        test = _evaluate_head(head, x_test, splits["test"][1], torch, device, loss_fn, deadline)
        _write_json_atomic(output / "report.json", {
            "schema": "openaerialai/environment-transfer-report/1",
            "experiment_id": cfg.EXPERIMENT_ID, "gpu": gpu,
            "source": data.ARCHIVE_RECORD, "archive_md5": archive_hash,
            "backbone": cfg.MODEL_ID, "backbone_sha256": model_hash,
            "backbone_frozen": True, "source_image_size": data.IMAGE_SIZE,
            "encoder_input_size": cfg.ENCODER_INPUT_SIZE,
            "trainable_parameters": sum(p.numel() for p in head.parameters()),
            "seed": data.SEED, "labels": list(data.LABELS),
            "counts": {name: dict(Counter(data.LABELS[int(i)] for i in y.tolist()))
                       for name, (_, y) in splits.items()},
            "best_epoch": best_epoch, "completed_epochs": len(history), "test": test,
            "best_head_sha256": head_sha256(output / "best_head.pt", deadline),
            "test_split_sha256": test_split_sha256(*splits["test"], torch),
            "validation_split_sha256": validation_split_sha256(*splits["validation"], torch),
            "elapsed_seconds": round(monotonic() - started, 3),
            "limitation": "Internal random hold-out of one dataset, exact-byte deduplication only; input remains coarse 16x16; transfer utility and geographic generalization are unproven.",
            "license_note": "Review DINOv2 Apache-2.0, EuroSAT and Copernicus terms before distributing derived artifacts.",
        })
    except BaseException:
        (output / "status.txt").write_text(
            "Interrupted or failed. Preserve completed head checkpoints; do not retry without separate approval.\n",
            encoding="utf-8",
        )
        raise
    (output / "status.txt").write_text("Pilot complete; review metrics and compute usage.\n", encoding="utf-8")
    return output
