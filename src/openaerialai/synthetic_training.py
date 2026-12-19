"""Train a small environmental reference classifier on artificial examples only.

This is an infrastructure validation experiment, not an Earth-observation
model. Inputs are generated in memory and contain no imagery, coordinates,
identifiable objects, external labels, or externally sourced weights.
"""
from dataclasses import dataclass
from math import exp, isfinite, log
from random import Random
from time import monotonic
from typing import Any, Sequence

from .first_experiment import ALGORITHM_SECONDS, EXPERIMENT_ID, MAX_EPOCHS

LABELS = ("vegetation", "bare_soil", "surface_water")
FEATURES = ("red_mean", "green_mean", "near_infrared_mean", "bias")
# Arbitrary toy distributions for exercising the code, not measured spectra.
TOY_MEANS = ((0.18, 0.30, 0.68), (0.43, 0.46, 0.52), (0.16, 0.25, 0.08))
TRAIN_SEED, VALIDATION_SEED, TEST_SEED = 201, 202, 203
TRAIN_PER_CLASS, VALIDATION_PER_CLASS, TEST_PER_CLASS = 120, 30, 40
LEARNING_RATE = 0.8
L2 = 0.001


@dataclass(frozen=True)
class Example:
    features: tuple[float, float, float, float]
    label: int


def _bounded(value: float) -> float:
    return min(1.0, max(0.0, value))


def _synthetic_example(rng: Random, label: int, variation: float) -> Example:
    # Fixed non-spatial summaries of fictional environmental reflectance.
    # Coupled illumination jitter plus independent synthetic noise.
    scale = rng.uniform(0.8, 1.2)
    means = tuple(_bounded(scale * mean + rng.gauss(0.0, variation))
                  for mean in TOY_MEANS[label])
    return Example((means[0], means[1], means[2], 1.0), label)


def _split(seed: int, per_class: int, variation: float) -> list[Example]:
    rng = Random(seed)
    samples = [_synthetic_example(rng, label, variation)
               for label in range(len(LABELS)) for _ in range(per_class)]
    rng.shuffle(samples)
    return samples


def _probabilities(weights: Sequence[Sequence[float]], sample: Example) -> list[float]:
    logits = [sum(w * feature for w, feature in zip(row, sample.features))
              for row in weights]
    shift = max(logits)
    scores = [exp(x - shift) for x in logits]
    total = sum(scores)
    return [x / total for x in scores]


def _evaluate(weights: Sequence[Sequence[float]], samples: Sequence[Example]) -> dict[str, Any]:
    k = len(LABELS)
    confusion = [[0 for _ in LABELS] for _ in LABELS]
    loss = 0.0
    for sample in samples:
        probs = _probabilities(weights, sample)
        pred = max(range(k), key=lambda index: probs[index])
        confusion[sample.label][pred] += 1
        loss -= log(max(1e-15, probs[sample.label]))
    f1 = []
    for index in range(k):
        tp = confusion[index][index]
        fp = sum(confusion[row][index] for row in range(k) if row != index)
        fn = sum(confusion[index][col] for col in range(k) if col != index)
        denom = 2 * tp + fp + fn
        f1.append(2 * tp / denom if denom else 0.0)
    return {
        "sample_count": len(samples),
        "accuracy": sum(confusion[i][i] for i in range(k)) / len(samples),
        "macro_f1": sum(f1) / k,
        "cross_entropy": loss / len(samples),
        "confusion_matrix": confusion,
        "per_class_f1": dict(zip(LABELS, f1)),
    }


def _gradient_step(weights: list[list[float]], train: Sequence[Example]) -> None:
    gradient = [[0.0] * len(FEATURES) for _ in LABELS]
    for sample in train:
        probabilities = _probabilities(weights, sample)
        for label, prob in enumerate(probabilities):
            error = prob - float(label == sample.label)
            for j, x in enumerate(sample.features):
                gradient[label][j] += error * x
    for label, row in enumerate(weights):
        for j, value in enumerate(row):
            regularizer = L2 * value if j != len(FEATURES) - 1 else 0.0
            delta = gradient[label][j] / len(train) + regularizer
            row[j] -= LEARNING_RATE * delta
            if not isfinite(row[j]):
                raise ArithmeticError("Training diverged; abort rather than retry")


def train_fixed_synthetic_experiment() -> dict[str, Any]:
    """Run the fixed experiment once; no downloads, GPU, storage, or Modal calls.

    The held-out synthetic test uses a different seed and more noise. It is not
    evidence of performance on real sensor data.
    """
    start = monotonic()
    train = _split(TRAIN_SEED, TRAIN_PER_CLASS, 0.04)
    validation = _split(VALIDATION_SEED, VALIDATION_PER_CLASS, 0.05)
    test = _split(TEST_SEED, TEST_PER_CLASS, 0.07)
    weights = [[0.0] * len(FEATURES) for _ in LABELS]
    best = [row[:] for row in weights]
    best_val = _evaluate(best, validation)["cross_entropy"]
    best_epoch = 0
    history: list[dict[str, float | int]] = []
    reason = "epoch_limit"
    for epoch in range(1, MAX_EPOCHS + 1):
        if monotonic() - start >= ALGORITHM_SECONDS:
            reason = "algorithm_time_limit"
            break
        _gradient_step(weights, train)
        val_loss = _evaluate(weights, validation)["cross_entropy"]
        history.append({"epoch": epoch, "validation_cross_entropy": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best = [row[:] for row in weights]
            best_epoch = epoch

    if not history:
        raise TimeoutError("No training epoch completed")
    test_metrics = _evaluate(best, test)
    # A balanced test set makes this fixed majority-label reference exactly 1/3.
    majority = max(range(len(LABELS)), key=lambda label: sum(x.label == label for x in train))
    majority_accuracy = sum(x.label == majority for x in test) / len(test)
    return {
        "schema": "openaerialai/synthetic-training-report/1",
        "experiment_id": EXPERIMENT_ID,
        "status": "complete" if reason == "epoch_limit" else "stopped_at_time_limit",
        "stop_reason": reason,
        "input_provenance": "in-memory artificial distributions, no real imagery",
        "labels": list(LABELS),
        "features": list(FEATURES),
        "seeds": {"train": TRAIN_SEED, "validation": VALIDATION_SEED, "test": TEST_SEED},
        "sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "learning_rate": LEARNING_RATE,
        "l2": L2,
        "elapsed_algorithm_seconds": round(monotonic() - start, 4),
        "validation": _evaluate(best, validation),
        "test": test_metrics,
        "majority_reference_accuracy": majority_accuracy,
        "validation_history": history,
        "checkpoint": {"kind": "synthetic_aggregate_softmax_v1", "weights": best},
        "limitation": "Metrics and weights describe only fictional aggregate data; do not use them on real imagery.",
    }
