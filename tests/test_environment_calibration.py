"""Written regression checks for the fixed study; not executed for 0.13.0."""
import pytest
from openaerialai import environment_calibration_plan as cfg
from openaerialai.environment_calibration_math import (
    temperature_scale, select_temperature, correctness_targets, probability_metrics,
)
from openaerialai.environment_calibrated_router import run_calibration_router


def test_fixed_plan():
    assert cfg.proposal()["counts"] == {
        "calibration": 300, "router_train": 450, "router_dev": 180, "test": 900,
    }
    assert cfg.PAIRS == ((0, 1), (0, 2), (1, 2))
    assert 1.0 in cfg.TEMPERATURES
    assert cfg.proposal()["backbones_and_heads_frozen"] is True


def test_temperature_fit_does_not_increase_calibration_nll():
    torch = pytest.importorskip("torch")
    y = torch.tensor([0, 1, 2] * 100, dtype=torch.long)
    logits = torch.tensor([[3., 1., -2.]] * len(y))
    raw = logits.log_softmax(1)
    temperature, report = select_temperature(raw, y, torch)
    assert temperature in cfg.TEMPERATURES
    assert report["after_nll"] <= report["before_nll"] + 1e-7
    scaled = temperature_scale(raw, temperature, torch)
    assert torch.equal(scaled.argmax(1), raw.argmax(1))


def test_multilabel_targets_preserve_correct_ties_and_all_wrong():
    torch = pytest.importorskip("torch")
    y = torch.tensor([0, 1])
    a = torch.tensor([[3., 0., -1.], [0., -1., 3.]])
    b = torch.tensor([[2., 1., -1.], [3., 0., -1.]])
    c = torch.tensor([[0., 2., -1.], [3., 0., -1.]])
    targets = correctness_targets([a, b, c], y, torch)
    assert targets.tolist() == [[1., 1., 0.], [0., 0., 0.]]


def test_probability_metrics_for_uniform_predictions():
    torch = pytest.importorskip("torch")
    y = torch.tensor([0, 1, 2])
    log_probs = torch.zeros((3, 3)).log_softmax(1)
    metrics = probability_metrics(log_probs, y, torch)
    assert metrics["brier_multiclass"] == pytest.approx(2 / 3)
    assert metrics["ece_10_bins"] == pytest.approx(0, abs=1e-6)


def test_approval_gate_precedes_file_or_runtime_access():
    with pytest.raises(PermissionError):
        run_calibration_router(
            suite_dir="missing", archive_path="missing", dino_weight_folder="missing",
            terra_weight_folder="missing", mobile_weight_folder="missing",
            approval="", approval_reference="", reuse_approval="", source_review="",
            dino_review="", terra_review="", mobile_review="", compute_units_checked=False,
        )
