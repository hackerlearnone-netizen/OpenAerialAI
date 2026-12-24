"""Synthetic fixtures only, never leaderboard data."""

import csv
import json
from dataclasses import fields

import pytest

from tools import benchmark_submission as s


def sample(folder, track):
    s.init(folder, track)
    review = s.template(track)
    for k, v in review.items():
        if v is False:
            review[k] = True
        elif v == "":
            review[k] = "a" * 64 if k.endswith("_sha256") else "fixture"
    review["required_datasets"] = ["fixture"]
    row = dict.fromkeys(s.COLUMNS[track], "fixture")
    if track == "torchgeo":
        review["weights_url"] = "https://example.org/test"
        row.update(
            name=review["name"],
            model="fixture",
            feature_dim="128",
            n_test="32",
            seed="0",
            metric_value="0.75",
        )
        rows = [row]
    else:
        path = folder / "additional_info.json"
        info = json.loads(path.read_bytes())
        for k, v in info.items():
            if v == "":
                info[k] = "fixture"
        info["Number of HPO trials"] = "16"
        info["New model info"][0].update(model_display_name="fixture", model_size="1M")
        path.write_bytes(s.encode(info))
        review["additional_info_sha256"] = s.sha(path.read_bytes())
        row.update(
            backbone=review["name"],
            batch_size_selection="fixed",
            batch_size="8",
            early_stop_patience="10",
            n_trials="16",
            lr="0.001",
            weight_decay="0.01",
        )
        row["test metric"] = "0.75"
        rows = [dict(row, Seed=str(i)) for i in range(5)]
    return review, rows


def save(folder, review, rows):
    path = folder / "results.csv"
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=s.COLUMNS[review["track"]])
        writer.writeheader()
        writer.writerows(rows)
    review["results_sha256"] = s.sha(path.read_bytes())
    (folder / "review.json").write_bytes(s.encode(review))


@pytest.mark.parametrize("track", s.REVISIONS)
def test_stage(tmp_path, track):
    folder = tmp_path / "work"
    review, rows = sample(folder, track)
    save(folder, review, rows)
    (folder / "secret.pt").write_bytes(b"private")
    report = s.stage(folder, track)
    assert report["publication_authorized"] is False
    output = folder / "local-review-only"
    files = {f.relative_to(output).as_posix() for f in output.rglob("*") if f.is_file()}
    assert files == set(report["files"]) | {"PRIVATE-AUDIT.json"}
    assert len(files) == (2 if track == "torchgeo" else 3)
    with pytest.raises(FileExistsError):
        s.stage(folder, track)


@pytest.mark.parametrize("track", s.REVISIONS)
def test_no_approval_no_export(tmp_path, track):
    folder = tmp_path / "work"
    review, rows = sample(folder, track)
    with pytest.raises(ValueError):
        s.stage(folder, track)
    for k, v in [
        ("full_moe_eligibility_confirmed", False),
        ("scope", "expert"),
        ("required_datasets", ["missing"]),
        ("full_routing_verified", False),
    ]:
        save(folder, dict(review, **{k: v}), rows)
        with pytest.raises(ValueError):
            s.stage(folder, track)
    save(folder, review, rows)
    (folder / "results.csv").write_text("changed", encoding="utf8")
    with pytest.raises(ValueError, match="digest"):
        s.stage(folder, track)
    assert not (folder / "local-review-only").exists()


@pytest.mark.parametrize(
    "change", ["duplicate", "short", "split", "nan", "wrong", "metadata"]
)
def test_bad_geo(tmp_path, change):
    folder = tmp_path / "work"
    review, rows = sample(folder, "geobench2")
    if change == "duplicate":
        rows[0]["Seed"] = "1"
    elif change == "short":
        rows.pop()
    elif change == "split":
        rows[0]["lr"] = "0.0001"
    elif change == "nan":
        rows[0]["test metric"] = "nan"
    elif change == "metadata":
        path = folder / "additional_info.json"
        path.write_bytes(path.read_bytes().replace(b'Link "', b'Link"'))
        review["additional_info_sha256"] = s.sha(path.read_bytes())
    else:
        rows[0]["backbone"] = "prithvi"
    save(folder, review, rows)
    with pytest.raises(ValueError):
        s.stage(folder, "geobench2")


def test_no_single_encoder_or_private_url(tmp_path):
    folder = tmp_path / "work"
    review, rows = sample(folder, "torchgeo")
    for change in [
        {"wrapper": "flagship.torchgeo_model.FlagshipRGB"},
        {"weights_url": "https://example.org/model?token=x"},
    ]:
        with pytest.raises(ValueError):
            s.validate_review(dict(review, **change), "torchgeo")
    rows[0]["name"] = "openaerialai-flagship-rgb"
    save(folder, review, rows)
    with pytest.raises(ValueError, match="Wrong model"):
        s.stage(folder, "torchgeo")


def test_torchgeo_schema():
    results = pytest.importorskip("geo_eval_harness.results")
    assert [f.name for f in fields(results.EvaluationResult)] == s.COLUMNS["torchgeo"]
