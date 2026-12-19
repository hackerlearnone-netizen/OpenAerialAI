"""Fixed, separately authorized v0.15 EuroSATSpatial efficiency comparison."""
from hashlib import sha256
from math import isfinite, log
from pathlib import Path
from statistics import median
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

from . import environment_spatial_plan as cfg, environment_gpu_plan as data
from . import environment_calibration_plan as cal_cfg
from .environment_calibration_math import (
    temperature_scale, select_temperature, gate_features, correctness_targets, fit_gate,
)
from .environment_calibrated_router import _scores, _pairs
from .environment_artifacts import _coarse_split_sha256
from .environment_confirmatory import _coarse_identity, exact_paired_pvalue
from .environment_gpu import _deadline_guard, _write_json_atomic
from .environment_spatial import _all_metrics, _encoder, _prepare_spatial
from .environment_spatial_data import read_spatial_partitions
from .environment_training_common import fit_fixed_head

APPROVAL = "APPROVE_ONE_V015_PAIRED_16_AND_64_BENCHMARK"
CAPS = (8, 16, 32)
REPEATS = 5
MAX_SECONDS = 1800
NAMES = cal_cfg.EXPERTS
FIXED = {name: (i,) for i, name in enumerate(NAMES)}
FIXED.update({f"{NAMES[i]}+{NAMES[j]}": (i, j) for i, j in cal_cfg.PAIRS})
FIXED["triple"] = (0, 1, 2)
METHODS = (*FIXED, "top1", "top2")


def _fit_expert(name, plan, features, splits, size, output, torch, device, deadline):
    trials = {}
    for cap in CAPS:
        torch.manual_seed(data.SEED)
        folder = output / str(size) / name / str(cap)
        folder.mkdir(parents=True)
        trial = SimpleNamespace(
            EXPERIMENT_ID=f"efficiency-v015-{size}-{name}-{cap}", SOURCE_SIZE=size,
            MODEL_ID=plan.MODEL_ID, MODEL_SHA256=plan.MODEL_SHA256,
            FEATURE_SIZE=plan.FEATURE_SIZE, HEAD_EPOCHS=cap, HEAD_LR=plan.HEAD_LR,
        )
        head, epoch, history = fit_fixed_head(
            plan=trial, x_train=features["train"], y_train=splits["train"][1],
            x_val=features["head_validation"], y_val=splits["head_validation"][1],
            torch=torch, device=device, shuffle=torch.Generator().manual_seed(data.SEED),
            output=folder, deadline=deadline,
        )
        validation = history[epoch-1]["validation"]
        scores = _scores(head, features["calibration"], torch, device, deadline)
        dev = _scores(head, features["router_dev"], torch, device, deadline)
        temperatures = {}
        for grid in ("original", "extended"):
            t, fit = select_temperature(scores, splits["calibration"][1], torch,
                                        spatial=True, extended=grid == "extended")
            metrics = _all_metrics(temperature_scale(dev, t, torch), splits["router_dev"][1], torch)
            temperatures[grid] = {"temperature": t, **fit, "development": metrics}
        trials[cap] = dict(selected_epoch=epoch, validation=validation, calibration=temperatures)
        if cap == min(trials, key=lambda c: trials[c]["validation"]["cross_entropy"]):
            best, selected = head, cap
    return best, dict(selected_cap=selected, caps=trials, backbone_sha256=plan.MODEL_SHA256)


def _fit(models, splits, coarse, size, output, torch, device, deadline):
    heads, info, temps, dev = {}, {}, {}, {}
    for name, (module, encoder, plan) in models.items():
        features = {n: module._encode_fixed_split(encoder, x, torch, device, deadline,
                                                  native_study=size == 64)
                    for n, (x, _) in splits.items() if n != "test"}
        head, record = _fit_expert(name, plan, features, splits, size, output, torch, device, deadline)
        heads[name], info[name] = head, record
        temps[name] = record["caps"][record["selected_cap"]]["calibration"]["extended"]["temperature"]
        dev[name] = {n: temperature_scale(_scores(head, features[n], torch, device, deadline),
                                          temps[name], torch) for n in ("router_train", "router_dev")}
    gates = {}
    for k in (1, 2):
        args = []
        for split in ("router_train", "router_dev"):
            values = [dev[n][split] for n in NAMES]
            targets = correctness_targets(values if k == 1 else _pairs(values, torch), splits[split][1], torch)
            args.extend([gate_features(coarse[split][0], split, torch, spatial=True), targets])
        gates[k] = fit_gate(*args, cfg.SEED + k, torch, deadline, spatial=True)
    return heads, temps, gates, info


def _predict(method, models, heads, temps, gates, x, coarse, torch, device, deadline):
    if method in FIXED:
        members = torch.tensor(FIXED[method]).expand(len(x), -1)
    else:
        gate, center, scale, _, _ = gates[1 if method == "top1" else 2]
        features = gate_features(coarse, "test", torch, spatial=True)
        choices = gate((features - center) / scale).argmax(1)
        members = choices[:, None] if method == "top1" else torch.tensor(cal_cfg.PAIRS)[choices]
    mixture = torch.full((len(x), len(data.LABELS)), -float("inf"))
    counts = {}
    for i, name in enumerate(NAMES):
        rows = (members == i).any(1).nonzero().flatten()
        counts[name] = len(rows)
        if not len(rows):
            continue
        module, encoder, _ = models[name]
        inputs = x if len(rows) == len(x) else x[rows]
        features = module._encode_fixed_split(encoder, inputs, torch, device, deadline,
                                              native_study=x.shape[-1] == 64)
        scores = _scores(heads[name], features, torch, device, deadline)
        mixture[rows] = torch.logaddexp(mixture[rows], temperature_scale(scores, temps[name], torch))
    if sum(counts.values()) != members.numel() or not torch.isfinite(mixture).all():
        raise RuntimeError("Invalid expert assignments or scores.")
    return mixture - log(members.size(1)), counts


def _compare(candidate, reference):
    a = int((candidate & ~reference).sum())
    b = int((reference & ~candidate).sum())
    return dict(candidate_only=a, reference_only=b, accuracy_pp=100*(a-b)/len(candidate),
                exact_p=exact_paired_pvalue(a, b))


def _measure(models, fitted, split, coarse, rate, torch, device, deadline):
    heads, temps, gates, info = fitted
    x, y = split
    times = {m: [] for m in METHODS}
    metrics, correct, peaks = {}, {}, {}
    for iteration in range(REPEATS + 1):
        for method in METHODS[iteration:] + METHODS[:iteration]:
            _deadline_guard(deadline)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = monotonic()
            scores, counts = _predict(method, models, heads, temps, gates, x, coarse, torch, device, deadline)
            torch.cuda.synchronize(device)
            elapsed = monotonic() - start
            hits = scores.argmax(1) == y
            if iteration == 0:
                correct[method] = hits
                metrics[method] = dict(**_all_metrics(scores, y, torch), calls=counts)
                continue
            if not torch.equal(hits, correct[method]) or counts != metrics[method]["calls"]:
                raise RuntimeError("Unstable repeated inference.")
            times[method].append(elapsed)
            peaks[method] = max(peaks.get(method, 0), torch.cuda.max_memory_allocated(device))
    for m, row in metrics.items():
        t = median(times[m])
        row.update(seconds=times[m], median_seconds=t, samples_per_second=len(y)/t,
                   ms_per_sample=1000*t/len(y), peak_allocated_bytes=peaks[m],
                   estimated_units_per_1000=rate*t*1000/(3600*len(y)),
                   savings_pct=100*(1-t/median(times["triple"])),
                   vs_triple=_compare(correct[m], correct["triple"]))
    return dict(heads=info, temperatures=temps, gate_epochs={k: g[3] for k, g in gates.items()},
                methods=metrics, top2_vs_pairs={m: _compare(correct["top2"], correct[m])
                                                for m, ids in FIXED.items() if len(ids) == 2}), correct


def run_efficiency(*, approval, units_per_hour, output_root, **inputs):
    if approval != APPROVAL:
        raise PermissionError("Separate owner approval for both resolutions required.")
    if type(units_per_hour) not in (int, float) or not isfinite(units_per_hour) or units_per_hour <= 0:
        raise ValueError("Supply the reviewed Colab rate.")
    start = monotonic()
    deadline = start + MAX_SECONDS
    archive, regions, ids, experts, torch, Image, runtime, gpu, device = _prepare_spatial(
        deadline=deadline, **inputs)
    old = read_spatial_partitions(archive, regions, torch, Image, deadline)
    previous_digest = _coarse_split_sha256(*old["test"], torch, cfg.PER_CLASS["test"],
                                           b"openaerialai-spatial-v1-test\0")
    if previous_digest != "3bf679ab5c0ac3d3a7ecc63fb6d5e4ce588a54a80ea1d8705ac071a75e3c36b0":
        raise ValueError("Cannot reproduce the recorded v0.14 spatial test. Stop before training.")
    excluded = {_coarse_identity(x) for x in old["test"][0]}
    del old
    paired = read_spatial_partitions(archive, regions, torch, Image, deadline, previous_test=excluded)
    hashes = {size: {n: sha256(x.contiguous().numpy().tobytes() + bytes(y.tolist())).hexdigest()
                     for n, (x, y) in parts.items()} for size, parts in paired.items()}
    output = Path(output_root).resolve() / f"efficiency-{uuid4()}"
    output.mkdir(parents=True)
    report = dict(schema="openaerialai/efficiency/1", gpu=gpu, runtime=runtime,
                  torch=str(torch.__version__), units_per_hour=units_per_hour, seed=cfg.SEED,
                  manifests=ids, split_sha256=hashes, excluded_spatial_test=len(excluded),
                  previous_spatial_digest=previous_digest,
                  labels=list(data.LABELS), per_class=cfg.PER_CLASS, resolutions={})
    try:
        models = {n: (mod, _encoder(n, mod, weights, torch, device, deadline), plan)
                  for n, mod, plan, weights in experts}
        fitted = {size: _fit(models, parts, paired[16], size, output, torch, device, deadline)
                  for size, parts in paired.items()}
        correct = {}
        for size, parts in paired.items():
            report["resolutions"][size], correct[size] = _measure(
                models, fitted[size], parts["test"], paired[16]["test"][0],
                units_per_hour, torch, device, deadline)
            _write_json_atomic(output / f"aggregate-{size}.json", report["resolutions"][size])
        report["native_vs_coarse"] = {m: _compare(correct[64][m], correct[16][m]) for m in METHODS}
        primary = report["resolutions"][16]["methods"]["top2"]
        report["primary_point_targets_met"] = (
            primary["vs_triple"]["accuracy_pp"] >= -1 and primary["savings_pct"] >= 25)
        report["elapsed_seconds"] = monotonic() - start
        _deadline_guard(deadline)
        _write_json_atomic(output / "report.json", report)
    except BaseException:
        (output / "status.txt").write_text("Incomplete. Stop without retry.", encoding="utf-8")
        raise
    return output
