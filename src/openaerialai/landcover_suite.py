"""Land-cover suite 1. Independent stage selection with shared frozen RGB experts."""
from hashlib import sha256
from math import isfinite, comb
from pathlib import Path
from statistics import median
from time import monotonic

from . import landcover_data as source
from .environment_gpu import _deadline_guard, _archive_identity, _write_json_atomic
from .environment_spatial import _encoder, dino, mobile, terra
from .environment_spatial_data import read_spatial_manifests
from .environment_runtime import require_terra_runtime

STAGES = ("rgb", "cascade", "external", "spectral")
EXPERTS = {"terra": terra, "mobile": mobile, "dino": dino}
GRID = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.67, 0.8, 1., 1.25, 1.5, 2., 3., 4.)
THRESHOLDS = (0., 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 1.)
K = len(source.LABELS)


def validate(stages, approval, review, reference, rate):
    if not isinstance(stages, (list, tuple)) or not stages or list(stages) != [s for s in STAGES if s in stages]:
        raise ValueError("Select unique stages in published order.")
    if (approval != "APPROVE_LANDCOVER_" + "+".join(stages)
            or review != "REVIEWED_SOURCES_WEIGHTS_TERMS_AND_UNITS_" + "+".join(stages)
            or not isinstance(reference, str) or not reference.strip() or len(reference) > 160):
        raise PermissionError("Obtain approval and rights review for these exact stages.")
    if type(rate) not in (int, float) or not isfinite(rate) or rate <= 0:
        raise ValueError("Invalid units per hour.")


def _metrics(p, y, torch):
    if (p.shape != (len(y), K) or not torch.isfinite(p).all() or (p < 0).any()
            or not torch.allclose(p.sum(1), torch.ones(len(y)), atol=1e-5)):
        raise ValueError("Invalid class probabilities.")
    confidence, pred = p.max(1)
    cm = torch.bincount(y*K + pred, minlength=K*K).reshape(K, K)
    support = cm.sum(1)
    f1 = 2*cm.diag() / (support + cm.sum(0)).clamp_min(1)
    bins = (confidence*10).long().clamp_max(9)
    correct = pred == y
    ece = sum(abs(float((confidence[ids] - correct[ids].float()).sum()))
              for ids in (bins == i for i in range(10))) / len(y)
    return dict(n=len(y), accuracy=float(correct.double().mean()), confusion=cm.tolist(),
                macro_f1_supported=float(f1[support > 0].mean()),
                f1={n: float(f1[i]) for i, n in enumerate(source.LABELS) if support[i]},
                nll=float(-p[torch.arange(len(y)), y].clamp_min(1e-30).log().mean()), ece10=ece)


def _paired(a, b, y):
    x, z = a.argmax(1) == y, b.argmax(1) == y
    u, v = int((x & ~z).sum()), int((~x & z).sum())
    n = u + v
    prob = 2 * sum(comb(n, j) for j in range(min(u, v)+1)) / 2**n
    return dict(candidate_only=u, reference_only=v, delta_pp=100*(u-v)/len(y), exact_p=min(1., prob))


def _fit(features, splits, torch, device, deadline):
    torch.manual_seed(source.SEED)
    generator = torch.Generator().manual_seed(source.SEED)
    head = torch.nn.Linear(features["train"].size(1), K).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    loss = torch.nn.functional.cross_entropy
    x, y = features["train"].to(device), splits["train"][1].to(device)
    vx, vy = features["validation"].to(device), splits["validation"][1].to(device)
    best, history = float("inf"), []
    for epoch in range(1, 33):
        _deadline_guard(deadline)
        for ids in torch.randperm(len(y), generator=generator).to(device).split(64):
            opt.zero_grad()
            loss(head(x[ids]), y[ids]).backward()
            opt.step()
        with torch.no_grad():
            val = float(loss(head(vx), vy))
        if not isfinite(val):
            raise ArithmeticError("Nonfinite validation loss.")
        history.append(val)
        if val < best:
            best, selected = val, epoch
            state = {k: t.detach().clone() for k, t in head.state_dict().items()}
    head.load_state_dict(state)
    head.eval().requires_grad_(False)
    logits = head(features["calibration"].to(device)).cpu()
    nll = {t: float(loss(logits/t, splits["calibration"][1])) for t in GRID}
    temp = min(GRID, key=lambda t: (nll[t], abs(t-1)))
    return head, temp, dict(epoch=selected, validation_nll=history, temperature=temp,
                            unscaled_nll=nll[1.], calibration_nll=nll[temp])


def _policy(a, b, y):
    pair = (a+b)/2
    ref = int((pair.argmax(1) == y).sum())
    confidence = a.max(1).values
    curve = []
    for t in THRESHOLDS:
        use = confidence < t
        p = a.clone()
        p[use] = pair[use]
        hits = int((p.argmax(1) == y).sum())
        curve.append(dict(threshold=t, calls=int(use.sum()), correct=hits, delta_pp=100*(hits-ref)/len(y)))
    feasible = (row for row in curve if row["delta_pp"] >= -1)
    return min(feasible, key=lambda row: (row["calls"], -row["correct"], row["threshold"]))["threshold"], curve


def _predict(name, x, infer, threshold=None):
    if name in EXPERTS:
        return infer(name, x), {name: len(x)}
    a = infer("terra", x)
    calls = {"terra": len(x)}
    if name == "cascade":
        ids = a.max(1).values < threshold
        calls["mobile"] = int(ids.sum())
        if calls["mobile"]:
            a[ids] = (a[ids] + infer("mobile", x[ids]))/2
        return a, calls
    calls["mobile"] = len(x)
    total = a + infer("mobile", x)
    if name == "pair":
        return total/2, calls
    if name != "triple":
        raise ValueError("Unexpected baseline.")
    calls["dino"] = len(x)
    return (total + infer("dino", x))/3, calls


def _benchmark(methods, split, infer, threshold, rate, torch, device, deadline):
    x, y = split
    predictions, rows = {}, {}
    for step in range(6):
        offset = step % len(methods)
        for name in methods[offset:] + methods[:offset]:
            _deadline_guard(deadline)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = monotonic()
            p, calls = _predict(name, x, infer, threshold)
            torch.cuda.synchronize(device)
            elapsed = monotonic() - start
            if not step:
                predictions[name] = p
                rows[name] = dict(**_metrics(p, y, torch), calls=calls, seconds=[], peak_bytes=0)
                continue
            row = rows[name]
            if calls != row["calls"] or not torch.equal(p.argmax(1), predictions[name].argmax(1)):
                raise RuntimeError("Inconsistent repeated inference.")
            row["seconds"].append(elapsed)
            row["peak_bytes"] = max(row["peak_bytes"], torch.cuda.max_memory_allocated(device))
    base = median(rows["pair"]["seconds"])
    for name, row in rows.items():
        t = median(row["seconds"])
        row.update(median_seconds=t, samples_per_second=len(y)/t, savings_vs_pair_pct=100*(1-t/base),
                   units_per_1000=t*rate*1000/(3600*len(y)),
                   vs_pair=_paired(predictions[name], predictions["pair"], y))
    return rows


def _spectral(work, names, splits, torch, device, deadline):
    raw = source.spectral_features(work / "EuroSAT_MS.zip", names, torch, deadline)
    rows, predictions = {}, {}
    for method, indices in (("visible", [3, 2, 1]), ("all13", list(range(13)))):
        ft = {n: x[:, indices].flatten(1) for n, x in raw.items()}
        mean, std = ft["train"].mean(0), ft["train"].std(0).clamp_min(1e-6)
        normalized = {n: (x-mean)/std for n, x in ft.items()}
        head, temp, metadata = _fit(normalized, splits, torch, device, deadline)
        p = (head(normalized["test"].to(device))/temp).softmax(1).cpu()
        predictions[method] = p
        rows[method] = dict(head=metadata, **_metrics(p, splits["test"][1], torch))
    return dict(methods=rows, all13_vs_visible=_paired(predictions["all13"], predictions["visible"], splits["test"][1]))


def run(*, work, stages, approval, review, reference, rate):
    validate(stages, approval, review, reference, rate)
    work = Path(work)
    start = monotonic()
    deadline = start + 900 + 600*len(stages)
    archive = work / "EuroSAT_RGB.zip"
    _archive_identity(archive, deadline)
    regions, identities = read_spatial_manifests(work / "eurosat-spatial-splits", deadline)
    import torch
    from PIL import Image
    from importlib.metadata import version
    import re
    runtime = require_terra_runtime()
    if (torch.cuda.device_count() != 1 or
            not re.search(r"\b(L4|A100)\b", torch.cuda.get_device_name(0).upper())):
        raise RuntimeError("Require one approved L4 or A100.")
    device = torch.device("cuda:0")
    splits, names, seen = source.read_rgb(archive, regions, torch, Image, deadline)
    hashes = {n: sha256(x.numpy().tobytes() + bytes(y.tolist())).hexdigest()
              for n, (x, y) in splits.items()}
    base = dict(schema="openaerialai/landcover/1", seed=source.SEED, labels=source.LABELS,
                per_class=source.COUNTS, manifests=identities, split_sha256=hashes,
                runtime=dict(**runtime, torch=str(torch.__version__), pillow=version("pillow")),
                gpu=torch.cuda.get_device_name(0), units_per_hour=rate)
    results = work / "reports"
    results.mkdir()
    models, heads, metadata = {}, {}, {}
    if any(s != "spectral" for s in stages):
        for key, module in EXPERTS.items():
            folder = work / {"terra": "terramind", "mobile": "mobilenet", "dino": "dinov2"}[key]
            module._weight_identity(folder, deadline)
            models[key] = _encoder("terramind" if key == "terra" else key, module, folder, torch, device, deadline)

        def encode(key, x):
            return EXPERTS[key]._encode_fixed_split(models[key], x, torch, device, deadline, native_study=True)

        for key in models:
            ft = {n: encode(key, splits[n][0]) for n in ("train", "validation", "calibration")}
            head, t, info = _fit(ft, splits, torch, device, deadline)
            heads[key], metadata[key] = (head, t), info

        def infer(key, x):
            head, temp = heads[key]
            return (head(encode(key, x).to(device))/temp).softmax(1).cpu()

        if "cascade" in stages:
            x, y = splits["policy"]
            threshold, curve = _policy(infer("terra", x), infer("mobile", x), y)
    shared = monotonic() - start
    for stage in stages:
        _deadline_guard(deadline)
        began = monotonic()
        print("Starting", stage, flush=True)
        if stage == "spectral":
            report = _spectral(work, names, splits, torch, device, deadline)
            report.update(archive_md5=source.MULTI, rasterio=version("rasterio"))
        elif stage == "external":
            x, y = source.external_test(work / "UCMerced_LandUse.zip", seen, torch, Image, deadline)
            report = dict(heads=metadata, external_sha256=source.EXTERNAL,
                          evaluated_labels=["Forest", "River"], output_classes=K, methods={})
            for method in (*EXPERTS, "pair", "triple"):
                scores, calls = _predict(method, x, infer)
                report["methods"][method] = dict(calls=calls, **_metrics(scores, y, torch))
        else:
            cascade = stage == "cascade"
            methods = ("terra", "pair", "cascade") if cascade else (*EXPERTS, "pair", "triple")
            rows = _benchmark(methods, splits["test"], infer, threshold if cascade else None,
                              rate, torch, device, deadline)
            report = dict(heads=metadata, methods=rows)
            if cascade:
                row = rows["cascade"]
                report.update(threshold=threshold, policy_curve=curve,
                              targets_met=row["vs_pair"]["delta_pp"] >= -1 and row["savings_vs_pair_pct"] >= 25)
        _deadline_guard(deadline)
        report.update(base, stage=stage, shared_seconds=shared, stage_seconds=monotonic()-began)
        _write_json_atomic(results / f"{stage}.json", report)
        print("Saved", results / f"{stage}.json", flush=True)
