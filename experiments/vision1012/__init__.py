"""Two private detection lanes on the same Vision3 tiles."""

import shutil

import torch
from hl.checkpoint import Pause, check, train
from hl.data import load, write
from maps.data import WEIGHTS
from maps.models import training
from safetensors.torch import load_file
from sensors913 import snapshot
from vision3 import ap50, batch, evaluate, get, verify

from openaerialai.tracks.prepare import digest

from .detection import Detector, curve, select, tiled

KINDS = ("faster", "retina")


def prepare(bank, source, deadline, parent):
    manifest = load(parent / "ready.json")
    name, sha = WEIGHTS["det"]
    assets = {name: sha}
    seen = set()
    for part, n in (("train", 1800), ("validation", 400), ("test", 800)):
        stem = "drone-" + part
        for suffix in (".json", ".safetensors"):
            assets[stem + suffix] = manifest["assets"][stem + suffix]
        meta = load(parent / (stem + ".json"))
        if meta["sha"] != assets[stem + ".safetensors"] or len(meta["rows"]) != n:
            raise ValueError("Wrong split " + part)
        for row in meta["rows"]:
            if row["name"] in seen:
                raise ValueError("Repeated scene")
            seen.add(row["name"])
    for key, expected in assets.items():
        check(deadline)
        dest = bank / key
        if not dest.exists() or digest(dest) != expected:
            tmp = bank / (key + ".part")
            shutil.copyfile(parent / key, tmp)
            if digest(tmp) != expected:
                raise ValueError("Changed input " + key)
            tmp.replace(dest)
        print("Verified", key, flush=True)
    write(
        bank / "ready.json",
        {"source": source, "assets": assets, "parent": digest(parent / "ready.json")},
    )
    print("CPU complete. Save private output.", flush=True)


def fit(
    bank, folder, kind, device, deadline, parent, *, factory=None, extra_indices=None
):
    folder.mkdir(exist_ok=True)
    best = folder / "best.safetensors"
    meta = folder / "fit.json"
    cfg = {
        "seed": 42,
        "kind": kind,
        "epochs": 2 if parent else 3,
        "batch": 2,
        "parent": digest(parent) if parent else None,
        "lr": 2e-5 if parent else 5e-5,
    }
    if extra_indices is not None:
        cfg["hard_rows"] = extra_indices
    torch.manual_seed(cfg["seed"])
    net = (factory or Detector)(bank, kind).to(device)
    if meta.exists():
        record = load(meta)
        if record["config"] != cfg or record["sha"] != digest(best):
            raise ValueError("Changed fit")
        net.load_state_dict(load_file(str(best)))
        return net
    if parent:
        net.load_state_dict(load_file(str(parent)))
    data = get(bank, "drone", "train")
    val = get(bank, "drone", "validation")
    indices = list(range(len(data["x"])))
    if extra_indices is not None:
        indices.extend(extra_indices)
    elif parent:
        indices.extend(
            i
            for i, row in enumerate(data["rows"])
            if any((r - l) * (b - t) < 256 for _, l, t, r, b in row["boxes"])
        )
    index = torch.tensor(indices)
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=cfg["lr"], foreach=False
    )
    resume = folder / "resume.pt"
    epoch = (
        torch.load(resume, map_location="cpu", weights_only=True)["epoch"]
        if resume.exists()
        else 0
    )

    def step(ids):
        training(net)
        x, y = batch(data, index[ids.cpu()], "drone", device, True)
        return sum(net(x, y).values())

    def validate():
        nonlocal epoch
        report = evaluate(net, val, "drone", device, deadline)
        epoch += 1
        path = folder / f"epoch-{epoch:02d}.safetensors"
        snapshot(net, path)
        write(path.with_suffix(".json"), {"sha": digest(path), "validation": report})
        score = report["small_AP50"]["mean"]
        print(folder.name, epoch, score, flush=True)
        return score

    record = train(
        net,
        opt,
        folder,
        deadline,
        config=cfg,
        count=len(index),
        device=device,
        loss_fn=step,
        validate=validate,
        maximize=True,
    )
    snapshot(net, best)
    write(meta, dict(**record, config=cfg, sha=digest(best)))
    resume.unlink(missing_ok=True)
    return net


@torch.no_grad()
def predict(net, data, folder, mode, device, deadline):
    folder.mkdir(exist_ok=True)
    net.eval()
    predictions = []
    for i, ids in enumerate(torch.arange(len(data["x"])).split(32)):
        check(deadline)
        path = folder / f"{i}.json"
        if not path.exists():
            rows = []
            for chunk in ids.split(2):
                check(deadline)
                x, _ = batch(data, chunk, "drone", device, False)
                ds = net(x) if mode == "full" else [tiled(net, image) for image in x]
                rows.extend([{k: v.cpu().tolist() for k, v in d.items()} for d in ds])
            write(path, rows)
        predictions.extend(load(path))
    return predictions


def lane_jobs(bank, out, kind, device, deadline):
    parent = None
    for stage in (10, 11):
        check(deadline)
        folder = out / f"{stage}-{kind}"
        if not (folder / "result.json").exists():
            net = fit(bank, folder, kind, device, deadline, parent)
            data = get(bank, "drone", "test")
            boxes = predict(net, data, folder / "test-full", "full", device, deadline)
            path = folder / "boxes.json"
            write(path, boxes)
            test = {
                "AP50": ap50(data["rows"], boxes, False),
                "small_AP50": ap50(data["rows"], boxes, True),
            }
            write(
                folder / "result.json",
                {"test": test, "prediction": path.name, "sha": digest(path)},
            )
            del net, data
        verify(folder)
        parent = folder / "best.safetensors"
    final = out / f"12-{kind}"
    if (final / "result.json").exists():
        return
    final.mkdir(exist_ok=True)
    net = fit(bank, folder, kind, device, deadline, load_parent(out, kind))
    val = get(bank, "drone", "validation")
    curves = {}
    for mode in ("full", "tiles"):
        boxes = predict(
            net, val, folder / ("validation-" + mode), mode, device, deadline
        )
        curves[mode] = curve(val["rows"], boxes)
    mode, t, validation = select(curves)
    write(
        final / "policy.json",
        {
            "mode": mode,
            "threshold": t,
            "parent": digest(parent),
            "validation": validation,
        },
    )
    test = get(bank, "drone", "test")
    reports = {}
    for key in ("full", "tiles"):
        boxes = predict(net, test, folder / ("test-" + key), key, device, deadline)
        operating = curve(test["rows"], boxes)
        reports[key] = {
            "default": operating[0.3],
            "AP50": ap50(test["rows"], boxes, False),
            "small_AP50": ap50(test["rows"], boxes, True),
        }
        if key == mode:
            reports["selected"] = operating[t]
    write(final / "result.json", reports)


def load_parent(out, kind):
    return out / f"10-{kind}" / "best.safetensors"


def execute(bank, out, lane, device, deadline):
    try:
        lane_jobs(bank, out, KINDS[lane], device, deadline)
    except Pause:
        write(out / f"lane{lane}.json", {"complete": False})
        return
    write(out / f"lane{lane}.json", {"complete": True})


def summarize(out):
    weights = {}
    summary = {}
    for kind in KINDS:
        for stage in (10, 11):
            folder = out / f"{stage}-{kind}"
            record, files = verify(folder)
            weights[folder.name] = files
            summary[folder.name] = record["test"]
        final = out / f"12-{kind}"
        if (
            load(final / "policy.json")["parent"]
            != weights[f"11-{kind}"]["best.safetensors"]
        ):
            raise ValueError("Wrong calibration checkpoint")
        summary[final.name] = load(final / "result.json")
    write(out / "weights.json", weights)
    write(out / "summary.json", summary)
