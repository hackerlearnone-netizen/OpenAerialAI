"""Private two-lane quality routing, class fusion and detector continuation."""

import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import renew
import torch
import torchvision
from frontier import fit
from hl.checkpoint import Pause, check
from hl.data import load, write
from renew711 import architecture, focus
from renew1217.router import predictions
from renew1819 import SCALES, audit, degrade, paired
from safetensors.torch import load_file
from torchvision.ops import box_iou, nms
from vehicle_e2e import run as e2e

from openaerialai.tracks.prepare import digest

TASKS = {
    "person26": ("parking", "people", "person12", "person18", 0, "renew711-data"),
    "tiny27": ("songdo", "small", "tiny13", "tiny19", 3, "renew-data"),
}


def inputs(task):
    _, _, old, new, _, name = TASKS[task]
    bank = e2e.unique(name + "/ready.json")
    paths = {
        n: e2e.unique(f"renew{run}/{n}/fit.json") / "best.safetensors"
        for n, run in [(old, 1217), (new, 1819)]
    }
    return bank, paths


def identity(task, end):
    bank, paths = inputs(task)
    info = {"bank": digest(bank / "ready.json")}
    for n, p in paths.items():
        check(end)
        info[n] = digest(p)
        if info[n] != load(p.parent / "fit.json")["sha"]:
            raise ValueError(n)
    for k, h in load(bank / "ready.json")["assets"].items():
        check(end)
        if digest(bank / k) != h:
            raise ValueError("Changed input " + k)
    return info


def sharpness(x):
    gray = x.float().mean(1)

    def energy(z):
        return z.abs().mean((1, 2))

    return (
        (energy(gray.diff(n=2, dim=1)) + energy(gray.diff(n=2, dim=2)))
        / (energy(gray.diff(dim=1)) + energy(gray.diff(dim=2))).clamp_min(0.01)
    ).tolist()


def prepare(source, end):
    folder = e2e.WORK / "renew2427-data"
    folder.mkdir(exist_ok=True)
    results = {}
    for task, (domain, _, _, _, label, _) in TASKS.items():
        info = identity(task, end)
        dst = folder / (task + ".json")
        if not dst.exists():
            bank, _ = inputs(task)
            x, rows = renew.read(bank, domain, "train")
            positives = [
                i
                for i, r in enumerate(rows)
                if any(b[0] == label + 1 for b in r["boxes"])
            ]
            if not positives:
                raise ValueError("Missing positives")
            stats = {str(f): [] for f in SCALES}
            for b in x[:256].split(8):
                check(end)
                for f in SCALES:
                    stats[str(f)].extend(sharpness(degrade(b, f)))
            values = torch.tensor([v for group in stats.values() for v in group])
            cuts = torch.quantile(values, torch.tensor([0.25, 0.5, 0.75])).tolist()
            write(
                dst,
                {
                    "inputs": info,
                    "positives": positives,
                    "cuts": cuts,
                    "source": source,
                },
            )
        row = load(dst)
        if row["source"] != source or row["inputs"] != info:
            raise ValueError("Changed sources")
        results[task] = digest(dst)
        print("Prepared", task, len(row["positives"]), flush=True)
        del row
    write(folder / "ready.json", {"source": source, "files": results, "private": True})


def combine(a, b, modes):
    out = {"boxes": [], "scores": [], "labels": []}
    for label, mode in enumerate(modes, 1):
        detections = [
            (box, s)
            for p in ([a, b] if mode == "both" else [a if mode == "old" else b])
            for box, s, c in zip(p["boxes"], p["scores"], p["labels"], strict=True)
            if c == label
        ]
        if not detections:
            continue
        boxes, scores = zip(*detections, strict=True)
        indices = (
            nms(
                torch.tensor(boxes, dtype=torch.float),
                torch.tensor(scores, dtype=torch.float),
                0.5,
            ).tolist()
            if mode == "both"
            else range(len(boxes))
        )
        for i in indices:
            out["boxes"].append(boxes[i])
            out["scores"].append(scores[i])
            out["labels"].append(label)
    return out


def views(old, new, detail, cut, modes=None):
    result = []
    for a, b, d in zip(old, new, detail, strict=True):
        if modes is None:
            result.append(a if d >= cut else b)
        else:
            result.append(combine(a, b, modes[int(d < cut)]))
    return result


def utility(a, b):
    delta = paired(a, b)
    lost = sum(
        r["hits"]["lost"] + r["clean"]["lost"] for r in delta["changes"].values()
    )
    fp = sum(max(0, c["fp"] - a["classes"][k]["fp"]) for k, c in b["classes"].items())
    return b["AP50"] - lost / max(1, a["frames"]) - 0.0001 * fp


def choose(banks, cuts, labels, end=float("inf")):
    candidates = [-1.0, *cuts, 10.0]
    controls = {f: audit(rows, old, labels) for f, (rows, old, _, _) in banks.items()}

    def rank(cut):
        check(end)
        return sum(
            utility(controls[f], audit(rows, views(a, b, d, cut), labels))
            for f, (rows, a, b, d) in banks.items()
        )

    cut = max(candidates, key=rank)
    modes = []
    for low in (False, True):
        choices = []
        for j, label in enumerate(labels, 1):
            check(end)
            rows = []
            opts = {m: [] for m in ("old", "new", "both")}
            for truth, a, b, d in banks.values():
                for gt, left, right, v in zip(truth, a, b, d, strict=True):
                    if (v < cut) != low:
                        continue
                    rows.append(
                        {"boxes": [[1, *box[1:]] for box in gt["boxes"] if box[0] == j]}
                    )
                    for mode, items in opts.items():
                        p = combine(left, right, ["old"] * (j - 1) + [mode])
                        ids = [i for i, c in enumerate(p["labels"]) if c == j]
                        items.append(
                            {
                                k: [1 if k == "labels" else values[i] for i in ids]
                                for k, values in p.items()
                            }
                        )
            if not any(r["boxes"] for r in rows):
                choices.append("new" if low else "old")
                continue
            reports = {m: audit(rows, values, [label]) for m, values in opts.items()}
            choices.append(max(opts, key=lambda m: utility(reports["old"], reports[m])))
        modes.append(choices)
    return {"cut": cut, "modes": modes, "labels": labels}


def network(path, domain, base):
    net = torch.nn.ModuleDict({domain: architecture(base)})
    net.load_state_dict(load_file(str(path)))
    return net


def cached(folder, key, net, x, f, device, end):
    result = []
    dest = folder / key
    dest.mkdir(exist_ok=True)
    for i, b in enumerate(x.split(24)):
        check(end)
        p = dest / f"{i}.json"
        if not p.exists():
            if net is None:
                raise ValueError(
                    "Missing cached parent predictions. Restore complete private output."
                )
            write(p, {"rows": predictions(net, degrade(b, f), device, end)})
        result.extend(load(p)["rows"])
    if len(result) != len(x):
        raise ValueError("Partial cache")
    return result


def infer(policy, old, new, x, device, end):
    detail = sharpness(x)
    a = predictions(old.eval(), x, device, end)
    b = predictions(new.eval(), x, device, end)
    return views(a, b, detail, policy["cut"], policy["modes"])


def benchmark(folder, task, info, bank, paths, device, end):
    domain, base, old, new, _, _ = TASKS[task]
    labels = renew.LABELS[domain]
    nets = [
        network(paths[n], domain, base).to(device).eval()[domain] for n in (old, new)
    ]
    for part in ("validation", "test"):
        dst = folder / "policy.json"
        if part == "validation" and dst.exists():
            continue
        banks = {}
        x, rows = renew.read(bank, domain, part)
        for f in SCALES:
            detail = [v for b in x.split(12) for v in sharpness(degrade(b, f))]
            a, b = [
                cached(folder, f"{part}-{f}-{i}", net, x, f, device, end)
                for i, net in enumerate(nets)
            ]
            banks[f] = (rows, a, b, detail)
        if part == "validation":
            write(dst, choose(banks, info["cuts"], labels, end))
            del x, banks
        else:
            policy = load(dst)
            result = {}
            for f, (y, a, b, d) in banks.items():
                check(end)
                controls = {"old": audit(y, a, labels), "new": audit(y, b, labels)}
                for stage, modes in (("24", None), ("25", policy["modes"])):
                    scores = audit(y, views(a, b, d, policy["cut"], modes), labels)
                    result[f"{stage}-{f}"] = {
                        "scores": scores,
                        "comparisons": {
                            k: paired(v, scores) for k, v in controls.items()
                        },
                    }
            return {"policy": policy, "tests": result}


def bad_frame(r, p, label):
    boxes = [
        b
        for b, c, s in zip(p["boxes"], p["labels"], p["scores"], strict=True)
        if c == label and s >= 0.5
    ]
    gt = [b[1:] for b in r["boxes"] if b[0] == label]
    if not boxes or not gt:
        return bool(boxes or gt)
    overlap = box_iou(torch.Tensor(boxes), torch.Tensor(gt))
    return bool(
        (overlap.max(1).values < 0.5).any() or (overlap.max(0).values < 0.5).any()
    )


def worker(task, out, end, device=None):
    domain, base, _, new, label, _ = TASKS[task]
    bank, paths = inputs(task)
    info = load(e2e.unique("renew2427-data/ready.json") / (task + ".json"))
    device = device or torch.device("cuda:0")
    folder = out / task
    folder.mkdir(exist_ok=True)
    routing = folder / "routing.json"
    if not routing.exists():
        print(task, "24-25", flush=True)
        write(routing, benchmark(folder, task, info, bank, paths, device, end))
    if (folder / "result.json").exists():
        renew.verify(folder)
        return
    print(task, "training", flush=True)
    data = renew.read(bank, domain, "train")

    def build():
        return network(paths[new], domain, base)

    hard = folder / "hard.json"
    if not hard.exists():
        pred = cached(
            folder, "train", build().to(device).eval()[domain], data[0], 1, device, end
        )
        write(
            hard,
            {
                "ids": [
                    i
                    for i, (r, p) in enumerate(zip(data[1], pred, strict=True))
                    if bad_frame(r, p, label + 1)
                ]
            },
        )
        del pred
    difficult = load(hard)["ids"] or info["positives"]

    def loss(net, ids):
        images, targets = [], []
        for i in ids.tolist():
            draw = torch.rand(()).item()
            if draw < 0.45:
                pool = difficult if draw < 0.25 else info["positives"]
                i = pool[int(torch.randint(len(pool), ()))]
            x, t = renew.batch(data, torch.tensor([i]), device)
            image, target = x[0], t[0]
            draw = torch.rand(()).item()
            if draw < (0.3 if label == 3 else 0.12):
                image, target = focus(image, target, label)
            elif draw > 0.7:
                image = degrade(x, 2 if draw < 0.9 else 4)[0]
            images.append(image)
            targets.append(target)
        return sum(net[domain](images, targets).values())

    def evaluate(net, part):
        x, rows = renew.read(bank, domain, part)
        scores = {}
        gains = []
        for f in SCALES:
            ref = cached(folder, f"{part}-{f}-1", None, x, f, device, end)
            a = audit(rows, ref, renew.LABELS[domain])
            p = []
            for b in x.split(16):
                p.extend(predictions(net[domain], degrade(b, f), device, end))
            v = audit(rows, p, renew.LABELS[domain])
            scores[str(f)] = {"parent": a, "candidate": v, **paired(a, v)}
            gains.append(utility(a, v) - a["AP50"])
        return {"score": min(gains) + sum(gains) / 3, "scales": scores}

    torch.manual_seed(42)
    config = {
        "task": task,
        "seed": 42,
        "epochs": 4,
        "lr": 0.00002,
        "batch": 2,
        "parent": digest(paths[new]),
    }
    fit(folder, config, build, device, end, len(data[1]), loss, evaluate)


def run(source, minutes, resume):
    end = time.monotonic() + 60 * minutes
    if torch.cuda.device_count() != 2 or not all(
        "T4" in torch.cuda.get_device_name(i) for i in range(2)
    ):
        raise RuntimeError("Select dual T4")
    marker = e2e.WORK / "pause-renew2427"
    marker.unlink(missing_ok=True)
    os.environ["HL_PAUSE"] = str(marker)
    signal.signal(signal.SIGINT, lambda *_: marker.touch())
    folder = e2e.unique("renew2427-data/ready.json")
    ready = load(folder / "ready.json")
    if ready["source"] != source or not ready["private"]:
        raise ValueError("Use matching CPU preparation")
    for task in TASKS:
        dst = folder / (task + ".json")
        if (
            digest(dst) != ready["files"][task]
            or identity(task, end) != load(dst)["inputs"]
        ):
            raise ValueError("Changed inputs")
    out = e2e.workspace(
        "renew2427",
        {
            "source": source,
            "ready": digest(folder / "ready.json"),
            "torch": str(torch.__version__),
            "vision": str(torchvision.__version__),
        },
        resume,
    )

    def launch(pair):
        i, task = pair
        rc = subprocess.run(
            [sys.executable, "-m", "renew2427", task, str(out), str(end)],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i)),
            start_new_session=True,
            check=False,
        ).returncode
        if rc not in (0, 75):
            marker.touch()
        return rc

    with ThreadPoolExecutor(2) as pool:
        codes = list(pool.map(launch, enumerate(TASKS)))
    if any(c not in (0, 75) for c in codes):
        raise RuntimeError(str(codes))
    if 75 in codes:
        raise Pause()
    results, weights = {}, {}
    for task in TASKS:
        metrics, weights[task] = renew.verify(out / task)
        results[task] = {
            "training": metrics,
            "routing": load(out / task / "routing.json"),
        }
    write(out / "weights.json", weights)
    write(out / "summary.json", results)
    print("Complete. Keep results private.", flush=True)


if __name__ == "__main__":
    try:
        worker(sys.argv[1], Path(sys.argv[2]), float(sys.argv[3]))
    except Pause:
        sys.exit(75)
