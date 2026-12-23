"""Private follow-up to Renew20-23. Frozen detection caches, train-only mining."""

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
from renew1217.router import predictions
from renew1819 import audit, degrade, paired
from renew2023 import (
    cached,
    detector,
    e2e,
    filter_tracks,
    rank,
    retrieval,
    score,
    split,
    tracks,
)
from safetensors.torch import load_file
from torch.nn import functional as F
from torchvision.ops import box_iou

from openaerialai.tracks.prepare import digest

LANES = (("28", "30", "31"), ("29", "C", "D"))
BANKS = {
    "songdo": "renew-data",
    "hit": "renew1217-data",
    "vision": "vision59-data",
    "video": "vehicle-e2e-data",
}


def inputs():
    banks = {k: e2e.unique(v + "/ready.json") for k, v in BANKS.items()}
    prior = e2e.unique("renew2023/summary.json")
    paths = {k: prior / k / "best.safetensors" for k in ("21", "A", "B")}
    paths["tiny19"] = e2e.unique("renew1819/tiny19/fit.json") / "best.safetensors"
    return banks, paths, prior


def fingerprint(source, banks, paths):
    meta = {"source": source}
    for key, path in paths.items():
        sha = digest(path)
        if sha != load(path.parent / "fit.json")["sha"]:
            raise ValueError(key)
        meta[key] = sha
    for k, b in banks.items():
        meta["data_" + k] = digest(b / "ready.json")
    return meta


def prepare(source, end, resume=False):
    marker = e2e.WORK / "pause-renew2831-cpu"
    marker.unlink(missing_ok=True)
    os.environ["HL_PAUSE"] = str(marker)
    signal.signal(signal.SIGINT, lambda *_: marker.touch())
    banks, paths, prior = inputs()
    meta = fingerprint(source, banks, paths)
    if not {"20", "21", "22", "23", "A", "B"} <= set(load(prior / "summary.json")):
        raise ValueError("Incomplete Renew20-23")
    folder = e2e.workspace("renew2831-data", meta, resume)
    for k, b in banks.items():
        for name, sha in load(b / "ready.json")["assets"].items():
            check(end)
            if k == "vision" and not name.startswith(("search-", "reid-")):
                continue
            if digest(b / name) != sha:
                raise ValueError(name)
    seen = set()
    for part in ("train", "validation", "test"):
        ids = {
            int(s.split("_")[0])
            for s in load(banks["vision"] / f"reid-{part}.json")["rows"]
        }
        if ids & seen:
            raise ValueError("Vehicle ID overlap")
        seen.update(ids)
        for k in ("songdo", "hit"):
            if not (banks[k] / f"{k}-{part}.safetensors").is_file():
                raise ValueError(k)
    assets = {}
    for part, frames in e2e.SPLITS.items():
        if set(load(banks["video"] / (part + ".json"))) != set(map(str, frames)):
            raise ValueError("Frame mismatch")
        for name in ("pyramid", "tiny19"):
            for i in frames:
                check(end)
                key = f"{name}-{i}.json"
                dst = folder / key
                if not dst.exists():
                    rows = load(prior / "22" / name / part / f"{i}.json")["rows"]
                    write(dst, {"rows": [r for r in rows if r["score"] >= 0.3]})
                assets[key] = digest(dst)
            print("Indexed", part, name, flush=True)
    write(folder / "ready.json", {"meta": meta, "assets": assets})
    print("Ready. Save the complete private renew2831-data folder.", flush=True)


def thermal(x, rows):
    return x.expand(-1, 3, -1, -1), [
        {"boxes": [b for b in r["boxes"] if b[0] in (1, 2)]} for r in rows
    ]


def hard(row, pred):
    for k in set(pred["labels"]):
        boxes = [
            b
            for b, c, s in zip(
                pred["boxes"], pred["labels"], pred["scores"], strict=True
            )
            if c == k and s >= 0.5
        ]
        gt = [b[1:] for b in row["boxes"] if b[0] == k]
        if boxes and (
            not gt
            or len(boxes) > len(gt)
            or (box_iou(torch.Tensor(boxes), torch.Tensor(gt)).amax(1) < 0.5).any()
        ):
            return True
    return False


def detect(task, folder, banks, paths, device, end):
    hit = task == "29"
    domain, parent, key = (
        ("parking", "21", "hit") if hit else ("songdo", "tiny19", "songdo")
    )

    def read(part):
        d = renew.read(banks[key], key, part)
        return thermal(*d) if hit else d

    def build():
        return detector(paths, parent, domain, "cpu")

    data = read("train")
    ids = list(range(len(data[1])))
    ref = build().to(device).eval()
    if not hit:
        p = cached(folder, "train", ref[domain], data[0], 1, device, end)
        ids.extend(
            [i for i, (r, v) in enumerate(zip(data[1], p, strict=True)) if hard(r, v)]
        )

    def loss(net, index):
        x, y = renew.batch(data, torch.tensor([ids[i] for i in index.tolist()]), device)
        if hit and torch.rand(()) < 0.3:
            x = 1 - x
        if not hit and torch.rand(()) < 0.4:
            x = degrade(x, 2 if torch.rand(()) < 0.5 else 4)
        return sum(net[domain](x, y).values())

    def evaluate(net, part):
        x, y = read(part)
        panels = {}
        for scale in (1,) if hit else (1, 2, 4):
            labels = renew.LABELS[key][:2] if hit else renew.LABELS[key]
            a = audit(
                y,
                cached(folder, f"{part}-{scale}", ref[domain], x, scale, device, end),
                labels,
            )
            b = audit(
                y,
                [
                    r
                    for batch in x.split(16)
                    for r in predictions(
                        net[domain], degrade(batch, scale), device, end
                    )
                ],
                labels,
            )
            delta = paired(a, b)
            cost = sum(
                (
                    max(0, v["fp"] - a["classes"][k]["fp"])
                    + delta["changes"][k]["hits"]["lost"]
                    + delta["changes"][k]["clean"]["lost"]
                )
                / max(1, v["support"])
                for k, v in b["classes"].items()
            )
            panels[str(scale)] = {
                "parent": a,
                "candidate": b,
                **delta,
                "utility": b["AP50"] - a["AP50"] - cost,
            }
        return {"score": min(v["utility"] for v in panels.values()), "panels": panels}

    cfg = {
        "task": task,
        "epochs": 4,
        "lr": 0.000015,
        "batch": 2,
        "seed": 42,
        "parent": digest(paths[parent]),
        "samples": len(ids),
    }
    return fit(folder, cfg, build, device, end, len(ids), loss, evaluate)[0]


def video_data(bank, cache, part, end):
    truth = {int(k): v for k, v in load(bank / (part + ".json")).items()}
    if set(truth) != set(e2e.SPLITS[part]):
        raise ValueError("Incomplete video")
    frames = {}
    for i in sorted(truth):
        check(end)
        frames[i] = [
            load(cache / f"{name}-{i}.json")["rows"] for name in ("pyramid", "tiny19")
        ]
    return truth, frames


def near(rows, previous):
    if not rows or not previous:
        return torch.zeros(len(rows))
    a, b = (
        torch.tensor([r["xy"] for r in group], dtype=torch.float32)
        for group in (rows, previous)
    )
    return (
        (1 - torch.cdist(a, b) / 48).clamp_min(0)
        * torch.tensor([r["score"] for r in previous])
    ).amax(1)


def features(frames):
    values = {}
    for i, (rows, other) in frames.items():
        if not rows:
            continue
        t = torch.tensor(
            [
                [
                    r["score"],
                    (r["box"][2] - r["box"][0]) / 100,
                    (r["box"][3] - r["box"][1]) / 100,
                ]
                for r in rows
            ]
        )
        prev = frames.get(i - 1, ([], []))[0]
        values[i] = torch.column_stack((t, near(rows, prev), near(rows, other)))
    return values


def samples(frames, truth):
    xs, ys = [], []
    for i, x in features(frames).items():
        claimed = set()
        for j, r in sorted(enumerate(frames[i][0]), key=lambda item: -item[1]["score"]):
            candidates = sorted(
                (sum((a - b) ** 2 for a, b in zip(r["xy"], v["xy"], strict=True)), k)
                for k, v in enumerate(truth[i])
            )
            close = [k for distance, k in candidates if distance <= 32**2]
            match = next(
                (
                    k
                    for k in close
                    if not truth[i][k].get("ignore") and k not in claimed
                ),
                None,
            )
            if match is None and any(truth[i][k].get("ignore") for k in close):
                continue
            if match is not None:
                claimed.add(match)
            xs.append(x[j])
            ys.append(float(match is not None))
    if len(set(ys)) != 2:
        raise ValueError("Missing video calibration class")
    return torch.stack(xs), torch.tensor(ys)


def calibrator():
    return torch.nn.Sequential(
        torch.nn.Linear(5, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1)
    )


@torch.no_grad()
def reweight(frames, net, device):
    x = features(frames)
    result = {}
    for i, (rows, _) in frames.items():
        scores = net(x[i].to(device)).sigmoid().flatten().cpu().tolist() if rows else []
        result[i] = [
            dict(r, score=0.55 * r["score"] + 0.45 * p)
            for r, p in zip(rows, scores, strict=True)
        ]
    return result


def video(task, out, bank, cache, device, end):
    folder = out / task
    truth, frames = video_data(bank, cache, "validation", end)
    first = set(sorted(truth)[: len(truth) // 2])

    def panel(part):
        if part == "test":
            return video_data(bank, cache, part, end)
        return tuple(
            {k: v for k, v in data.items() if k not in first}
            for data in (truth, frames)
        )

    if task == "30":
        x, y = samples({k: frames[k] for k in first}, truth)

        def loss(net, ids):
            return F.binary_cross_entropy_with_logits(
                net(x[ids].to(device)).flatten(), y[ids].to(device)
            )

        def evaluate(net, part):
            gt, rows = panel(part)
            a, b = samples(rows, gt)
            prob = net(a.to(device)).flatten().sigmoid().cpu()
            raw = a[:, 0]

            def counts(p):
                return {
                    "tp": int(((p >= 0.5) & (b == 1)).sum()),
                    "fp": int(((p >= 0.5) & (b == 0)).sum()),
                    "brier": float((p - b).square().mean()),
                }

            result = counts(0.55 * raw + 0.45 * prob)
            return {
                "parent": counts(raw),
                "candidate": result,
                "score": -result["brier"],
            }

        return fit(
            folder,
            {"task": task, "epochs": 6, "batch": 128, "lr": 0.005, "seed": 42},
            calibrator,
            device,
            end,
            len(y),
            loss,
            evaluate,
        )[0]
    model = calibrator()
    model.load_state_dict(load_file(str(out / "30" / "best.safetensors")))
    result = {}
    for part in ("validation", "test"):
        gt, rows = panel(part)
        streams = {
            "raw": {i: v[0] for i, v in rows.items()},
            "adjusted": reweight(rows, model.to(device).eval(), device),
        }
        scores = {}
        for mode, threshold, w, hits in [
            ("raw", 0.5, 0.45, 4),
            ("raw", 0.65, 0.45, 4),
            ("adjusted", 0.5, 0.45, 4),
            ("adjusted", 0.45, 0.7, 4),
            ("adjusted", 0.55, 0.45, 6),
            ("adjusted", 0.5, 0.7, 6),
        ]:
            check(end)
            key = f"{mode}-{threshold}-{w}-{hits}"
            path = folder / f"{part}-{key}.json"
            if not path.exists():
                tr = filter_tracks(tracks(streams[mode], threshold, w), hits)
                metrics = score(gt, tr)
                metrics["by_frame"] = [
                    score({i: g}, [r for r in tr if r["frame"] == i])["TP"]
                    for i, g in gt.items()
                    if any(not a.get("ignore") for a in g)
                ]
                write(path, {"tracks": tr, "metrics": metrics})
            v = load(path)["metrics"]
            base = next(iter(scores.values()), v)
            v["lost_frames"] = sum(
                a < b for a, b in zip(v["by_frame"], base["by_frame"], strict=True)
            )
            v["review"] = bool(
                v["lost_frames"]
                or any(v[k] > base[k] for k in ("FP", "FN", "switches"))
                or v["IDF1"] < base["IDF1"]
            )
            scores[key] = v
        if part == "validation":
            chosen = max(
                (k for k, v in scores.items() if not v["review"]),
                key=lambda k: (scores[k]["IDF1"], scores[k]["MOTA"]),
            )
            write(folder / "policy.json", {"chosen": chosen})
        result[part] = scores
    return {"chosen": chosen, "panels": result}


def search(task, folder, bank, path, device, end):
    task = {"C": "A", "D": "B"}[task]
    key, kind = ("reid", "gem") if task == "A" else ("search", "dual")

    def read(part):
        return load_file(str(bank / f"{key}-{part}.safetensors"))

    if task == "A":
        seen = set()
        for part in ("train", "validation", "test"):
            ids = {
                int(s.split("_")[0]) for s in load(bank / f"reid-{part}.json")["rows"]
            }
            if ids & seen:
                raise ValueError("Overlapping vehicle IDs")
            seen.update(ids)
    train = read("train")
    x, y = train["x"], train["y"]
    groups = y.reshape(-1, 4)
    if not (groups == groups[:, 0, None]).all():
        raise ValueError("Unexpected identity groups")

    def build():
        net = retrieval.Encoder(bank, kind, int(y.max()) + 1)
        net.load_state_dict(load_file(str(path)))
        return net

    teacher = build().to(device).eval().requires_grad_(False)

    def loss(net, ids):
        net.eval()  # Keep frozen and trainable BatchNorm buffers stable across resumes.
        idx = (ids[:, None] * 4 + torch.arange(4)).flatten()
        batch = x[idx].to(device)
        labels = y[idx].to(device)
        with torch.no_grad():
            target = teacher(batch)
        if torch.rand(()) < 0.4:
            batch = degrade(batch, 2)
        if torch.rand(()) < 0.5:
            batch = batch.flip(-1)
        z = net(batch)
        logits = 20 * F.linear(z, F.normalize(net.head.weight, dim=1))
        same = labels[:, None] == labels[None]
        sim = z @ z.T
        pos = sim.masked_fill(~same, 2).amin(1)
        neg = sim.masked_fill(same, -2).amax(1)
        return (
            2 * (1 - (target * z).sum(1)).mean()
            + F.cross_entropy(logits, labels, label_smoothing=0.05)
            + F.relu(0.3 + neg - pos).mean()
        )

    def evaluate(net, part):
        d = read(part)
        q, g = split(d, task)
        cache = folder / f"parent-{part}.json"
        if not cache.exists():
            with torch.random.fork_rng(devices=[]):
                ref = retrieval.encode(teacher, d["x"], device, end)
            write(cache, rank(ref, d["y"], q, g, task == "B"))
        parent = load(cache)
        z = retrieval.encode(net, d["x"], device, end)
        variants = {}
        ref = retrieval.encode(teacher, d["x"], device, end)
        for alpha, expand in [(1.0, task == "B"), (0.5, task == "B"), (0.25, False)]:
            r = rank(
                F.normalize(alpha * z + (1 - alpha) * ref, dim=1), d["y"], q, g, expand
            )
            r["lost"] = len(set(parent["hits"]) - set(r["hits"]))
            r["gained"] = len(set(r["hits"]) - set(parent["hits"]))
            r["review"] = bool(
                r["lost"] or r["mAP"] < parent["mAP"] or r["rank5"] < parent["rank5"]
            )
            r["utility"] = r["mAP"] - r["lost"] / len(q) - 3 * r["review"]
            variants[f"{alpha}-{expand}"] = r
        if part == "validation":
            chosen = max(variants, key=lambda k: variants[k]["utility"])
        else:
            epoch = load(folder / "fit.json")["epoch"]
            chosen = load(folder / f"epoch-{epoch:02d}.json")["validation"]["chosen"]
        return {
            "parent": parent,
            "variants": variants,
            "chosen": chosen,
            "score": variants[chosen]["utility"],
        }

    cfg = {
        "task": "C" if task == "A" else "D",
        "seed": 42,
        "batch": 8,
        "epochs": 4,
        "lr": 0.000015,
        "parent": digest(path),
    }
    return fit(folder, cfg, build, device, end, len(groups), loss, evaluate)[0]


def worker(lane, out, end):
    banks, paths, _prior = inputs()
    cache = e2e.unique("renew2831-data/ready.json")
    device = torch.device("cuda:0")
    tasks = LANES[lane]
    progress = out / f"lane{lane}.json"
    for i, task in enumerate(tasks):
        check(end)
        folder = out / task
        folder.mkdir(exist_ok=True)
        write(progress, {"done": i, "current": task})
        dst = folder / "report.json"
        if not dst.exists():
            print("Starting", task, flush=True)
            torch.manual_seed(42)
            if task in ("28", "29"):
                result = detect(task, folder, banks, paths, device, end)
            elif task in ("30", "31"):
                result = video(task, out, banks["video"], cache, device, end)
            else:
                result = search(
                    task,
                    folder,
                    banks["vision"],
                    paths[{"C": "A", "D": "B"}[task]],
                    device,
                    end,
                )
            write(dst, result)
            torch.cuda.empty_cache()
        if task in ("28", "29", "30", "C", "D"):
            renew.verify(folder)
        print("Complete", task, flush=True)
    write(progress, {"done": len(tasks), "current": None})


def run(source, minutes, resume):
    deadline = time.monotonic() + minutes * 60
    marker = e2e.WORK / "pause-renew2831"
    marker.unlink(missing_ok=True)
    os.environ["HL_PAUSE"] = str(marker)
    signal.signal(signal.SIGINT, lambda *_: marker.touch())
    if torch.cuda.device_count() != 2 or not all(
        "T4" in torch.cuda.get_device_name(i) for i in range(2)
    ):
        raise RuntimeError("Select dual T4")
    identity = {
        "source": source,
        "torch": str(torch.__version__),
        "vision": str(torchvision.__version__),
    }
    banks, paths, _prior = inputs()
    cache = e2e.unique("renew2831-data/ready.json")
    ready = load(cache / "ready.json")
    if ready["meta"] != fingerprint(source, banks, paths):
        raise ValueError("Repeat CPU preparation with matching inputs")
    identity["cpu"] = digest(cache / "ready.json")
    banks["cpu"] = cache
    for key, path in paths.items():
        sha = digest(path)
        if load(path.parent / "fit.json")["sha"] != sha:
            raise ValueError("Modified checkpoint " + key)
        identity[key] = sha
    for key, bank in banks.items():
        identity["bank_" + key] = digest(bank / "ready.json")
        for name, sha in load(bank / "ready.json")["assets"].items():
            if key == "vision" and not name.startswith(("reid-", "search-")):
                continue
            check(deadline)
            if digest(bank / name) != sha:
                raise ValueError(name)
    out = e2e.workspace("renew2831", identity, resume)

    def launch(i):
        rc = subprocess.run(
            [sys.executable, "-m", "renew2831", str(i), str(out), str(deadline)],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i)),
            start_new_session=True,
            check=False,
        ).returncode
        if rc not in (0, 75):
            marker.touch()
        return rc

    with ThreadPoolExecutor(2) as pool:
        codes = list(pool.map(launch, range(2)))
    if any(c not in (0, 75) for c in codes):
        raise RuntimeError(str(codes))
    if 75 in codes:
        raise Pause()
    reports, weights = {}, {}
    for lane in LANES:
        for name in lane:
            reports[name] = load(out / name / "report.json")
            if name in ("28", "29", "30", "C", "D"):
                _, weights[name] = renew.verify(out / name)
    print("Complete. Keep renew2831 private.", flush=True)
    write(out / "weights.json", weights)
    write(out / "summary.json", reports)


if __name__ == "__main__":
    try:
        worker(int(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
    except Pause:
        sys.exit(75)
