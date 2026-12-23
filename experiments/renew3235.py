"""Private Renew32-35. Source-only training with paired small-object and identity audits."""

import io
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import renew
import renew2
import torch
import torchvision
from frontier import fit
from hl.checkpoint import Pause, check
from hl.data import load, write
from PIL import Image
from renew2.data import crop
from renew2.tracking import retrieval, triplets
from renew711 import focus
from renew1217.router import predictions
from renew1819 import audit, degrade, paired
from renew2023 import cached, detector, e2e, filter_tracks, score, tracks
from safetensors.torch import load_file
from torch.nn import functional as F

from openaerialai.tracks.prepare import digest

LANES = (("32",), ("33", "34", "35"))
BASE = {"32": ("songdo", "28"), "33": ("parking", "person26")}
WEIGHTS = {
    "28": "renew2831/28",
    "person26": "renew2427/person26",
    "air": "vehicle-e2e/air",
}


def prepare(source, end, resume=False):
    marker = e2e.WORK / "pause-renew3235-cpu"
    marker.unlink(missing_ok=True)
    os.environ["HL_PAUSE"] = str(marker)
    signal.signal(signal.SIGINT, lambda *_: marker.touch())
    banks = {
        k: e2e.unique(v + "/ready.json")
        for k, v in {
            "songdo": "renew-data",
            "parking": "renew711-data",
            "air": "vehicle-e2e-data",
            "cache": "renew2831-data",
        }.items()
    }
    paths = {k: e2e.unique(v + "/fit.json") for k, v in WEIGHTS.items()}
    meta = {k: digest(p / "ready.json") for k, p in banks.items()}
    if load(banks["cache"] / "ready.json")["meta"]["data_video"] != meta["air"]:
        raise ValueError("Wrong video bank")
    meta.update({k: digest(p / "fit.json") for k, p in paths.items()})
    meta["source"] = source
    out = e2e.workspace("renew3235-data", meta, resume)
    assets = {}

    def stage(p, name, expected):
        check(end)
        dst = out / name
        if not dst.exists() or digest(dst) != expected:
            tmp = dst.with_suffix(".pending")
            shutil.copyfile(p, tmp)
            if digest(tmp) != expected:
                raise ValueError(name)
            tmp.replace(dst)
        assets[name] = expected

    for k, p in paths.items():
        stage(p / "best.safetensors", k + ".safetensors", load(p / "fit.json")["sha"])
    for k, b in banks.items():
        info = load(b / "ready.json")["assets"]
        if k == "cache":
            names = [f"pyramid-{i}.json" for ids in e2e.SPLITS.values() for i in ids]
        else:
            names = [
                f"{k}-{part}.{ext}"
                for part in ("train", "validation", "test")
                for ext in ("json", "safetensors")
            ]
            if k == "air":
                names += ["validation.json", "test.json", "frames.zip"]
        for name in names:
            stage(b / name, name, info[name])
        print("Staged", k, flush=True)
    seen = set()
    for part in ("train", "validation", "test"):
        ids = {r["id"] for r in load(out / f"air-{part}.json")["rows"]}
        if not ids or ids & seen:
            raise ValueError("Overlapping or empty air split")
        seen.update(ids)
    for domain, _ in BASE.values():
        rows = load(out / f"{domain}-train.json")["rows"]
        ids = [
            i
            for i, r in enumerate(rows)
            if any((b[3] - b[1]) * (b[4] - b[2]) < 1024 for b in r["boxes"])
        ]
        if not ids:
            raise ValueError("No small objects")
        name = domain + "-small.json"
        write(out / name, {"ids": ids})
        assets[name] = digest(out / name)
    write(out / "ready.json", {"source": source, "assets": assets, "private": True})
    print("Ready. Save renew3235-data privately.", flush=True)


def detect(task, folder, bank, device, end):
    domain, parent = BASE[task]
    path = bank / (parent + ".safetensors")

    def build():
        return detector({parent: path}, parent, domain, "cpu")

    ref = build().to(device).eval()
    data = renew.read(bank, domain, "train")
    ids = list(range(len(data[1])))
    small = load(bank / (domain + "-small.json"))["ids"]

    def loss(net, index):
        images, targets = [], []
        for i in index.tolist():
            draw = float(torch.rand(()))
            if draw < 0.35:
                i = small[int(torch.randint(len(small), ()))]
            x, y = renew.batch(data, torch.tensor([i]), device)
            im, t = x[0], y[0]
            if draw < 0.35:
                im, t = focus(im, t, -1)
            elif draw < 0.65:
                im = degrade(x, 2 if draw < 0.55 else 4)[0]
            images.append(im)
            targets.append(t)
        return sum(net[domain](images, targets).values())

    def evaluate(net, part):
        x, y = renew.read(bank, domain, part)
        panels = {}
        for scale in (1, 2, 4):
            labels = renew.LABELS[domain]
            p = cached(folder, f"{part}-{scale}", ref[domain], x, scale, device, end)
            q = [
                r
                for batch in x.split(16)
                for r in predictions(net[domain], degrade(batch, scale), device, end)
            ]
            a, b = audit(y, p, labels), audit(y, q, labels)
            small_a = renew.ap50(y, p, True)["mean"]
            small_b = renew.ap50(y, q, True)["mean"]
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
                "small_parent": small_a,
                "small_candidate": small_b,
                "utility": small_b - small_a + min(0, b["AP50"] - a["AP50"]) - cost,
            }
        return {
            "score": min(v["utility"] for v in panels.values()),
            "panels": panels,
        }

    cfg = {
        "task": task,
        "epochs": 4,
        "lr": 0.000015,
        "batch": 2,
        "seed": 42,
        "parent": digest(path),
        "samples": len(ids),
    }
    return fit(folder, cfg, build, device, end, len(ids), loss, evaluate)[0]


def encoder(path, device):
    net = renew2.model("air")
    net.load_state_dict(load_file(str(path)))
    return net.to(device).eval()


def reid(folder, bank, device, end):
    path = bank / "air.safetensors"
    x, rows = renew2.read(bank, "air", "train")
    pairs = triplets(rows)
    labels = torch.tensor([r["id"] for r in rows])

    def loss(net, ids):
        indices = pairs[ids].flatten()
        sample = x[indices].to(device).float() / 255
        if torch.rand(()) < 0.5:
            sample = sample.flip(-1)
        if torch.rand(()) < 0.5:
            sample = degrade(sample, 2)
        z = net(sample).reshape(len(ids), 3, -1)
        a, b, c = z.unbind(1)
        sim = a @ z.flatten(0, 1).T
        y = labels[indices].to(device)
        other = sim.masked_fill(y[::3, None] == y[None, :], -2).amax(1)
        return (
            F.triplet_margin_loss(a, b, c, margin=0.35)
            + F.relu(0.15 + other - (a * b).sum(1)).mean()
        )

    def evaluate(net, part):
        images, items = renew2.read(bank, "air", part)

        def measure(model):
            features = []
            for batch in images.split(128):
                check(end)
                features.append(model(batch.to(device).float() / 255).cpu())
            return retrieval(torch.cat(features).numpy(), items, "air", part)

        with torch.random.fork_rng(devices=[]):
            a = measure(encoder(path, device))
        b = measure(net)
        return {
            "parent": a,
            "candidate": b,
            "score": b["mAP"] + min(0.0, b["rank1"] - a["rank1"]),
        }

    cfg = {
        "task": "34",
        "batch": 64,
        "lr": 0.0001,
        "epochs": 5,
        "seed": 42,
        "parent": digest(path),
    }
    return fit(
        folder,
        cfg,
        lambda: encoder(path, "cpu"),
        device,
        end,
        len(pairs),
        loss,
        evaluate,
    )[0]


@torch.inference_mode()
def embed(folder, bank, net, device, end, frames):
    folder.mkdir(exist_ok=True)
    result = {}
    with ZipFile(bank / "frames.zip") as z:
        for i, rows in frames.items():
            check(end)
            dst = folder / f"{i}.json"
            if not dst.exists():
                with Image.open(io.BytesIO(z.read(f"{i}.jpg"))) as im:
                    im = im.convert("RGB")
                    crops = []
                    for row in rows:
                        x, y = map(round, row["xy"])
                        crops.append(
                            torch.from_numpy(
                                crop(im.crop((x - 48, y - 48, x + 48, y + 48))).copy()
                            )
                        )
                features = [
                    f
                    for j in range(0, len(crops), 64)
                    for f in net(
                        torch.stack(crops[j : j + 64]).to(device).float() / 255
                    )
                    .cpu()
                    .tolist()
                ]
                write(dst, {"features": features})
            result[i] = [
                dict(r, feature=f)
                for r, f in zip(rows, load(dst)["features"], strict=True)
            ]
    return result


def stitch(rows, frames, gap, cosine):
    # Only join non-overlapping track fragments, never change detection geometry.
    vectors = {
        (i, tuple(r["xy"])): torch.tensor(r["feature"])
        for i, items in frames.items()
        for r in items
    }
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["frame"]):
        groups[row["track"]].append(row)

    def vector(seq):
        return F.normalize(
            torch.stack([vectors[r["frame"], tuple(r["xy"])] for r in seq]).mean(0),
            dim=0,
        )

    root = {}
    active = {}
    for k, seq in groups.items():
        start = seq[0]["frame"]
        pos = torch.tensor(seq[0]["xy"])
        vec = vector(seq[:3])
        costs = []
        active = {key: t for key, t in active.items() if start - t[0] <= gap}
        for key, (t, p, vel, old) in active.items():
            dt = start - t
            if dt <= 0:
                continue
            sim = float(old @ vec)
            dist = float((pos - p - vel * dt).norm())
            if sim >= cosine and dist <= 18 + 4 * dt:
                costs.append((dist + 50 * (1 - sim), key))
        root[k] = k
        if costs:
            active_key = min(costs)[1]
            root[k] = root[active_key]
            del active[active_key]
        t = seq[-1]["frame"]
        p = torch.tensor(seq[-1]["xy"])
        vel = (p - torch.tensor(seq[-min(3, len(seq))]["xy"])) / max(
            1, t - seq[-min(3, len(seq))]["frame"]
        )
        active[k] = (t, p, vel, vector(seq[-3:]))
    return [dict(r, track=root[r["track"]]) for r in rows]


def video(folder, out, bank, device, end):
    net = encoder(out / "34" / "best.safetensors", device)
    result = {}
    for part in ("validation", "test"):
        gt = {int(k): v for k, v in load(bank / (part + ".json")).items()}
        if set(gt) != set(e2e.SPLITS[part]):
            raise ValueError("Frame mismatch")
        if part == "validation":
            gt = {i: gt[i] for i in sorted(gt)[len(gt) // 2 :]}
        original = {
            i: [
                r for r in load(bank / f"pyramid-{i}.json")["rows"] if r["score"] >= 0.5
            ]
            for i in sorted(gt)
        }
        fresh = embed(folder / "features", bank, net, device, end, original)
        scores = {}
        for frames, mode in ((original, "old"), (fresh, "new")):
            raw = filter_tracks(tracks(frames, 0.5, 0.45), 4)
            for gap, similarity in ((0, 0.0), (5, 0.9), (9, 0.8)):
                check(end)
                key = f"{mode}-{gap}"
                path = folder / f"{part}-{key}.json"
                if not path.exists():
                    tr = stitch(raw, frames, gap, similarity) if gap else raw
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


def worker(lane, out, end):
    bank = e2e.unique("renew3235-data/ready.json")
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
            torch.manual_seed(42)
            print("Starting", task, flush=True)
            if task in BASE:
                report = detect(task, folder, bank, device, end)
            elif task == "34":
                report = reid(folder, bank, device, end)
            else:
                report = video(folder, out, bank, device, end)
            write(dst, report)
            torch.cuda.empty_cache()
        if task != "35":
            renew.verify(folder)
    write(progress, {"done": len(tasks), "current": None})


def run(source, minutes, resume):
    deadline = time.monotonic() + minutes * 60
    marker = e2e.WORK / "pause-renew3235"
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
    bank = e2e.unique("renew3235-data/ready.json")
    ready = load(bank / "ready.json")
    if ready["source"] != source or not ready["private"]:
        raise ValueError("Wrong CPU build")
    identity["cpu"] = digest(bank / "ready.json")
    for name, sha in ready["assets"].items():
        check(deadline)
        if digest(bank / name) != sha:
            raise ValueError(name)
    out = e2e.workspace("renew3235", identity, resume)

    def launch(i):
        rc = subprocess.run(
            [sys.executable, "-m", "renew3235", str(i), str(out), str(deadline)],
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
            if name != "35":
                _, weights[name] = renew.verify(out / name)
    print("Complete. Keep renew3235 private.", flush=True)
    write(out / "weights.json", weights)
    write(out / "summary.json", reports)


if __name__ == "__main__":
    try:
        worker(int(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
    except Pause:
        sys.exit(75)
