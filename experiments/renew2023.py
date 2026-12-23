"""Private controlled detector, tracking and retrieval experiments."""

import io
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import renew
import torch
import torchvision
from frontier import fit
from hl.checkpoint import Pause, check
from hl.data import load, write
from PIL import Image
from renew711 import architecture, restore
from renew711.policy import filter_tracks
from renew1217.router import predictions
from renew1819 import SCALES, audit, degrade, paired
from safetensors.torch import load_file
from torch.nn import functional as F
from vehicle_e2e import predict, score, tracks
from vehicle_e2e import run as e2e
from vision4 import retrieval

from openaerialai.tracks.prepare import digest

LANES = (("20", "22", "23"), ("21", "A", "B"))
PARENTS = {
    "tiny13": "renew1217/tiny13",
    "truck14": "renew1217/truck14",
    "tiny19": "renew1819/tiny19",
    "person18": "renew1819/person18",
    "person12": "renew1217/person12",
    "pyramid": "renew36/pyramid",
    "air": "vehicle-e2e/air",
    "A": "vision59-kaggle/reid/gem",
    "B": "vision59-kaggle/search/dual",
}
BANKS = {
    "songdo": "renew-data",
    "parking": "renew711-data",
    "hit": "renew1217-data",
    "video": "vehicle-e2e-data",
    "vision": "vision59-data",
}


def inputs():
    banks = {k: e2e.unique(v + "/ready.json") for k, v in BANKS.items()}
    paths = {
        k: e2e.unique(v + "/fit.json") / "best.safetensors" for k, v in PARENTS.items()
    }
    return banks, paths


def detector(paths, name, domain, device):
    net = torch.nn.ModuleDict(
        {domain: architecture("small" if domain == "songdo" else "people")}
    )
    net.load_state_dict(load_file(str(paths[name])))
    return net.to(device).eval()


def merge(base, truck):
    return {
        k: [
            row[k][i]
            for row, take in ((base, False), (truck, True))
            for i, c in enumerate(row["labels"])
            if (c == 3) == take
        ]
        for k in ("boxes", "labels", "scores")
    }


def cached(folder, key, net, x, factor, device, end):
    # Resume inference at a batch boundary without putting raw frames in the output.
    path = folder / key
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, b in enumerate(x.split(32)):
        check(end)
        dst = path / f"{i}.json"
        if not dst.exists():
            write(dst, {"rows": predictions(net, degrade(b, factor), device, end)})
        values = load(dst)["rows"]
        if len(values) != len(b):
            raise ValueError("Incomplete predictions")
        rows.extend(values)
    return rows


def songdo(folder, banks, paths, device, end):
    nets = {
        n: detector(paths, n, "songdo", device)["songdo"]
        for n in ("tiny13", "truck14", "tiny19")
    }
    result = {}
    for part in ("validation", "test"):
        x, y = renew.read(banks["songdo"], "songdo", part)
        reports = {}
        for f in SCALES:
            pred = {
                k: cached(folder, f"{part}-{f}-{k}", n, x, f, device, end)
                for k, n in nets.items()
            }
            for k in ("tiny13", "tiny19"):
                pred[k + "+truck14"] = [
                    merge(a, b) for a, b in zip(pred[k], pred["truck14"], strict=True)
                ]
            scores = {k: audit(y, p, renew.LABELS["songdo"]) for k, p in pred.items()}
            reports[str(f)] = {
                k: {"scores": s, **paired(scores["tiny13"], s)}
                for k, s in scores.items()
            }
        if part == "validation":
            eligible = [
                k
                for k in reports["1"]
                if all(not r[k]["review"] for r in reports.values())
            ]
            chosen = max(
                eligible or ["tiny13"],
                key=lambda k: sum(r[k]["scores"]["AP50"] for r in reports.values()),
            )
            write(folder / "policy.json", {"chosen": chosen})
        result[part] = reports
    return {"chosen": chosen, "panels": result}


def transfer(folder, banks, paths, device, end):
    data = renew.read(banks["parking"], "parking", "train")

    def build():
        return detector(paths, "person18", "parking", "cpu")

    def loss(nets, ids):
        x, t = renew.batch(data, ids, device)
        gray = x.mean(1, keepdim=True)
        if torch.rand(()) < 0.5:
            gray = 1 - gray
        x = torch.where(torch.rand(len(x), 1, 1, 1, device=device) < 0.65, gray, x)
        return sum(nets["parking"](x, t).values())

    def evaluate(nets, part):
        x, y = renew.read(banks["parking"], "parking", part)

        def measure(model, mode):
            p = []
            for b in x.split(16):
                if mode != "rgb":
                    b = b.float().mean(1, keepdim=True).expand_as(b)
                    if mode == "inverse":
                        b = 255 - b
                p.extend(predictions(model["parking"], b, device, end))
            return audit(y, p, renew.LABELS["parking"])

        modes = ("rgb", "gray", "inverse")
        cache = folder / f"parking-parent-{part}.json"
        if not cache.exists():
            with torch.random.fork_rng(devices=[]):
                parent = build().to(device).eval()
                write(cache, {mode: measure(parent, mode) for mode in modes})
        previous = load(cache)
        values = {mode: measure(nets, mode) for mode in modes}
        checks = {m: paired(previous[m], values[m]) for m in modes}
        utility = min(v["AP50"] for v in values.values()) - 2 * any(
            v["review"] for v in checks.values()
        )
        return {
            "score": utility,
            "parking": values,
            "parent": previous,
            "comparison": checks,
        }

    cfg = {
        "task": "transfer21",
        "epochs": 3,
        "batch": 2,
        "lr": 0.00002,
        "seed": 42,
        "parent": digest(paths["person18"]),
    }
    metrics, _ = fit(folder, cfg, build, device, end, len(data[1]), loss, evaluate)
    x, y = renew.read(banks["hit"], "hit", "test")
    x = x.expand(-1, 3, -1, -1)
    rows = [{"boxes": [[1, *b[1:]] for b in r["boxes"] if b[0] == 2]} for r in y]
    reports = {}
    for k in ("person12", "person18", "transfer21"):
        net = detector(
            {**paths, "transfer21": folder / "best.safetensors"}, k, "parking", device
        )["parking"]
        p = cached(folder, "hit-" + k, net, x, 1, device, end)
        cars = [
            {
                field: [
                    1 if field == "labels" else v
                    for v, c in zip(values, d["labels"], strict=True)
                    if c == 2
                ]
                for field, values in d.items()
            }
            for d in p
        ]
        reports[k] = audit(rows, cars, ["car"])
    return {
        "parking": metrics,
        "external": reports,
        "comparison": paired(reports["person18"], reports["transfer21"]),
    }


def video(task, out, banks, paths, device, end):
    bank = banks["video"]

    def frames(part, name):
        folder = out / "22" / name / part
        folder.mkdir(parents=True, exist_ok=True)
        data = {}
        net = None
        with ZipFile(bank / "frames.zip") as z:
            for i in e2e.SPLITS[part]:
                check(end)
                dst = folder / f"{i}.json"
                if not dst.exists():
                    if task == "23":
                        raise ValueError("Missing frozen detections")
                    if net is None:
                        net = (
                            restore(name, paths[name], device)
                            if name == "pyramid"
                            else detector(paths, name, "songdo", device)["songdo"]
                        )
                        encoder = e2e.restore(paths["air"].parent, "air", device)
                    with Image.open(io.BytesIO(z.read(f"{i}.jpg"))) as im:
                        rows = predict(im.convert("RGB"), net, encoder, device)
                    write(dst, {"rows": rows})
                data[i] = load(dst)["rows"]
        return data

    base = "pyramid" if task == "22" else load(out / "22" / "report.json")["chosen"]
    result = {}
    for part in ("validation", "test"):
        truth = {int(k): v for k, v in load(bank / (part + ".json")).items()}
        values = {}
        for name in [base, "tiny19"] if task == "22" else [base]:
            data = frames(part, name)
            if set(data) != set(truth):
                raise ValueError("Different video frames")
            for w in [0.45] if task == "22" else [0.45, 0.0, 0.2, 0.7]:
                check(end)
                key = name if task == "22" else str(w)
                rows = filter_tracks(tracks(data, 0.5, w), 4)
                values[key] = score(truth, rows)
                per_frame = {}
                for frame, gt in truth.items():
                    if any(not r.get("ignore") for r in gt):
                        per_frame[frame] = score(
                            {frame: gt}, [r for r in rows if r["frame"] == frame]
                        )["TP"]
                values[key]["tp_by_frame"] = per_frame
                write(out / task / f"{part}-{key}-tracks.json", {"rows": rows})
        control = base if task == "22" else "0.45"
        a = values[control]
        for v in values.values():
            v["frames_with_fewer_matches"] = sum(
                v["tp_by_frame"][f] < v0 for f, v0 in a["tp_by_frame"].items()
            )
        eligible = [
            k
            for k, v in values.items()
            if not v["frames_with_fewer_matches"]
            and v["FP"] <= a["FP"]
            and v["FN"] <= a["FN"]
            and v["switches"] <= a["switches"]
            and v["IDF1"] >= a["IDF1"]
        ]
        if part == "validation":
            chosen = max(eligible, key=lambda k: (values[k]["IDF1"], values[k]["MOTA"]))
            write(out / task / "policy.json", {"chosen": chosen})
        result[part] = {"scores": values, "review": chosen not in eligible}
    return {"chosen": chosen, "detector_reference": base, "panels": result}


def split(d, task):
    y = d["y"]
    q, g = [], []
    for label in y.unique():
        ids = torch.where(y == label)[0]
        n = 1 if task == "A" else len(ids) // 2
        if not 0 < n < len(ids):
            raise ValueError("Missing gallery or query")
        if task == "A" and (d["camera"][ids[n:]] == d["camera"][ids[0]]).any():
            raise ValueError("Camera leakage")
        q.extend(ids[:n].tolist())
        g.extend(ids[n:].tolist())
    return torch.tensor(q), torch.tensor(g)


def rank(z, y, q, g, expand):
    g = g[torch.randperm(len(g), generator=torch.Generator().manual_seed(404))]
    query = z[q]
    if expand:
        top, _ = retrieval.lookup(query, z[g], min(3, len(g)))
        query = F.normalize(query + 0.35 * z[g[top]].mean(1), dim=1)
    order, _ = retrieval.lookup(query, z[g], len(g))
    hits = y[g[order]] == y[q, None]
    if not hits.any(1).all():
        raise ValueError("Missing gallery matches")
    precision = hits.float().cumsum(1) / torch.arange(1, len(g) + 1)
    return {
        "mAP": float(((precision * hits).sum(1) / hits.sum(1)).mean()),
        "rank1": float(hits[:, 0].float().mean()),
        "rank5": float(hits[:, :5].any(1).float().mean()),
        "queries": len(q),
        "gallery": len(g),
        "hits": q[hits[:, 0]].tolist(),
    }


def search(task, folder, bank, path, device, end):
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

    def loss(net, ids):
        net.eval()  # Keep frozen and trainable BatchNorm buffers stable across resumes.
        idx = (ids[:, None] * 4 + torch.arange(4)).flatten()
        batch = x[idx].to(device)
        labels = y[idx].to(device)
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
            F.cross_entropy(logits, labels, label_smoothing=0.05)
            + F.relu(0.3 + neg - pos).mean()
        )

    def evaluate(net, part):
        d = read(part)
        q, g = split(d, task)
        cache = folder / f"parent-{part}.json"
        if not cache.exists():
            with torch.random.fork_rng(devices=[]):
                ref = retrieval.encode(build().to(device), d["x"], device, end)
            write(cache, rank(ref, d["y"], q, g, False))
        parent = load(cache)
        z = retrieval.encode(net, d["x"], device, end)
        variants = {}
        for expand in [False, True] if task == "B" else [False]:
            r = rank(z, d["y"], q, g, expand)
            r["lost"] = len(set(parent["hits"]) - set(r["hits"]))
            r["gained"] = len(set(r["hits"]) - set(parent["hits"]))
            r["review"] = bool(
                r["lost"] or r["mAP"] < parent["mAP"] or r["rank5"] < parent["rank5"]
            )
            r["utility"] = r["mAP"] - r["lost"] / len(q) - 3 * r["review"]
            variants["expanded" if expand else "direct"] = r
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
        "task": task,
        "seed": 42,
        "batch": 8,
        "epochs": 4,
        "lr": 0.000035,
        "parent": digest(path),
    }
    return fit(folder, cfg, build, device, end, len(groups), loss, evaluate)[0]


def worker(lane, out, end):
    banks, paths = inputs()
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
            if task == "20":
                result = songdo(folder, banks, paths, device, end)
            elif task == "21":
                result = transfer(folder, banks, paths, device, end)
            elif task in ("22", "23"):
                result = video(task, out, banks, paths, device, end)
            else:
                result = search(task, folder, banks["vision"], paths[task], device, end)
            write(dst, result)
            torch.cuda.empty_cache()
        if task in ("21", "A", "B"):
            renew.verify(folder)
        print("Complete", task, flush=True)
    write(progress, {"done": len(tasks), "current": None})


def run(source, minutes, resume):
    deadline = time.monotonic() + minutes * 60
    marker = e2e.WORK / "pause-renew2023"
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
    banks, paths = inputs()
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
    out = e2e.workspace("renew2023", identity, resume)

    def launch(i):
        rc = subprocess.run(
            [sys.executable, "-m", "renew2023", str(i), str(out), str(deadline)],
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
            if name in ("21", "A", "B"):
                _, weights[name] = renew.verify(out / name)
    print("Complete. Keep renew2023 private.", flush=True)
    write(out / "weights.json", weights)
    write(out / "summary.json", reports)


if __name__ == "__main__":
    try:
        worker(int(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
    except Pause:
        sys.exit(75)
