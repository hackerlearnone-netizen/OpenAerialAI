"""Private RGB gate diagnostics and independent expert routing, V31–36."""

import io
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import moe2530 as prev
import torch
import torchvision
from moe2530 import (
    DOMAINS,
    EXPERTS,
    SCALES,
    Pause,
    check,
    compare,
    digest,
    e2e,
    fit,
    load,
    old,
    pixels,
    r,
    thumbnail,
    write,
)
from PIL import Image
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torchvision.ops import nms

EPOCHS = 8
LANES = (("32", "33-road"), ("34", "33-parking"))
TASKS = sum(LANES, ())
POLICIES = ("hierarchy", "quality", "dual-05", "dual-15")


def inputs():
    return (*prev.inputs(), e2e.unique("moe2530/summary.json"))


def identity(parts, source, end):
    past = parts[-1]
    if (
        load(past / "progress.json")["phase"] != "complete"
        or load(past / "locked.json")["router"] != "26"
    ):
        raise ValueError("Attach the completed private V25–30 run with V26 selected")
    weights = load(past / "weights.json")
    for key in prev.TASKS:
        if digest(past / key / "best.safetensors") != weights[key]["best.safetensors"]:
            raise ValueError("Changed V" + key)
    return {
        **prev.identity(parts[:4], source, end),
        "previous": digest(past / "summary.json"),
        "routers": digest(past / "weights.json"),
    }


def rows(cache, d, part, scale, i, size):
    path = cache / d / f"{part}-{scale}-{i}.json"
    records = load(path)["rows"]
    if [v["i"] for v in records] != list(range(8 * i, 8 * i + size)):
        raise ValueError(f"Frame mismatch {path}")
    return records


def prepare(source, end, resume=False):
    old.pause("pause-moe3136-cpu")
    parts = inputs()
    meta = identity(parts, source, end)
    bank, _, cache, _, past = parts
    out = e2e.workspace("moe3136-data", meta, resume)
    nets = {k: prev.model(past, k, "cpu") for k in prev.TASKS}
    assets, diagnostics = {}, {}
    for domain, d in enumerate(DOMAINS):
        x, y = r.renew.read(bank, d, "validation")
        truth = r.cars(y, d)
        for scale in SCALES:
            tag = f"{d}-{scale}"
            stats = {k: Counter() for k in (*prev.TASKS, "winners")}
            for i, b in enumerate(x.split(8)):
                check(end)
                dst = out / f"{tag}-{i}.safetensors"
                if not dst.exists():
                    batch = rows(cache, d, "validation", scale, i, len(b))
                    if any(v["y"] != truth[v["i"]] for v in batch):
                        raise ValueError("Misaligned validation cache")
                    data = {
                        "x": thumbnail(r.degrade(b, scale)),
                        "ids": torch.tensor([v["i"] for v in batch]),
                        "domain": torch.full((len(b),), domain),
                        "q": torch.tensor([v["q"] for v in batch], dtype=torch.float32),
                    }
                    if (
                        data["q"].shape != (len(b), 4)
                        or not ((data["q"] >= 0) & (data["q"] <= 1)).all()
                    ):
                        raise ValueError("Invalid F1 targets")
                    tmp = dst.with_suffix(".tmp")
                    save_file(data, str(tmp))
                    tmp.replace(dst)
                assets[dst.name] = digest(dst)
                data = load_file(str(dst))
                with torch.no_grad():
                    for k, net in nets.items():
                        logits = net(data["x"])
                        stats[k].update(
                            EXPERTS[j] for j in prev.choose(logits).flatten().tolist()
                        )
                        stats[k]["road_probability_sum"] += float(
                            logits[..., :2].softmax(-1)[..., 0].sum()
                        )
                        stats[k]["decisions"] += logits.shape[0] * logits.shape[1]
                for q in data["q"]:
                    stats["winners"][
                        "tie" if (q == q.max()).sum() > 1 else EXPERTS[int(q.argmax())]
                    ] += 1
            diagnostics[tag] = stats
            print("V31", tag, stats, flush=True)
        del x
    write(
        out / "ready.json",
        {"private": True, "meta": meta, "assets": assets, "31": diagnostics},
    )
    print("Ready: moe3136-data", flush=True)


def gate(key):
    # Preserve spatial layout and local texture, rather than pooling to one pixel.
    return nn.Sequential(
        nn.Conv2d(3, 16, 5, 2, 2),
        nn.SiLU(),
        nn.AvgPool2d(2),
        nn.Conv2d(16, 32, 3, 2, 1),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d((3, 5)),
        nn.Flatten(),
        nn.Linear(480, 64),
        nn.SiLU(),
        nn.Linear(64, 4 if key == "34" else 2),
    )


def train(prep, out, key, device, end):
    chunks = []
    for name in load(prep / "ready.json")["assets"]:
        check(end)
        if key.startswith("33") and not name.startswith(
            DOMAINS[int(key == "33-parking")] + "-"
        ):
            continue
        chunks.append(load_file(str(prep / name)))
    x, ids, d, q = [
        torch.cat([c[name] for c in chunks]).to(device)
        for name in ("x", "ids", "domain", "q")
    ]
    tr = torch.where(ids % 6 < 3)[0]
    val = torch.where(ids % 6 == 3)[0]
    if not len(tr) or not len(val):
        raise ValueError("Missing training or holdout frames")
    counts = torch.bincount(d[tr], minlength=2).float()
    weights = len(tr) / (2 * counts.clamp_min(1))

    def loss_for(net, idx):
        z = net(x[idx])
        if key == "32":
            return F.cross_entropy(z, d[idx], weight=weights)
        if key == "34":
            err = (z.sigmoid() - q[idx]).square().mean(1)
            return (weights[d[idx]] * err).mean()
        a = 2 * int(key == "33-parking")
        delta = q[idx, a] - q[idx, a + 1]
        # Cost-sensitive pairwise supervision, ties give no preference.
        return (F.softplus(-(z[:, 0] - z[:, 1]) * delta.sign()) * delta.abs()).mean()

    def evaluate(net, part):
        return {"score": -float(loss_for(net, val)), "split": "epoch-selection"}

    torch.manual_seed(42)
    return fit(
        out / key,
        {"task": key, "epochs": EPOCHS, "batch": 32, "seed": 42, "lr": 0.001},
        lambda: gate(key),
        device,
        end,
        len(tr),
        lambda net, i: loss_for(net, tr[i.to(device)]),
        evaluate,
    )


def load_gates(out, device):
    nets = {}
    for key in TASKS:
        net = gate(key)
        net.load_state_dict(load_file(str(out / key / "best.safetensors")))
        nets[key] = net.eval().to(device)
    return nets


def choices(nets, x):
    family = nets["32"](x).argmax(1)
    local = torch.stack([nets[k](x).argmax(1) for k in ("33-road", "33-parking")], 1)
    primary = 2 * family + local.gather(1, family[:, None]).flatten()
    values, idx = nets["34"](x).sigmoid().topk(2, dim=1)
    result = {"hierarchy": primary[:, None].tolist(), "quality": idx[:, :1].tolist()}
    for name, gap in (("dual-05", 0.05), ("dual-15", 0.15)):
        result[name] = [
            pair if a - b <= gap else pair[:1]
            for pair, (a, b) in zip(idx.tolist(), values.tolist(), strict=True)
        ]
    return result


def combine(pred, ids):
    if len(ids) == 1:
        return pred[ids[0]]
    boxes = torch.cat([old.boxes(pred[j]) for j in ids])
    scores = torch.tensor(
        [s for j in ids for s in pred[j]["scores"]], dtype=torch.float32
    )
    keep = nms(boxes, scores, 0.5)
    return {
        "boxes": boxes[keep].tolist(),
        "scores": scores[keep].tolist(),
        "labels": [1] * len(keep),
    }


@torch.inference_mode()
def panel(parts, out, d, part, scale, nets, device, end):
    bank, _, cache, _, past = parts
    x, y = r.renew.read(bank, d, part)
    truth = r.cars(y, d)
    pred = {k: [] for k in (*EXPERTS, *POLICIES)}
    usage = {k: Counter() for k in POLICIES}
    primary = {k: Counter() for k in POLICIES}
    gt = []
    oracle = []
    for i, b in enumerate(x.split(8)):
        check(end)
        routes = choices(nets, thumbnail(r.degrade(b, scale)).to(device))
        for j, row in enumerate(rows(cache, d, part, scale, i, len(b))):
            if not prev.included(row, part):
                continue
            if truth[row["i"]] != row["y"]:
                raise ValueError("Misaligned scoring labels")
            gt.append(row["y"])
            ps = row["pred"]
            for k, p in zip(EXPERTS, ps, strict=True):
                pred[k].append(p)
            for k, route in routes.items():
                ids = route[j]
                pred[k].append(combine(ps, ids))
                usage[k].update(EXPERTS[z] for z in ids)
                primary[k][EXPERTS[ids[0]]] += 1
            if part == "test":
                oracle.append(max(old.quality(row["y"], p) for p in ps))
    base = r.DOMAINS[d]
    scores = prev.report(gt, {base: pred[base], **pred}, ["car"])
    result = {"scores": scores, "usage": usage, "primary": primary}
    if part == "test":
        tag = f"{d}-{scale}"
        result["oracle_mean_frame_F1"] = sum(oracle) / len(gt)
        result["mean_frame_F1"] = {
            k: sum(old.quality(y, p) for y, p in zip(gt, ps, strict=True)) / len(gt)
            for k, ps in pred.items()
        }
        result["historical_AP50"] = {
            "24": load(cache / "summary.json")["24"][tag]["AP50"],
            "30": load(past / "summary.json")["source"][tag]["routing"]["scores"]["26"][
                "AP50"
            ],
        }
    return result


def select(panels):
    # Repeated primary collapse across sources disqualifies a policy when alternatives exist.
    rank = {}
    for key in POLICIES:
        hist = sum((Counter(p["primary"][key]) for p in panels), Counter())
        scores = [p["scores"][key] for p in panels]
        worst = min((s["AP50"] + s["small"]) / 2 for s in scores)
        calls = sum(sum(p["usage"][key].values()) for p in panels) / sum(hist.values())
        rank[key] = {"collapsed": len(hist) == 1, "worst": worst, "calls": calls}
    best = max(
        rank,
        key=lambda k: (not rank[k]["collapsed"], rank[k]["worst"], -rank[k]["calls"]),
    )
    return {"private": True, "policy": best, "validation": rank, "promoted": False}


def lock(out):
    path = out / "locked.json"
    result = select(
        [load(out / f"validation-{d}-{s}.json") for d in DOMAINS for s in SCALES]
    )
    if path.exists() and load(path) != result:
        raise ValueError("Policy drift")
    write(path, result)


@torch.inference_mode()
def external(parts, out, lane, device, end):
    bank, prior, _, vis, _ = parts
    key = load(out / "locked.json")["policy"]
    nets = load_gates(out, device)
    models = [old.expert(k, bank, prior, device) for k in EXPERTS]
    names = (*EXPERTS, "selected")
    if lane == 0:
        frames = load(vis / "frames.json")["rows"]
        archive = vis / "test.zip"
        tag = "visdrone"
    else:
        frames = [
            (f"{i}.jpg", 3840, 2100, v) for i, v in load(bank / "test.json").items()
        ]
        archive = bank / "frames.zip"
        tag = "pneuma"
    from vehicle_e2e import score

    stats = {n: Counter() for n in names}
    use = Counter()
    with ZipFile(archive) as z:
        for i in range(0, len(frames), 8):
            check(end)
            dst = out / f"{tag}-{i}.json"
            if not dst.exists():
                block = {n: Counter() for n in names}
                usage = Counter()
                batch = frames[i : i + 8]
                images = []
                for path, w, h, _ in batch:
                    with Image.open(io.BytesIO(z.read(path))) as im:
                        if im.size != (w, h):
                            raise ValueError(path)
                        images.append(
                            pixels(
                                im.convert("RGB").resize(
                                    (960, 544), Image.Resampling.BILINEAR
                                )
                            )
                        )
                x = torch.stack(images)
                picks = choices(nets, thumbnail(x).to(device))[key]
                predictions = [
                    r.predict(m, x, device, end, int(k in ("28", "person26")))
                    for k, m in zip(EXPERTS, models, strict=True)
                ]
                for j, (_, w, h, y) in enumerate(batch):
                    ps = [
                        old.car(p[j], k)
                        for p, k in zip(predictions, EXPERTS, strict=True)
                    ]
                    usage.update(EXPERTS[a] for a in set(picks[j]))
                    ps.append(combine(ps, picks[j]))
                    for n, p in zip(names, ps, strict=True):
                        b = old.boxes(p) * torch.tensor([w / 960, h / 544] * 2)
                        if lane == 0:
                            b[:, 2:] -= b[:, :2]
                            rows = [
                                [2, s, *a]
                                for a, s in zip(b.tolist(), p["scores"], strict=True)
                            ]
                            counts = compare(y, rows, rows, [2])
                            block[n].update(
                                {
                                    "frames": 1,
                                    "small": counts["small"],
                                    "matched_small": counts["small_before"],
                                    "fp_all_sizes": counts["fp_before"],
                                }
                            )
                        else:
                            tr = [
                                {
                                    "xy": [(l + u) / 2, (t + v) / 2],
                                    "frame": 0,
                                    "track": k,
                                }
                                for k, ((l, t, u, v), s) in enumerate(
                                    zip(b.tolist(), p["scores"], strict=True)
                                )
                                if s >= 0.5
                            ]
                            if any(not item.get("ignore") for item in y):
                                m = score({0: y}, tr)
                                block[n].update(
                                    {
                                        "frames": 1,
                                        **{k: m[k] for k in ("TP", "FP", "FN")},
                                    }
                                )
                write(dst, {"scores": block, "usage": usage})
            saved = load(dst)
            for n in names:
                stats[n].update(saved["scores"][n])
            use.update(saved["usage"])
            if i % 160 == 0:
                print(tag, i, flush=True)
    write(out / f"{tag}.json", {"scores": stats, "usage": use})


def worker(phase, lane, out, end):
    device = torch.device("cuda:0")
    if phase == "train":
        prep = e2e.unique("moe3136-data/ready.json")
        for key in LANES[lane]:
            print("Training", key, flush=True)
            train(prep, out, key, device, end)
    elif phase in ("validation", "test"):
        if phase == "test" and not (out / "locked.json").exists():
            raise ValueError("Missing lock")
        parts = inputs()
        nets = load_gates(out, device)
        d = DOMAINS[lane]
        for scale in SCALES:
            path = out / f"{phase}-{d}-{scale}.json"
            if not path.exists():
                print(phase, d, scale, flush=True)
                write(path, panel(parts, out, d, phase, scale, nets, device, end))
        if phase == "test":
            external(parts, out, lane, device, end)
    else:
        raise ValueError(phase)
    write(out / f"{phase}-{lane}.json", {"done": True})


def run(source, minutes, resume):
    deadline = time.monotonic() + 60 * minutes
    marker = old.pause("pause-moe3136")
    if torch.cuda.device_count() != 2 or not all(
        "T4" in torch.cuda.get_device_name(i) for i in range(2)
    ):
        raise ValueError("Select T4 x2")
    prep = e2e.unique("moe3136-data/ready.json")
    ready = load(prep / "ready.json")
    if not ready["private"] or ready["meta"] != identity(inputs(), source, deadline):
        raise ValueError("Changed inputs")
    for name, sha in ready["assets"].items():
        check(deadline)
        if digest(prep / name) != sha:
            raise ValueError(name)
    out = e2e.workspace(
        "moe3136",
        {
            "cpu": digest(prep / "ready.json"),
            "torch": str(torch.__version__),
            "vision": str(torchvision.__version__),
        },
        resume,
    )
    for phase in ("train", "validation", "test"):
        check(deadline)
        write(out / "progress.json", {"phase": phase})

        def launch(i, phase=phase):
            if (out / f"{phase}-{i}.json").exists():
                return 0
            rc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "moe3136",
                    phase,
                    str(i),
                    str(out),
                    str(deadline),
                ],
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
        if phase == "train":
            write(
                out / "weights.json",
                {k: r.renew.verify(out / k)[1] for k in TASKS},
            )
        if phase == "validation":
            lock(out)
    policy = load(out / "locked.json")

    summary = {
        "31": ready["31"],
        "locked": policy,
        "source": {
            f"{d}-{s}": load(out / f"test-{d}-{s}.json")
            for d in DOMAINS
            for s in SCALES
        },
        "external": {k: load(out / f"{k}.json") for k in ("visdrone", "pneuma")},
    }
    write(out / "summary.json", summary)
    write(out / "progress.json", {"phase": "complete"})
    print("Complete. Keep moe3136 private.", flush=True)


if __name__ == "__main__":
    try:
        worker(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]))
    except Pause:
        sys.exit(75)
