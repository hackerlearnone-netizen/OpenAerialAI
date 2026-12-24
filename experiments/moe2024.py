"""Private hierarchical RGB car routing pilot, V20-24."""

import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import renew3641 as r
import torch
import torchvision
from frontier import fit
from hl.checkpoint import Pause, check
from hl.data import load, write
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou, nms

from openaerialai.tracks.prepare import digest

DOMAINS = ("songdo", "parking")
EXPERTS = ("28", "37", "person26", "38")
SCALES = (1, 2, 4)
GATES = ("20", "21-road", "21-parking")
EPOCHS = 8
POLICIES = ("single", "pair", "adaptive", "all")
e2e = r.e2e


def inputs():
    return e2e.unique("renew3235-data/ready.json"), e2e.unique("renew3641/weights.json")


def identity(bank, prior, source):
    return {
        "source": source,
        "data": digest(bank / "ready.json"),
        "experts": digest(prior / "weights.json"),
        "origin": digest(prior / "identity.json"),
    }


def verify(bank, prior, end):
    data = load(bank / "ready.json")
    if not data["private"]:
        raise ValueError("Use private inputs")
    for name, sha in data["assets"].items():
        if name.startswith(DOMAINS) or name in (
            "28.safetensors",
            "person26.safetensors",
        ):
            check(end)
            if digest(bank / name) != sha:
                raise ValueError(name)
    for k in ("37", "38"):
        if (
            digest(prior / k / "best.safetensors")
            != load(prior / "weights.json")[k]["best.safetensors"]
        ):
            raise ValueError(k)


def pause(name):
    marker = e2e.WORK / name
    marker.unlink(missing_ok=True)
    os.environ["HL_PAUSE"] = str(marker)
    signal.signal(signal.SIGINT, lambda *_: marker.touch())
    return marker


def features(x):
    x = x.float() / 255
    return torch.cat(
        [
            x.mean((2, 3)),
            x.std((2, 3)),
            x.diff(dim=2).abs().mean((2, 3)),
            x.diff(dim=3).abs().mean((2, 3)),
            F.adaptive_avg_pool2d(x, (3, 4)).flatten(1),
        ],
        1,
    )


def prepare(source, end, resume=False):
    pause("pause-moe-cpu")
    bank, prior = inputs()
    meta = identity(bank, prior, source)
    out = e2e.workspace("moe2024-data", meta, resume)
    verify(bank, prior, end)
    assets = {}
    seen = set()
    for d in DOMAINS:
        for part in ("validation", "test"):
            check(end)
            x, rows = r.renew.read(bank, d, part)
            hashes = {row["pixel_sha"] for row in rows}
            if hashes & seen:
                raise ValueError("Repeated frame across splits")
            seen.update(hashes)
            if x.shape[1:] != (3, 544, 960) or x.dtype != torch.uint8:
                raise ValueError(d)
            for scale in SCALES:
                for i, b in enumerate(x.split(8)):
                    check(end)
                    name = f"{d}-{part}-{scale}-{i}.json"
                    cache = prior / ("39-" + d) / f"{part}-{scale}-{i}.json"
                    if len(load(cache)["tiles"]) != len(b):
                        raise ValueError(name)
                    dst = out / name
                    if not dst.exists():
                        write(
                            dst,
                            {
                                "x": features(r.degrade(b, scale)).tolist(),
                                "cache": digest(cache),
                            },
                        )
                    assets[name] = digest(dst)
                print("Prepared", d, part, scale, flush=True)
            del x
    write(out / "ready.json", {"meta": meta, "assets": assets, "private": True})


def expert(k, bank, prior, device):
    if k in ("28", "person26"):
        return r.parent(bank, DOMAINS[int(k == "person26")], device).eval()
    net = r.build(bank)
    net.load_state_dict(load_file(str(prior / k / "best.safetensors")))
    return net.to(device).eval()


def car(p, k):
    idx = [i for i, c in enumerate(p["labels"]) if c == (2 if k == "person26" else 1)]
    return {
        "boxes": [p["boxes"][i] for i in idx],
        "scores": [p["scores"][i] for i in idx],
        "labels": [1] * len(idx),
    }


def boxes(p):
    return torch.tensor(p["boxes"], dtype=torch.float32).reshape(-1, 4)


def quality(y, p):
    gt = torch.tensor(y["boxes"], dtype=torch.float32).reshape(-1, 5)[:, 1:]
    b = boxes(p)[torch.tensor(p["scores"]) >= 0.5]
    if not len(gt):
        return float(not len(b))
    ov = box_iou(b, gt)
    tp = 0
    for row in ov:
        v, i = row.max(0)
        if v >= 0.5:
            tp += 1
            ov[:, i] = -1
    return 2 * tp / (len(b) + len(gt))


def collect(d, bank, prior, prep, out, device, end):
    folder = out / d
    folder.mkdir(exist_ok=True)
    nets = {k: expert(k, bank, prior, device) for k in EXPERTS}
    for part in ("validation", "test"):
        x, rows = r.renew.read(bank, d, part)
        truth = r.cars(rows, d)
        for scale in SCALES:
            for i, b in enumerate(x.split(8)):
                check(end)
                stem = f"{part}-{scale}-{i}.json"
                dst = folder / stem
                if dst.exists():
                    continue
                f = load(prep / (d + "-" + stem))
                cache = prior / ("39-" + d) / stem
                if digest(cache) != f["cache"]:
                    raise ValueError(stem)
                old = load(cache)
                images = r.degrade(b, scale)
                allp = []
                for k, model in nets.items():
                    preds = r.predict(
                        model, images, device, end, int(k in ("28", "person26"))
                    )
                    allp.append([car(p, k) for p in preds])
                records = []
                for j, ps in enumerate(zip(*allp, strict=True)):
                    index = i * 8 + j
                    y = truth[index]
                    q = [quality(y, p) for p in ps] if part == "validation" else []
                    records.append(
                        {"x": f["x"][j], "i": index, "y": y, "q": q, "pred": ps}
                    )
                write(
                    dst,
                    {
                        "rows": records,
                        "saturated": sum(len(v["scores"]) >= 300 for v in old["full"]),
                    },
                )
            print("Cached", d, part, scale, flush=True)
        del x
    replay = out / ("replay-" + d)
    replay.mkdir(exist_ok=True)
    dst = replay / "report.json"
    if not dst.exists():
        write(dst, r.policies(replay, bank, d, end, cache_root=prior / ("39-" + d)))
    write(folder / "done.json", {"complete": True})


def gate():
    return nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 2))


def training(rows, out, device, end):
    x = torch.tensor([v["x"] for v in rows], device=device)
    q = torch.tensor([v["q"] for v in rows], device=device).view(-1, 2, 2)
    train = torch.tensor(
        [j for j, v in enumerate(rows) if v["i"] % 3 != 2], device=device
    )
    val = torch.tensor(
        [j for j, v in enumerate(rows) if v["i"] % 3 == 2], device=device
    )
    if not len(val) or not len(train):
        raise ValueError("Empty gate split")
    targets = [q.amax(2), q[:, 0], q[:, 1]]
    nets, files = [], {}
    for key, target in zip(GATES, targets, strict=True):
        torch.manual_seed(42)

        def loss(net, ids, target=target):
            idx = train[ids.to(device)]
            return F.mse_loss(net(x[idx]).sigmoid(), target[idx])

        def evaluate(net, part, target=target):
            return {"score": -float(F.mse_loss(net(x[val]).sigmoid(), target[val]))}

        _, files[key] = fit(
            out / key,
            {"task": key, "seed": 42, "lr": 0.006, "epochs": EPOCHS, "batch": 32},
            gate,
            device,
            end,
            len(train),
            loss,
            evaluate,
        )
        net = gate()
        net.load_state_dict(load_file(str(out / key / "best.safetensors")))
        nets.append(net.eval())
    write(out / "weights.json", files)
    return nets


@torch.inference_mode()
def probabilities(nets, x):
    family, left, right = [net(x.cpu()).sigmoid().mul(10).softmax(1) for net in nets]
    return family, torch.stack([left, right], dim=1)


def disagree(a, b):
    x, y = [boxes(p)[torch.tensor(p["scores"]) >= 0.5] for p in (a, b)]
    if not len(x) or not len(y):
        return bool(len(x) + len(y))
    m = box_iou(x, y)
    return min(float((m.amax(i) >= 0.5).float().mean()) for i in (0, 1)) < 0.65


def route(family, local, policy, get):
    if policy not in POLICIES:
        raise ValueError(policy)
    f = int(family.argmax())
    order = [2 * i + int(local[i].argmax()) for i in (f, 1 - f)]
    ids = order[:1]
    if policy == "all":
        ids = list(range(4))
    elif policy == "pair":
        ids.append(order[0] ^ 1)
    elif policy == "adaptive":
        if float(family.max()) < 0.8:
            ids.append(order[1])
        elif float(local[f].max()) < 0.8:
            ids.append(order[0] ^ 1)
        if len(ids) == 2 and disagree(get(ids[0]), get(ids[1])):
            ids.append(order[1] if ids[1] != order[1] else order[0] ^ 1)
    ps = [get(i) for i in ids]
    if len(ids) == 1:
        return ps[0], ids
    weights = (family[:, None] * local).flatten()[ids]
    b = torch.cat([boxes(p) for p in ps])
    s = torch.cat(
        [
            torch.tensor(p["scores"]) * w
            for p, w in zip(ps, weights / weights.max(), strict=True)
        ]
    )
    idx = nms(b, s, 0.5)
    return {
        "boxes": b[idx].tolist(),
        "scores": s[idx].tolist(),
        "labels": [1] * len(idx),
    }, ids


def predict(image, nets, models, device, end, policy):
    if image.dtype != torch.uint8 or image.shape != (3, 544, 960):
        raise ValueError("Expected prepared RGB")
    family, local = probabilities(nets, features(image[None]))
    cache = {}

    def get(i):
        if i not in cache:
            k = EXPERTS[i]
            p = r.predict(
                models[k], image[None], device, end, int(k in ("28", "person26"))
            )[0]
            cache[i] = car(p, k)
        return cache[i]

    return route(family[0], local[0], policy, get)


def panels(out, bank, part):
    for d in DOMAINS:
        n = len(load(bank / f"{d}-{part}.json")["rows"])
        for scale in SCALES:
            rows = []
            saturated = 0
            for i in range((n + 7) // 8):
                block = load(out / d / f"{part}-{scale}-{i}.json")
                rows.extend(block["rows"])
                saturated += block["saturated"]
            if [x["i"] for x in rows] != list(range(n)):
                raise ValueError("Missing frames")
            yield d, scale, rows, saturated


def evaluate(out, bank, nets, part, end):
    results = {}
    for d, scale, rows, saturated in panels(out, bank, part):
        if part == "validation":
            rows = [v for v in rows if v["i"] % 3 == 2]
        family, local = probabilities(nets, torch.tensor([v["x"] for v in rows]))
        truth = [v["y"] for v in rows]
        scores = {}
        for k in (*EXPERTS, *POLICIES):
            check(end)
            dst = out / f"{d}-{part}-{scale}-{k}.json"
            if not dst.exists():
                preds = []
                usage = [0] * 4
                for j, v in enumerate(rows):
                    if j % 32 == 0:
                        check(end)
                    if k in EXPERTS:
                        ids = [EXPERTS.index(k)]
                        pred = v["pred"][ids[0]]
                    else:
                        pred, ids = route(family[j], local[j], k, v["pred"].__getitem__)
                    for i in ids:
                        usage[i] += 1
                    preds.append(pred)
                m = r.measure(truth, preds, ["car"])
                write(dst, {**m, "usage": usage, "calls": sum(usage) / len(rows)})
            scores[k] = load(dst)
        base = scores[r.DOMAINS[d]]
        for m in scores.values():
            delta = r.paired(base, m)
            m["losses"] = delta["changes"]["car"]
            m["review"] = delta["review"] + (
                ["small"] if m["small"] < base["small"] else []
            )
        for m in scores.values():
            for key in ("hits", "clean"):
                m["classes"]["car"][key] = len(m["classes"]["car"][key])
        results[f"{d}-{scale}"] = {"scores": scores, "saturated_all_frames": saturated}
    return results


def select(panels):
    utilities = {}
    for key in POLICIES:
        scores = [panel["scores"][key] for panel in panels.values()]
        if max(m["calls"] for m in scores) > 2:
            continue
        utilities[key] = min(
            (m["AP50"] + m["small"]) / 2 - 0.01 * (m["calls"] - 1) for m in scores
        )
    return {
        "policy": max(utilities, key=utilities.get),
        "utility": utilities,
        "experts": list(EXPERTS),
        "private": True,
    }


def live(out, bank, nets, policy, device, end):
    _, prior = inputs()
    models = {k: expert(k, bank, prior, device) for k in EXPERTS}
    results = {}
    for d in DOMAINS:
        x, y = r.renew.read(bank, d, "test")
        truth = r.cars(y, d)
        for scale in SCALES:
            check(end)
            tag = f"{d}-{scale}"
            folder = out / ("live-" + tag)
            folder.mkdir(exist_ok=True)
            records = []
            for i, b in enumerate(x.split(8)):
                check(end)
                dst = folder / f"{i}.json"
                if not dst.exists():
                    runs = []
                    for im in r.degrade(b, scale):
                        check(end)
                        p, ids = predict(im, nets, models, device, end, policy)
                        runs.append({"pred": p, "route": ids})
                    write(dst, {"rows": runs})
                records.extend(load(dst)["rows"])
            m = r.measure(truth, [v["pred"] for v in records], ["car"])
            ref = load(out / f"{d}-test-{scale}-{r.DOMAINS[d]}.json")
            delta = r.paired(ref, m)
            if m["small"] < ref["small"]:
                delta["review"].append("small")
            for k in ("hits", "clean"):
                m["classes"]["car"][k] = len(m["classes"]["car"][k])
            calls = [len(v["route"]) for v in records]
            results[tag] = {
                **m,
                **delta,
                "calls": sum(calls) / len(calls),
                "histogram": [calls.count(i) for i in range(1, 5)],
            }
            write(out / "live-progress.json", results)
        del x
    return results


def finish(out, bank, end, device):
    rows = [
        {"x": v["x"], "i": v["i"], "q": v["q"]}
        for _, _, items, _ in panels(out, bank, "validation")
        for v in items
    ]
    nets = training(rows, out, device, end)
    validation = evaluate(out, bank, nets, "validation", end)
    policy = select(validation)
    path = out / "router-v23.json"
    if path.exists() and load(path) != policy:
        raise ValueError("Policy drift")
    write(path, policy)
    test = evaluate(out, bank, nets, "test", end)
    direct = live(out, bank, nets, policy["policy"], device, end)
    review = {k: v["review"] for k, v in direct.items()}
    write(
        out / "summary.json",
        {
            "23": policy,
            "validation": validation,
            "24": direct,
            "cached_controls": test,
            "review": review,
            "replay": {d: load(out / ("replay-" + d) / "report.json") for d in DOMAINS},
        },
    )
    print("Complete. Preserve the entire private moe2024 folder.", flush=True)


def worker(lane, out, end):
    bank, prior = inputs()
    prep = e2e.unique("moe2024-data/ready.json")
    collect(DOMAINS[lane], bank, prior, prep, out, torch.device("cuda:0"), end)


def run(source, minutes, resume):
    deadline = time.monotonic() + 60 * minutes
    marker = pause("pause-moe")
    if torch.cuda.device_count() != 2 or not all(
        "T4" in torch.cuda.get_device_name(i) for i in range(2)
    ):
        raise ValueError("Use T4 x2")
    bank, prior = inputs()
    prep = e2e.unique("moe2024-data/ready.json")
    ready = load(prep / "ready.json")
    if ready["meta"] != identity(bank, prior, source) or not ready["private"]:
        raise ValueError("Changed preparation")
    verify(bank, prior, deadline)
    for name, sha in ready["assets"].items():
        check(deadline)
        if digest(prep / name) != sha:
            raise ValueError(name)
    out = e2e.workspace(
        "moe2024",
        {
            "cpu": digest(prep / "ready.json"),
            "torch": str(torch.__version__),
            "vision": str(torchvision.__version__),
        },
        resume,
    )

    def launch(i):
        if (out / DOMAINS[i] / "done.json").exists():
            return 0
        rc = subprocess.run(
            [sys.executable, "-m", "moe2024", str(i), str(out), str(deadline)],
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
    finish(out, bank, deadline, torch.device("cuda:0"))


if __name__ == "__main__":
    try:
        worker(int(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
    except Pause:
        sys.exit(75)
