"""Private V25-30 spatial routing and tile verification."""

import io
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import moe2024 as old
import torch
import torchvision
from frontier import fit
from hl.checkpoint import Pause, check
from hl.data import load, write
from maps.data import SOURCE, pixels
from moe2024 import DOMAINS, EXPERTS, SCALES, e2e, r
from PIL import Image
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou, nms

from openaerialai.tracks.prepare import digest

if ".zip" in __file__:
    from audit_visarena import compare
else:
    from tools.audit_visarena import compare

EPOCHS = 8
TASKS = ("26", "27")


def inputs():
    return (
        *old.inputs(),
        e2e.unique("moe2024/summary.json"),
        e2e.unique("visarena-open/frames.json"),
    )


def identity(inputs, source, end):
    bank, prior, cache, vis = inputs
    old.verify(bank, prior, end)
    for name in ("frames.zip", "test.json"):
        check(end)
        if digest(bank / name) != load(bank / "ready.json")["assets"][name]:
            raise ValueError(name)
    if (
        digest(vis / "test.zip") != SOURCE["test"][1]
        or digest(vis / "frames.json")
        != load(vis / "ready.json")["assets"]["frames.json"]
    ):
        raise ValueError("VisDrone bank")
    if len(load(vis / "frames.json")["rows"]) != 1610:
        raise ValueError("VisDrone count")
    return {
        **old.identity(bank, prior, source),
        "baseline": digest(cache / "summary.json"),
        "vis": digest(vis / "frames.json"),
    }


def cell(box):
    x, y, w, h = box
    return min(1, max(0, int((x + w) / 960))) + 2 * min(1, max(0, int((y + h) / 544)))


def subset(p, idx):
    return {k: [v[i] for i in idx] for k, v in p.items()}


def regional(y, ps):
    result = []
    for i in range(4):
        truth = {"boxes": [b for b in y["boxes"] if cell(b[1:]) == i]}
        result.append(
            [
                old.quality(
                    truth,
                    subset(p, [j for j, b in enumerate(p["boxes"]) if cell(b) == i]),
                )
                for p in ps
            ]
        )
    return result


def thumbnail(x):
    return F.interpolate(x.float(), (96, 160), mode="area") / 255


def cached(cache, prior, d, part, scale, i):
    name = f"{part}-{scale}-{i}.json"
    rows = load(cache / d / name)["rows"]
    tiles = load(prior / ("39-" + d) / name)
    if [v["i"] for v in rows] != list(range(i * 8, i * 8 + len(rows))):
        raise ValueError(name)
    return zip(rows, tiles["full"], tiles["tiles"], strict=True)


def examples(p, tiles):
    # Suppress duplicates within each class in full image coordinates.
    q = r.fuse(p, tiles, 0.55, 0)
    start = len(p["scores"])
    extra = subset(q, range(start, len(q["scores"])))
    a = old.boxes(extra)
    b = old.boxes(p)
    same = torch.tensor(extra["labels"])[:, None] == torch.tensor(p["labels"])[None, :]
    overlap = (box_iou(a, b) * same).amax(1) if len(b) else torch.zeros(len(a))
    return extra, [
        [s, (z - l) / 32, (v - t) / 32, float(o), (l + z) / 1920, (t + v) / 1088]
        for s, (l, t, z, v), o in zip(
            extra["scores"], extra["boxes"], overlap, strict=True
        )
    ]


def new_hits(p, extra, y):
    gt = torch.tensor(y["boxes"], dtype=torch.float32).reshape(-1, 5)[:, 1:]
    if not len(gt):
        return [0] * len(extra["scores"])
    labels = []
    used = torch.zeros(len(gt), dtype=torch.bool)
    for is_extra, pred in enumerate((p, extra)):
        for score, row in zip(
            pred["scores"], box_iou(old.boxes(pred), gt), strict=True
        ):
            row[used] = -1
            ok = score >= 0.5 and float(row.max()) >= 0.5
            if is_extra:
                labels.append(int(ok))
            if ok:
                used[row.argmax()] = True
    return labels


def prepare(source, end, resume=False):
    old.pause("pause-moe2530-cpu")
    parts = inputs()
    meta = identity(parts, source, end)
    bank, prior, cache, _ = parts
    out = e2e.workspace("moe2530-data", meta, resume)
    assets = {}
    diagnostics = {}
    baseline = load(cache / "summary.json")
    for d in DOMAINS:
        x, y = r.renew.read(bank, d, "validation")
        for scale in SCALES:
            tag = f"{d}-{scale}"
            win = Counter()
            for i, b in enumerate(x.split(8)):
                check(end)
                dst = out / f"{tag}-{i}.safetensors"
                if not dst.exists():
                    regions, global_q, props, targets = [], [], [], []
                    ids = []
                    for row, full, tiles in cached(
                        cache, prior, d, "validation", scale, i
                    ):
                        j = row["i"]
                        truth = r.cars([y[j]], d)[0]
                        if truth != row["y"]:
                            raise ValueError("Mismatched labels")
                        regions.append(regional(truth, row["pred"]))
                        global_q.append(row["q"])
                        ids.append(j)
                        for c in range(1, len(r.renew.LABELS[d]) + 1):
                            base = subset(
                                full,
                                [n for n, k in enumerate(full["labels"]) if k == c],
                            )
                            ext, features = examples(
                                base, [t for t in tiles if t[1] == c]
                            )
                            new = new_hits(
                                base,
                                ext,
                                {"boxes": [b for b in y[j]["boxes"] if b[0] == c]},
                            )
                            for f, v in zip(features, new, strict=True):
                                props.append([*f, float(d == "parking"), c / 4])
                                targets.append([j, v])
                    tmp = dst.with_suffix(".tmp")
                    save_file(
                        {
                            "x": thumbnail(r.degrade(b, scale)),
                            "ids": torch.tensor(ids),
                            "26": torch.tensor(global_q).unsqueeze(1),
                            "27": torch.tensor(regions),
                            "props": torch.tensor(props).reshape(-1, 8),
                            "targets": torch.tensor(targets).reshape(-1, 2),
                        },
                        str(tmp),
                    )
                    tmp.replace(dst)
                assets[dst.name] = digest(dst)
                for q in load_file(str(dst))["26"][:, 0]:
                    win[
                        "tie" if (q == q.max()).sum() > 1 else EXPERTS[int(q.argmax())]
                    ] += 1
            diagnostics[tag] = {
                "validation_F1_winners": dict(win),
                "previous_test_calls": baseline["cached_controls"][tag]["scores"][
                    baseline["23"]["policy"]
                ]["usage"],
            }
            print("Prepared", tag, flush=True)
        del x
    write(
        out / "ready.json",
        {"meta": meta, "assets": assets, "25": diagnostics, "private": True},
    )


class Router(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, 2, 1),
            nn.GroupNorm(4, 48),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1 if task == "26" else 2),
        )
        self.head = nn.Conv2d(48, 6, 1)

    def forward(self, x):
        return self.head(self.encoder(x)).flatten(2).transpose(1, 2)


def choose(logits):
    family = logits[..., :2].argmax(-1)
    picks = logits[..., 2:].reshape(*family.shape, 2, 2).argmax(-1)
    return family * 2 + picks.gather(-1, family.unsqueeze(-1)).squeeze(-1)


def objective(logits, q):
    # Train on relative utility differences. Ties produce soft targets.
    groups = q.reshape(*q.shape[:-1], 2, 2)
    targets = torch.cat((groups.amax(-1).unsqueeze(-2), groups), -2)
    scores = logits.reshape_as(targets)
    soft = (targets * 12).softmax(-1)
    cross = -(soft * scores.log_softmax(-1)).sum(-1)
    weight = (targets[..., 0] - targets[..., 1]).abs() + 0.02
    balance = (scores.softmax(-1).mean((0, 1)) - soft.mean((0, 1))).square().mean()
    return (weight * cross).mean() + balance


def verifier():
    return nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))


def train(prep, out, key, device, end):
    data = {}
    keys = ("props", "targets") if key == "29" else ("x", "ids", key)
    for name in load(prep / "ready.json")["assets"]:
        check(end)
        chunk = load_file(str(prep / name))
        for k in keys:
            data.setdefault(k, []).append(chunk[k])
    x, ids, *rest = [torch.cat(data[k]).float().to(device) for k in keys]
    if key == "29":
        q = ids[:, 1]
        ids = ids[:, 0]
        factory = verifier
    else:
        q = rest[0]

        def factory():
            return Router(key)

    # Keep frame variants together. Last third is reserved for policy selection.
    tr = torch.where(ids.long() % 6 < 3)[0]
    val = torch.where(ids.long() % 6 == 3)[0]
    if not len(tr) or not len(val):
        raise ValueError("Empty fit or holdout " + key)

    def error(net, idx):
        z = net(x[idx])
        return (
            F.binary_cross_entropy_with_logits(z[:, 0], q[idx])
            if key == "29"
            else objective(z, q[idx])
        )

    def loss(net, i):
        return error(net, tr[i.to(device)])

    def evaluate(net, part):
        return {"score": -float(error(net, val))}

    torch.manual_seed(42)
    return fit(
        out / key,
        {"task": key, "epochs": EPOCHS, "batch": 32, "seed": 42, "lr": 0.002},
        factory,
        device,
        end,
        len(tr),
        loss,
        evaluate,
    )


def model(out, key, device):
    net = verifier() if key == "29" else Router(key)
    net.load_state_dict(load_file(str(out / key / "best.safetensors")))
    return net.eval().to(device)


def merge(pred, ids):
    if len(set(ids)) == 1:
        return pred[ids[0]]
    items = [
        (s, b)
        for j, k in enumerate(ids)
        for s, b in zip(pred[k]["scores"], pred[k]["boxes"], strict=True)
        if cell(b) == j
    ]
    if not items:
        return {"boxes": [], "scores": [], "labels": []}
    scores, boxes = map(torch.tensor, zip(*items, strict=True))
    keep = nms(boxes.float(), scores.float(), 0.5)
    return {
        "boxes": boxes[keep].tolist(),
        "scores": scores[keep].tolist(),
        "labels": [1] * len(keep),
    }


def compact(m):
    return {
        **m,
        "classes": {
            k: {**v, "hits": len(v["hits"]), "clean": len(v["clean"])}
            for k, v in m["classes"].items()
        },
    }


def report(y, ps, labels):
    base = None
    scores = {}
    for k, p in ps.items():
        m = r.measure(y, p, labels)
        if base is None:
            base = m
        scores[k] = {**compact(m), **r.paired(base, m)}
    return scores


def routes(nets, x):
    return {k: choose(net(x)).tolist() for k, net in nets.items()}


def included(data, part):
    return part == "test" or data["i"] % 6 >= 4


@torch.inference_mode()
def routing_panel(bank, prior, cache, out, d, part, scale, nets, device, end):
    x, _ = r.renew.read(bank, d, part)
    keys = (*EXPERTS, *TASKS)
    pred = {k: [] for k in keys}
    counts = {k: Counter() for k in TASKS}
    gt = []
    for i, b in enumerate(x.split(8)):
        check(end)
        decisions = routes(nets, thumbnail(r.degrade(b, scale)).to(device))
        for j, (row, _, _) in enumerate(cached(cache, prior, d, part, scale, i)):
            if not included(row, part):
                continue
            gt.append(row["y"])
            for k, p in zip(EXPERTS, row["pred"], strict=True):
                pred[k].append(p)
            for k, choices in decisions.items():
                ids = choices[j]
                counts[k].update(EXPERTS[z] for z in set(ids))
                pred[k].append(merge(row["pred"], ids))
    base = r.DOMAINS[d]
    scores = report(gt, {base: pred[base], **pred}, ["car"])
    return {"scores": scores, "usage": counts}


@torch.inference_mode()
def tile_panel(bank, prior, cache, d, part, scale, net, device, end):
    rows = load(bank / f"{d}-{part}.json")["rows"]
    labels = r.renew.LABELS[d]
    gt = []
    options = ("full", "union", "strict", "verify", "cautious")
    ps = {k: [] for k in options}
    for i in range((len(rows) + 7) // 8):
        check(end)
        for row, full, tiles in cached(cache, prior, d, part, scale, i):
            if not included(row, part):
                continue
            gt.append(rows[row["i"]])
            ps["full"].append(full)
            ps["union"].append(r.fuse(full, tiles, 0.65, 0))
            ps["strict"].append(r.fuse(full, tiles, 0.85, 0))
            extra, features = examples(full, tiles)
            scores = []
            if features:
                feats = torch.tensor(
                    [
                        f + [float(d == "parking"), c / 4]
                        for f, c in zip(features, extra["labels"], strict=True)
                    ],
                    device=device,
                )
                scores = net(feats).sigmoid().flatten().tolist()
            for key, t in (("verify", 0.7), ("cautious", 0.9)):
                keep = subset(extra, [j for j, v in enumerate(scores) if v >= t])
                ps[key].append({k: full[k] + keep[k] for k in full})
    return report(gt, ps, labels)


def select(panels):
    def objective_for(k):
        return min(
            (v["scores"][k]["small"] + v["scores"][k]["AP50"]) / 2
            for v in panels.values()
        )

    return max(TASKS, key=objective_for)


def tile_select(panel):
    choices = {}
    for label, base in panel["full"]["classes"].items():
        if base["ap"] is None:
            choices[label] = "full"
            continue
        valid = []
        for k, m in panel.items():
            c = m["classes"][label]
            changes = m["changes"][label]
            if (
                c["tp"] >= base["tp"]
                and c["fp"] <= base["fp"]
                and not changes["hits"]["lost"]
                and not changes["clean"]["lost"]
            ):
                valid.append(k)
        choices[label] = max(valid, key=lambda k: panel[k]["classes"][label]["ap"])
    return choices


def tile_locked(scores, choices):
    return {
        c: {
            "mode": k,
            "counts": scores[k]["classes"][c],
            "changes": scores[k]["changes"][c],
        }
        for c, k in choices.items()
    }


def source_panels(inputs, out, lane, part, device, end):
    bank, prior, cache, _ = inputs
    d = DOMAINS[lane]
    nets = {k: model(out, k, device) for k in TASKS}
    verifier_net = model(out, "29", device)
    for scale in SCALES:
        key = f"{d}-{scale}"
        for kind in ("route", "tile"):
            dst = out / f"{part}-{kind}-{key}.json"
            if dst.exists():
                continue
            check(end)
            if kind == "route":
                m = routing_panel(
                    bank, prior, cache, out, d, part, scale, nets, device, end
                )
            else:
                m = tile_panel(
                    bank, prior, cache, d, part, scale, verifier_net, device, end
                )
            write(dst, m)
            print(part, kind, key, flush=True)


def lock(out):
    policy = {}
    routes = {}
    for d in DOMAINS:
        for scale in SCALES:
            tag = f"{d}-{scale}"
            routes[tag] = load(out / f"validation-route-{tag}.json")
            policy[tag] = tile_select(load(out / f"validation-tile-{tag}.json"))
    value = {"router": select(routes), "tiles": policy, "private": True}
    path = out / "locked.json"
    if path.exists() and load(path) != value:
        raise ValueError("Policy drift")
    write(path, value)


@torch.inference_mode()
def external(parts, out, lane, device, end):
    bank, prior, _, vis = parts
    key = load(out / "locked.json")["router"]
    net = model(out, key, device)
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
                choices = choose(net(thumbnail(x).to(device))).tolist()
                predictions = [
                    r.predict(m, x, device, end, int(k in ("28", "person26")))
                    for k, m in zip(EXPERTS, models, strict=True)
                ]
                for j, (_, w, h, y) in enumerate(batch):
                    ps = [
                        old.car(p[j], k)
                        for p, k in zip(predictions, EXPERTS, strict=True)
                    ]
                    usage.update(EXPERTS[a] for a in set(choices[j]))
                    ps.append(merge(ps, choices[j]))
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
    parts = inputs()
    device = torch.device("cuda:0")
    prep = e2e.unique("moe2530-data/ready.json")
    if phase == "train":
        train(prep, out, TASKS[lane], device, end)
        if lane == 0:
            train(prep, out, "29", device, end)
    elif phase == "validation":
        source_panels(parts, out, lane, phase, device, end)
    elif phase == "test":
        if not (out / "locked.json").is_file():
            raise ValueError("Missing validation lock")
        source_panels(parts, out, lane, phase, device, end)
        external(parts, out, lane, device, end)
    else:
        raise ValueError(phase)
    write(out / f"{phase}-{lane}.json", {"done": True})


def run(source, minutes, resume):
    deadline = time.monotonic() + 60 * minutes
    marker = old.pause("pause-moe2530")
    if torch.cuda.device_count() != 2 or not all(
        "T4" in torch.cuda.get_device_name(i) for i in range(2)
    ):
        raise ValueError("Select T4 x2")
    prep = e2e.unique("moe2530-data/ready.json")
    ready = load(prep / "ready.json")
    if not ready["private"] or ready["meta"] != identity(inputs(), source, deadline):
        raise ValueError("Changed inputs")
    for name, sha in ready["assets"].items():
        check(deadline)
        if digest(prep / name) != sha:
            raise ValueError(name)
    out = e2e.workspace(
        "moe2530",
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
                    "moe2530",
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
                {k: r.renew.verify(out / k)[1] for k in (*TASKS, "29")},
            )
        if phase == "validation":
            lock(out)
    policy = load(out / "locked.json")
    summary = {
        "25": ready["25"],
        "locked": policy,
        "source": {},
        "external": {k: load(out / (k + ".json")) for k in ("visdrone", "pneuma")},
    }
    for tag, choices in policy["tiles"].items():
        tiles = load(out / f"test-tile-{tag}.json")
        summary["source"][tag] = {
            "routing": load(out / f"test-route-{tag}.json"),
            "tiles": tiles,
            "locked_tiles": tile_locked(tiles, choices),
        }
    write(out / "summary.json", summary)
    write(out / "progress.json", {"phase": "complete"})
    print("Complete. Keep moe2530 private.", flush=True)


if __name__ == "__main__":
    try:
        worker(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]))
    except Pause:
        sys.exit(75)
