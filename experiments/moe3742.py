"""Private V37–42 gate and car detector comparison on two T4s."""

import io
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import moe3136 as v
import torch
import torchvision
from moe3136 import (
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
    prev,
    r,
    thumbnail,
    write,
)
from PIL import Image
from renew.data import fetch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from torchvision.ops import box_iou

LANES = (("road", "D37"), ("parking", "D38"))
TASKS = sum(LANES, ())
DETECTORS = ("D37", "D38")
POLICIES = ("default", "switch", "dual", "filtered")
EPOCHS = 8
DET_EPOCHS = 3
ARCHIVE = "UAV Vehicle Images.v6-no-data-augmentation.voc.zip"


def inputs():
    return (*prev.inputs(), e2e.unique("moe3136/summary.json"))


def identity(parts, source, end):
    past = parts[-1]
    if (
        load(past / "progress.json")["phase"] != "complete"
        or load(past / "locked.json")["policy"] != "hierarchy"
    ):
        raise ValueError("Expected complete V36 with hierarchical policy")
    if (
        digest(past / "32/best.safetensors")
        != load(past / "weights.json")["32"]["best.safetensors"]
    ):
        raise ValueError("Changed family gate")
    return {
        **prev.identity(parts[:4], source, end),
        "V36": digest(past / "summary.json"),
        "weights": digest(past / "weights.json"),
    }


def benefit(y, a, b):
    # Signed utility of replacing a by b. Count false positives even in empty frames.
    def utility(p):
        gt = len(y["boxes"])
        n = sum(s >= 0.5 for s in p["scores"])
        f = old.quality(y, p)
        tp = f * (gt + n) / 2
        return f - 0.25 * (n - tp) / max(1, n + gt)

    return utility(b) - utility(a)


def prepare(source, end, resume=False):
    old.pause("pause-moe3742-cpu")
    parts = inputs()
    meta = identity(parts, source, end)
    bank, _, cache, _, _ = parts
    out = e2e.workspace("moe3742-data", meta, resume)
    assets, defaults, stats = {}, {}, {}
    for family, d in enumerate(DOMAINS):
        x, y = r.renew.read(bank, d, "validation")
        truth = r.cars(y, d)
        pair = EXPERTS[family * 2 : family * 2 + 2]
        by_scale = {}
        for scale in SCALES:
            targets = []
            preds = {k: [] for k in pair}
            for i, b in enumerate(x.split(8)):
                check(end)
                rows = v.rows(cache, d, "validation", scale, i, len(b))
                path = out / f"{d}-{scale}-{i}.safetensors"
                delta = []
                for row in rows:
                    if row["y"] != truth[row["i"]]:
                        raise ValueError("Mismatched V20 validation frame")
                    a, bp = row["pred"][family * 2 : family * 2 + 2]
                    if row["i"] % 6 < 3:
                        targets.append(row["y"])
                        preds[pair[0]].append(a)
                        preds[pair[1]].append(bp)
                    if not path.exists():
                        delta.append(
                            benefit(row["y"], a, bp) if row["i"] % 6 < 4 else 0.0
                        )
                if not path.exists():
                    tmp = path.with_suffix(".tmp")
                    save_file(
                        {
                            "x": thumbnail(r.degrade(b, scale)),
                            "ids": torch.tensor([a["i"] for a in rows]),
                            "delta": torch.tensor(delta),
                        },
                        str(tmp),
                    )
                    tmp.replace(path)
                assets[path.name] = digest(path)
            scores = prev.report(targets, preds, ["car"])
            by_scale[str(scale)] = {
                k: (m["AP50"] + m["small"]) / 2 for k, m in scores.items()
            }
        defaults[d] = max(pair, key=lambda k: min(a[k] for a in by_scale.values()))
        stats[d] = by_scale
        del x
        print("V37", d, defaults[d], flush=True)
    extra = stage_road(out, end)
    for name in ("road.safetensors", "road.json"):
        assets[name] = digest(out / name)
    write(
        out / "ready.json",
        {
            "private": True,
            "meta": meta,
            "assets": assets,
            "defaults": defaults,
            "37": stats,
            "extra": extra,
        },
    )
    print("Ready: moe3742-data", flush=True)


def train_gate(prep, out, key, device, end):
    d = DOMAINS[int(key == "parking")]
    chunks = []
    for name in load(prep / "ready.json")["assets"]:
        check(end)
        if name.startswith(d + "-"):
            chunks.append(load_file(str(prep / name)))
    x, ids, y = [
        torch.cat([p[k] for p in chunks]).to(device) for k in ("x", "ids", "delta")
    ]
    tr = torch.where(ids % 6 < 3)[0]
    val = torch.where(ids % 6 == 3)[0]

    def err(net, idx):
        sign, mag = net(x[idx]).unbind(1)
        q = y[idx]
        return (
            F.smooth_l1_loss(mag, q, beta=0.05)
            + (q.abs() * F.softplus(-q.sign() * sign)).mean()
        )

    def evaluate(net, part):
        return {"score": -float(err(net, val)), "partition": "epoch"}

    torch.manual_seed(42)
    return fit(
        out / key,
        {"seed": 42, "epochs": EPOCHS, "batch": 32, "lr": 0.001, "key": key},
        lambda: v.gate(key),
        device,
        end,
        len(tr),
        lambda net, i: err(net, tr[i.to(device)]),
        evaluate,
    )


def augment(im, target, focus):
    # Focus samples use extra minification while preserving the entire field of view.
    if focus:
        h, w = im.shape[-2:]
        size = (h // 2, w // 2)
        l, t = (
            int(torch.randint(w - size[1] + 1, ())),
            int(torch.randint(h - size[0] + 1, ())),
        )
        small = F.interpolate(im[None], size=size, mode="area")[0]
        canvas = im.mean((1, 2), keepdim=True).expand_as(im).clone()
        canvas[:, t : t + size[0], l : l + size[1]] = small
        boxes = target["boxes"]
        target["boxes"] = boxes * boxes.new_tensor(
            [size[1] / w, size[0] / h] * 2
        ) + boxes.new_tensor([l, t] * 2)
        im = canvas
    else:
        factor = (1, 1, 2, 4)[int(torch.randint(4, ()))]
        im = r.degrade(im[None], factor)[0]
    if torch.rand(()) < 0.35:
        im = (
            im * (0.75 + float(torch.rand(())) * 0.5) + torch.randn_like(im) * 0.025
        ).clamp(0, 1)
    return im, target


def train_detector(bank, prior, prep, out, key, device, end):
    data = []
    for d in DOMAINS:
        x, y = r.renew.read(bank, d, "train")
        data.append((x, r.cars(y, d)))
    data.append(
        (
            load_file(str(prep / "road.safetensors"))["x"],
            load(prep / "road.json")["rows"],
        )
    )

    def loss(net, ids):
        ims, targets = [], []
        for i in ids.tolist():
            ds = data[i % 3]
            j = (i // 3) % len(ds[1])
            im, ts = r.renew.batch(ds, torch.tensor([j]), device)
            ts[0]["labels"] += 1
            image, target = augment(im[0], ts[0], bool(torch.rand(()) < 0.25))
            ims.append(image)
            targets.append(target)
        return sum(net(ims, targets).values())

    def evaluate(net, part):
        scores = []
        for d in DOMAINS:
            x, y = r.renew.read(bank, d, "validation")
            truth = r.cars(y[3::6], d)
            for scale in SCALES:
                ps = []
                for b in x[3::6].split(8):
                    ps.extend(r.predict(net, r.degrade(b, scale), device, end, 0))
                m = r.measure(truth, ps, ["car"])
                scores.append((m["AP50"] + m["small"]) / 2)
            del x
        return {"score": min(scores), "partition": "epoch", "panels": scores}

    torch.manual_seed(42)
    return fit(
        out / key,
        {
            "seed": 42,
            "epochs": DET_EPOCHS,
            "batch": 2,
            "lr": 0.00003,
            "parent": key[1:],
        },
        lambda: old.expert(key[1:], bank, prior, "cpu"),
        device,
        end,
        3 * max(len(ds[1]) for ds in data),
        loss,
        evaluate,
    )


ROAD_HASH = "7a64dc3b7b0e3112458889e2d495cb8eca97988826967164f220813a6f8a3f4e"


def stage_road(out, end):
    path = out / "road.safetensors"
    meta = out / "road.json"
    if path.exists() and meta.exists():
        info = load(meta)
        if info["source"] == ROAD_HASH and info["sha"] == digest(path):
            return info["stats"]
        raise ValueError("Changed prepared UAV split")
    # A private manually attached copy supports offline preparation.
    local = e2e.unique(ARCHIVE, optional=True)
    archive = (
        local / ARCHIVE
        if local
        else fetch(
            out,
            "road",
            ARCHIVE,
            end,
            record=7401615,
            expected="e79c489367ca721fc6651414111343cb",
        )
    )
    if digest(archive) != ROAD_HASH:
        raise ValueError("Unexpected UAV Vehicle Images archive")
    with ZipFile(archive) as z:
        files = sorted(
            n for n in z.namelist() if n.startswith("train/") and n.endswith(".xml")
        )
        if len(files) != 1509:
            raise ValueError("Unexpected VOC training count")
        x = torch.empty(len(files), 3, 384, 640, dtype=torch.uint8)
        labels = []
        skipped = 0
        for i, name in enumerate(files):
            check(end)
            root = ElementTree.fromstring(z.read(name))
            w, h = [int(root.findtext("size/" + k)) for k in ("width", "height")]
            scale = min(640 / w, 384 / h)
            a, b = round(w * scale), round(h * scale)
            left, top = (640 - a) // 2, (384 - b) // 2
            with Image.open(io.BytesIO(z.read(name[:-4] + ".jpg"))) as im:
                if im.size != (w, h):
                    raise ValueError("Mismatched image dimensions")
                canvas = Image.new("RGB", (640, 384), (127, 127, 127))
                canvas.paste(
                    im.convert("RGB").resize((a, b), Image.Resampling.BILINEAR),
                    (left, top),
                )
                x[i] = pixels(canvas)
            boxes = []
            for obj in root.findall("object"):
                if obj.findtext("name") not in ("Car", "Taxi"):
                    continue
                l, t, u, m = [
                    float(obj.findtext("bndbox/" + k))
                    for k in ("xmin", "ymin", "xmax", "ymax")
                ]
                # This export uses one-based edges, including size + 1 at the far side.
                l, t, u, m = l - 1, t - 1, u - 1, m - 1
                if l == u or t == m:
                    skipped += 1
                    continue
                if not (0 <= l < u <= w and 0 <= t < m <= h):
                    raise ValueError("Unexpected VOC geometry")
                boxes.append(
                    [
                        1,
                        left + l * a / w,
                        top + t * b / h,
                        left + u * a / w,
                        top + m * b / h,
                    ]
                )
            labels.append({"boxes": boxes})
    stats = {
        "skipped": skipped,
        "train": len(x),
        "cars": sum(len(a["boxes"]) for a in labels),
    }
    if stats["cars"] != 4732 or skipped != 1:
        raise ValueError("Unexpected annotation counts")
    tmp = path.with_suffix(".tmp")
    save_file({"x": x}, str(tmp))
    tmp.replace(path)
    write(
        meta, {"source": ROAD_HASH, "stats": stats, "rows": labels, "sha": digest(path)}
    )
    return stats


def networks(parts, out, device):
    bank, _, _, _, past = parts
    result = {}
    for key in ("32", *TASKS):
        path = (past if key == "32" else out) / key / "best.safetensors"
        net = r.build(bank) if key in DETECTORS else v.gate(key)
        net.load_state_dict(load_file(str(path)))
        result[key] = net.to(device).eval()
    return result


def route(nets, x, defaults):
    family = nets["32"](x).softmax(-1)
    pred = torch.stack([nets[k](x) for k in ("road", "parking")], 1)
    routes = []
    for probs, values in zip(family.tolist(), pred.tolist(), strict=True):
        f = int(probs[1] > probs[0])
        a = EXPERTS.index(defaults[DOMAINS[f]])
        sign, mag = values[f]
        direction = 1 if a % 2 == 0 else -1
        confidence = float(torch.sigmoid(torch.tensor(direction * sign)))
        gain = direction * mag
        switch = confidence >= 0.7 and gain > 0.025
        first = (a ^ 1) if switch else a
        # One additional expert at most. Prioritize uncertainty about the family.
        extra = None
        if max(probs) < 0.8:
            extra = EXPERTS.index(defaults[DOMAINS[1 - f]])
        elif abs(gain) < 0.025 or 0.3 < confidence < 0.7:
            extra = first ^ 1
        routes.append((a, first, extra, max(probs), confidence, gain))
    return routes


def decide(ps, choice, name):
    a, first, extra = choice[:3]
    if name == "default":
        return ps[a], [a]
    if name == "switch" or extra is None:
        return ps[first], [first]
    if name == "dual":
        return v.combine(ps, [first, extra]), [first, extra]
    if name != "filtered":
        raise ValueError(name)
    # Preserve every primary box. Admit only high-scoring non-overlapping additions.
    base, other = ps[first], ps[extra]
    boxes = old.boxes(base)
    candidates = old.boxes(other)
    keep = torch.tensor(other["scores"]) >= 0.85
    if len(boxes) and len(candidates):
        keep &= box_iou(candidates, boxes).amax(1) < 0.4
    addition = prev.subset(other, torch.where(keep)[0].tolist())
    return {k: base[k] + addition[k] for k in ("boxes", "scores", "labels")}, [
        first,
        extra,
    ]


def reliability(gt, pred, end):
    """Compare confidence with one-to-one matches among retained detections."""
    groups = [Counter() for _ in range(5)]
    for row, p in zip(gt, pred, strict=True):
        check(end)
        scores = torch.tensor(p["scores"])
        order = scores.argsort(descending=True, stable=True)
        order = order[scores[order] >= 0.5]
        target = torch.tensor(row["boxes"], dtype=torch.float32).reshape(-1, 5)[:, 1:]
        overlaps = box_iou(old.boxes(p)[order], target)
        for conf, ov in zip(scores[order].tolist(), overlaps, strict=True):
            hit = int(bool(len(ov)) and float(ov.max()) >= 0.5)
            if hit:
                overlaps[:, ov.argmax()] = -1
            group = groups[min(4, int(conf * 10) - 5)]
            group.update(
                {
                    "n": 1,
                    "hits": hit,
                    "confidence_sum": conf,
                    "squared_error": (conf - hit) ** 2,
                }
            )
    total = sum(g["n"] for g in groups)
    return {
        "count": total,
        "bins": groups,
        "brier": sum(g["squared_error"] for g in groups) / total if total else None,
    }


def diagnostic(choices):
    return {
        "frames": len(choices),
        "family_confidence": sum(c[3] for c in choices) / len(choices),
        "switch_probability": sum(c[4] for c in choices) / len(choices),
        "predicted_gain": sum(c[5] for c in choices) / len(choices),
        "switches": sum(c[0] != c[1] for c in choices),
    }


@torch.inference_mode()
def panel(parts, out, d, part, scale, nets, defaults, device, end):
    bank, _, cache, _, past = parts
    x, y = r.renew.read(bank, d, part)
    truth = r.cars(y, d)
    gt, choices = [], []
    reliable = []
    pred = {k: [] for k in (*EXPERTS, *DETECTORS, *POLICIES)}
    usage = {k: Counter() for k in POLICIES}
    for i, b in enumerate(x.split(8)):
        check(end)
        batch = v.rows(cache, d, part, scale, i, len(b))
        ids = [j for j, row in enumerate(batch) if prev.included(row, part)]
        if not ids:
            continue
        images = r.degrade(b, scale)[ids]
        path = out / f"{part}-{d}-{scale}-block-{i}.json"
        if not path.exists():
            write(
                path, {k: r.predict(nets[k], images, device, end, 0) for k in DETECTORS}
            )
        det = load(path)
        for n, (j, choice) in enumerate(
            zip(ids, route(nets, thumbnail(images).to(device), defaults), strict=True)
        ):
            row = batch[j]
            if row["y"] != truth[row["i"]]:
                raise ValueError("Unmatched source images")
            choices.append(choice)
            gt.append(row["y"])
            a = choice[0]
            reliable.append((choice[3] - float(a // 2 == DOMAINS.index(d))) ** 2)
            for k, p in zip(EXPERTS, row["pred"], strict=True):
                pred[k].append(p)
            for k in DETECTORS:
                pred[k].append(det[k][n])
            for k in POLICIES:
                p, used = decide(row["pred"], choice, k)
                usage[k].update(EXPERTS[j] for j in used)
                pred[k].append(p)
    base = r.DOMAINS[d]
    measured = {}
    for k, ps in pred.items():
        check(end)
        measured[k] = r.measure(gt, ps, ["car"])
    scores = {
        k: {**prev.compact(m), **r.paired(measured[base], m)}
        for k, m in measured.items()
    }
    refs = {k: "default" for k in POLICIES[1:]}
    refs.update({"D37": "37", "D38": "38"})
    comparisons = {k: r.paired(measured[ref], measured[k]) for k, ref in refs.items()}
    result = {
        "scores": scores,
        "paired": comparisons,
        "usage": usage,
        "reliability": {
            k: reliability(gt, pred[k], end) for k in (*EXPERTS, *DETECTORS)
        },
        "diagnostics": {
            **diagnostic(choices),
            "family_brier": sum(reliable) / len(reliable),
        },
    }
    if part == "test":
        prior = load(past / "summary.json")["source"][f"{d}-{scale}"]
        result["historical_AP50"] = {
            **prior["historical_AP50"],
            "36": prior["scores"]["hierarchy"]["AP50"],
        }
    return result


def select(panels):
    ranked = {}
    for key in POLICIES:
        failures = []
        for tag, panel in panels.items():
            a, b = [panel["scores"][k] for k in ("default", key)]
            if key != "default" and (
                panel["paired"][key]["review"] or b["small"] < a["small"]
            ):
                failures.append(tag)
        ranked[key] = {
            "regressions": failures,
            "worst": min(
                (p["scores"][key]["AP50"] + p["scores"][key]["small"]) / 2
                for p in panels.values()
            ),
        }
    chosen = max(
        (k for k in POLICIES if not ranked[k]["regressions"]),
        key=lambda k: ranked[k]["worst"],
    )
    return {"private": True, "promoted": False, "policy": chosen, "validation": ranked}


def lock(out):
    value = select(
        {
            f"{d}-{s}": load(out / f"validation-{d}-{s}.json")
            for d in DOMAINS
            for s in SCALES
        }
    )
    path = out / "locked.json"
    if path.exists() and load(path) != value:
        raise ValueError("Changed validation lock")
    write(path, value)


@torch.inference_mode()
def external(parts, out, lane, device, end, nets, defaults):
    bank, prior, _, vis, _ = parts
    key = load(out / "locked.json")["policy"]
    models = [old.expert(k, bank, prior, device) for k in EXPERTS]
    names = (*EXPERTS, *DETECTORS, "selected")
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
                picks = route(nets, thumbnail(x).to(device), defaults)
                predictions = [
                    r.predict(m, x, device, end, int(k in ("28", "person26")))
                    for k, m in zip(EXPERTS, models, strict=True)
                ]
                fresh = [r.predict(nets[k], x, device, end, 0) for k in DETECTORS]
                for j, (_, w, h, y) in enumerate(batch):
                    ps = [
                        old.car(p[j], k)
                        for p, k in zip(predictions, EXPERTS, strict=True)
                    ]
                    chosen, used = decide(ps, picks[j], key)
                    usage.update(EXPERTS[a] for a in used)
                    ps.extend(f[j] for f in fresh)
                    ps.append(chosen)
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
        prep = e2e.unique("moe3742-data/ready.json")
        for key in LANES[lane]:
            print("Training", key, flush=True)
            if key in DETECTORS:
                bank, prior = old.inputs()
                if (out / key / "result.json").exists():
                    r.renew.verify(out / key)
                else:
                    train_detector(bank, prior, prep, out, key, device, end)
            else:
                train_gate(prep, out, key, device, end)
    elif phase in ("validation", "test"):
        if phase == "test" and not (out / "locked.json").exists():
            raise ValueError("Missing lock")
        parts = inputs()
        nets = networks(parts, out, device)
        defaults = load(e2e.unique("moe3742-data/ready.json") / "ready.json")[
            "defaults"
        ]
        d = DOMAINS[lane]
        for scale in SCALES:
            path = out / f"{phase}-{d}-{scale}.json"
            if not path.exists():
                print(phase, d, scale, flush=True)
                write(
                    path,
                    panel(parts, out, d, phase, scale, nets, defaults, device, end),
                )
        if phase == "test":
            external(parts, out, lane, device, end, nets, defaults)
    else:
        raise ValueError(phase)
    write(out / f"{phase}-{lane}.json", {"done": True})


def run(source, minutes, resume):
    deadline = time.monotonic() + 60 * minutes
    marker = old.pause("pause-moe3742")
    if torch.cuda.device_count() != 2 or not all(
        "T4" in torch.cuda.get_device_name(i) for i in range(2)
    ):
        raise ValueError("Select T4 x2")
    prep = e2e.unique("moe3742-data/ready.json")
    ready = load(prep / "ready.json")
    if not ready["private"] or ready["meta"] != identity(inputs(), source, deadline):
        raise ValueError("Changed inputs")
    for name, sha in ready["assets"].items():
        check(deadline)
        if digest(prep / name) != sha:
            raise ValueError(name)
    out = e2e.workspace(
        "moe3742",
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
                    "moe3742",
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
        "37": ready["37"],
        "defaults": ready["defaults"],
        "extra": ready["extra"],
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
    print("Complete. Keep moe3742 private.", flush=True)


if __name__ == "__main__":
    try:
        worker(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]))
    except Pause:
        sys.exit(75)
