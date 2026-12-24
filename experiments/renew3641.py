"""Private transfer experiments. See docs/RENEW3641.md."""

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
from renew1819 import audit, degrade, paired
from renew2023 import detector, e2e, filter_tracks, score, tracks
from renew3235 import stitch
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign, box_iou

from openaerialai.tracks.prepare import digest

if __file__.endswith(".py") and ".zip" in __file__:
    from arena_geometry import H, W, frame, views
else:
    from visarena import H, W, frame, views
from PIL import Image

DOMAINS = {"songdo": "28", "parking": "person26"}
LANES = (("37", "39-songdo", "40-songdo"), ("38", "39-parking", "40-parking", "41"))
TRAIN = ("37", "38")


def geometry(w, h):
    worst = 0
    for tiled in (False, True):
        windows = views(w, h, tiled)
        for j, (l, t, r, b) in enumerate(windows):
            i = iter(range(len(windows)))

            def probe(img, i=i, j=j, r=r, l=l, t=t, b=b):
                if next(i) != j:
                    return (
                        torch.empty(0, 4),
                        torch.empty(0),
                        torch.empty(0, dtype=torch.long),
                    )
                scale = min(W / (r - l), H / (b - t))
                a, c = round(scale * (r - l)), round(scale * (b - t))
                x, y = (W - a) // 2, (H - c) // 2
                return (
                    torch.tensor(
                        [[x + a * 0.2, y + c * 0.3, x + a * 0.8, y + c * 0.7]]
                    ),
                    torch.ones(1),
                    torch.tensor([4]),
                )

            (row,) = frame(Image.new("RGB", (w, h)), probe, tiled)
            expected = torch.tensor(
                [l + 0.2 * (r - l), t + 0.3 * (b - t), 0.6 * (r - l), 0.4 * (b - t)]
            )
            worst = max(worst, float((torch.tensor(row[2:]) - expected).abs().max()))
            if row[0] != 2 or worst > 0.01:
                raise ValueError("Projection error")
    return worst


def prepare(source, end, resume=False):
    marker = e2e.WORK / "pause-renew3641-cpu"
    marker.unlink(missing_ok=True)
    os.environ["HL_PAUSE"] = str(marker)
    signal.signal(signal.SIGINT, lambda *_: marker.touch())
    bank = e2e.unique("renew3235-data/ready.json")
    data = load(bank / "ready.json")
    if not data["private"]:
        raise ValueError("Expected private input")
    out = e2e.workspace(
        "renew3641-data",
        {"source": source, "parent": digest(bank / "ready.json")},
        resume,
    )
    stats = {}
    for name, sha in data["assets"].items():
        check(end)
        if digest(bank / name) != sha:
            raise ValueError(name)
    for d in DOMAINS:
        for part in ("train", "validation", "test"):
            check(end)
            key = d + "-" + part
            dst = out / (key + ".json")
            if not dst.exists():
                x, y = renew.read(bank, d, part)
                h, w = x.shape[-2:]
                if x.dtype != torch.uint8 or x.shape[1] != 3:
                    raise ValueError(key)
                ids = []
                for i, row in enumerate(y):
                    for k, l, t, r, b in row["boxes"]:
                        if not (
                            1 <= k <= len(renew.LABELS[d])
                            and 0 <= l < r <= w
                            and 0 <= t < b <= h
                        ):
                            raise ValueError((key, i))
                    if any(
                        b[0] == renew.LABELS[d].index("car") + 1 for b in row["boxes"]
                    ):
                        ids.append(i)
                if not ids:
                    raise ValueError(key)
                write(
                    dst,
                    {
                        "frames": len(y),
                        "car_frames": len(ids),
                        "shape": [w, h],
                        "projection_px": geometry(w, h),
                    },
                )
                del x
            stats[key] = load(dst)
    write(
        out / "ready.json",
        {
            "source": source,
            "assets": {},
            "private": True,
            "parent": digest(bank / "ready.json"),
            "36": stats,
            "odd_grid_px": geometry(1279, 721),
        },
    )
    print("Ready. Keep both CPU inputs for the queue.", flush=True)


def parent(bank, d, device):
    k = DOMAINS[d]
    return detector({k: bank / (k + ".safetensors")}, k, d, device)[d]


def build(bank):
    # Reuse the detector feature extractor. The proposal and ROI heads are new.
    backbone = parent(bank, "songdo", "cpu").backbone
    return FasterRCNN(
        backbone,
        num_classes=2,
        min_size=512,
        max_size=640,
        image_mean=[0.5] * 3,
        image_std=[0.25] * 3,
        rpn_anchor_generator=AnchorGenerator(
            ((8, 16, 32), (16, 32, 64), (32, 64, 128), (64, 128, 256)),
            ((0.5, 1.0, 2.0),) * 4,
        ),
        box_roi_pool=MultiScaleRoIAlign(["1", "2", "3", "4"], 5, 2),
        rpn_pre_nms_top_n_train=1200,
        rpn_post_nms_top_n_train=600,
        rpn_pre_nms_top_n_test=800,
        rpn_post_nms_top_n_test=400,
        box_score_thresh=0.01,
        box_detections_per_img=150,
    )


def cars(rows, d):
    label = renew.LABELS[d].index("car") + 1
    return [
        {"boxes": [[1, *b[1:]] for b in row["boxes"] if b[0] == label]} for row in rows
    ]


@torch.no_grad()
def predict(net, x, device, end, offset):
    result = []
    for batch in x.split(2):
        check(end)
        for p in net(batch.to(device).float() / 255):
            result.append(
                {
                    "boxes": p["boxes"].tolist(),
                    "labels": (p["labels"] + offset).tolist(),
                    "scores": p["scores"].tolist(),
                }
            )
    return result


def train(task, folder, bank, device, end):
    sources = list(DOMAINS) if task == "38" else ["songdo"]
    data = {}
    for d in sources:
        x, y = renew.read(bank, d, "train")
        data[d] = (x, cars(y, d))
    n = len(data["songdo"][1])

    def loss(net, ids):
        ims, targets = [], []
        for j in ids.tolist():
            ds = data[sources[j % len(sources)]]
            idx = j if task == "37" else int(torch.randint(len(ds[1]), ()))
            im, ts = renew.batch(ds, torch.tensor([idx]), device)
            ts[0]["labels"] += 1
            ims.append(degrade(im, [1, 1, 2, 4][int(torch.randint(4, ()))])[0])
            targets.append(ts[0])
        return sum(net(ims, targets).values())

    def evaluate(net, part):
        result = {}
        for d in sources if part == "validation" else DOMAINS:
            x, y = renew.read(bank, d, part)
            y = cars(y, d)
            for scale in (1, 2) if part == "validation" else (1, 2, 4):
                pred = [
                    p
                    for b in x.split(16)
                    for p in predict(net, degrade(b, scale), device, end, 0)
                ]
                result[f"{d}-{scale}"] = measure(y, pred, ["car"])
            del x
        return {"score": min(v["AP50"] for v in result.values()), "panels": result}

    return fit(
        folder,
        {"task": task, "epochs": 4, "batch": 2, "lr": 0.00015, "seed": 42},
        lambda: build(bank),
        device,
        end,
        n,
        loss,
        evaluate,
    )[0]


def measure(y, pred, labels):
    return {**audit(y, pred, labels), "small": renew.ap50(y, pred, True)["mean"]}


def collected(folder, bank, d, device, end):
    net = parent(bank, d, device).eval()
    for part in ("validation", "test"):
        x, _ = renew.read(bank, d, part)
        h, w = x.shape[-2:]
        for scale in (1, 2, 4):
            for i, b in enumerate(x.split(8)):
                check(end)
                dst = folder / f"{part}-{scale}-{i}.json"
                if dst.exists():
                    continue
                images = degrade(b, scale)
                full = predict(net, images, device, end, 1)
                tiles = [[] for _ in full]
                for l, t, r, bottom in views(w, h, True):
                    rows = predict(net, images[:, :, t:bottom, l:r], device, end, 1)
                    for pile, row in zip(tiles, rows, strict=True):
                        for box, c, s in zip(
                            row["boxes"], row["labels"], row["scores"], strict=True
                        ):
                            a, u, z, v = box
                            if s < 0.5 or (z - a) * (v - u) >= 1024:
                                continue
                            if (
                                (l and a < 2)
                                or (t and u < 2)
                                or (r < w and z > r - l - 2)
                                or (bottom < h and v > bottom - t - 2)
                            ):
                                continue
                            pile.append(([a + l, u + t, z + l, v + t], c, s))
                write(dst, {"full": full, "tiles": tiles})
        del x
    return {"domain": d, "views": 5}


def fuse(full, tiles, gate, cut):
    boxes = torch.tensor(full["boxes"], dtype=torch.float32).reshape(-1, 4)
    labels = torch.tensor(full["labels"], dtype=torch.long)
    scores = torch.tensor(full["scores"])
    keep = scores >= cut
    boxes, labels, scores = boxes[keep], labels[keep], scores[keep]
    extra = [v for v in tiles if v[2] >= gate]
    if extra:
        b, c, s = map(torch.tensor, zip(*extra, strict=True))
        b, s = b.float(), s.float()
        ok = ~((box_iou(b, boxes) > 0.35) & (c[:, None] == labels)).any(1)
        b, c, s = b[ok], c[ok], s[ok]
        ids = torchvision.ops.batched_nms(b, s, c, 0.45)
        boxes, labels, scores = [
            torch.cat((a, t[ids])) for a, t in ((boxes, b), (labels, c), (scores, s))
        ]
    return {
        "boxes": boxes.tolist(),
        "labels": labels.tolist(),
        "scores": scores.tolist(),
    }


def policies(folder, bank, d, end, cache_root=None):
    root = cache_root or folder.parent / ("39-" + d)
    results = {}
    options = {
        "full": (2, 0),
        "union": (0.65, 0),
        "strict": (0.85, 0),
        "filter": (2, 0.6),
        "both": (0.8, 0.6),
    }
    for part in ("validation", "test"):
        rows = load(bank / f"{d}-{part}.json")["rows"]
        results[part] = {}
        for scale in (1, 2, 4):
            chunks = [
                load(root / f"{part}-{scale}-{i}.json")
                for i in range((len(rows) + 7) // 8)
            ]
            full = [p for item in chunks for p in item["full"]]
            tiles = [p for item in chunks for p in item["tiles"]]
            panel = {}
            for key, params in options.items():
                check(end)
                dst = folder / f"{part}-{scale}-{key}.json"
                if not dst.exists():
                    preds = (
                        full
                        if key == "full"
                        else [
                            fuse(a, b, *params)
                            for a, b in zip(full, tiles, strict=True)
                        ]
                    )
                    m = measure(rows, preds, renew.LABELS[d])
                    m["over_300"] = sum(len(p["scores"]) > 300 for p in preds)
                    m["beyond_old_cap"] = sum(
                        max(0, len(p["scores"]) - 300) for p in preds
                    )
                    write(dst, m)
                m = load(dst)
                base = panel.get("full", m)
                delta = paired(base, m)
                good = m["small"] >= base["small"] and m["AP50"] >= base["AP50"]
                for c, v in m["classes"].items():
                    old = base["classes"][c]
                    good &= (
                        v["tp"] >= old["tp"]
                        and v["fp"] <= old["fp"]
                        and not delta["changes"][c]["hits"]["lost"]
                        and not delta["changes"][c]["clean"]["lost"]
                    )
                panel[key] = {**m, **delta, "safe": good}
            results[part][str(scale)] = panel
        if part == "validation":
            panels = list(results[part].values())
            chosen = max(
                (k for k in options if all(p[k]["safe"] for p in panels)),
                key=lambda k: (
                    sum(p[k]["small"] for p in panels),
                    -sum(v["fp"] for p in panels for v in p[k]["classes"].values()),
                ),
            )
            write(folder / "policy.json", {"chosen": chosen})
    return {"chosen": chosen, "panels": results}


def temporal(folder, bank, end):
    results = {}
    for part in ("validation", "test"):
        gt = {int(k): v for k, v in load(bank / (part + ".json")).items()}
        if set(gt) != set(e2e.SPLITS[part]):
            raise ValueError(part)
        if part == "validation":
            gt = {i: gt[i] for i in sorted(gt)[len(gt) // 2 :]}
        frames = {
            i: [
                v for v in load(bank / f"pyramid-{i}.json")["rows"] if v["score"] >= 0.5
            ]
            for i in sorted(gt)
        }
        raw = filter_tracks(tracks(frames, 0.5, 0.45), 4)
        scores = {}
        for gap, cos, window in [
            (9, 0.8, 3),
            (9, 0.8, 7),
            (12, 0.85, 7),
            (16, 0.9, 12),
        ]:
            check(end)
            key = f"{gap}-{window}"
            dst = folder / f"{part}-{key}.json"
            if not dst.exists():
                tr = (
                    stitch(raw, frames, gap, cos)
                    if window == 3
                    else history(raw, frames, gap, cos, window)
                )
                write(dst, {"metrics": score(gt, tr), "tracks": tr})
            v = load(dst)["metrics"]
            base = scores.get("9-3", v)
            v["safe"] = (
                all(v[k] == base[k] for k in ("TP", "FP", "FN"))
                and v["switches"] <= base["switches"]
                and v["IDF1"] >= base["IDF1"]
            )
            scores[key] = v
        if part == "validation":
            chosen = max(
                (k for k in scores if scores[k]["safe"]),
                key=lambda k: (scores[k]["IDF1"], scores[k]["MOTA"]),
            )
            write(folder / "policy.json", {"chosen": chosen})
        results[part] = scores
    return {"chosen": chosen, "panels": results}


def history(rows, frames, gap, cos, window):
    from collections import defaultdict

    vectors = {
        (i, tuple(v["xy"])): torch.tensor(v["feature"])
        for i, items in frames.items()
        for v in items
    }
    smooth = defaultdict(list)
    seq = defaultdict(list)
    for row in sorted(rows, key=lambda x: x["frame"]):
        i, xy = row["frame"], row["xy"]
        buf = seq[row["track"]]
        buf.append(vectors[i, tuple(xy)])
        vec = torch.nn.functional.normalize(torch.stack(buf[-window:]).mean(0), dim=0)
        smooth[i].append({"xy": xy, "feature": vec.tolist()})
    return stitch(rows, smooth, gap, cos)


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

            if task in TRAIN:
                report = train(task, folder, bank, device, end)
            elif task.startswith("39-"):
                report = collected(folder, bank, task.split("-")[1], device, end)
            elif task.startswith("40-"):
                report = policies(folder, bank, task.split("-")[1], end)
            else:
                report = temporal(folder, bank, end)
            write(dst, report)
            torch.cuda.empty_cache()
        if task in TRAIN:
            renew.verify(folder)
    write(progress, {"done": len(tasks), "current": None})


def run(source, minutes, resume):
    deadline = time.monotonic() + minutes * 60
    marker = e2e.WORK / "pause-renew3641"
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
    prep = e2e.unique("renew3641-data/ready.json")
    ready = load(prep / "ready.json")
    if ready["parent"] != digest(bank / "ready.json"):
        raise ValueError("Changed original input")
    if ready["source"] != source or not ready["private"]:
        raise ValueError("Wrong CPU build")
    identity["cpu"] = digest(prep / "ready.json")
    for name, sha in load(bank / "ready.json")["assets"].items():
        check(deadline)
        if digest(bank / name) != sha:
            raise ValueError(name)
    out = e2e.workspace("renew3641", identity, resume)

    def launch(i):
        rc = subprocess.run(
            [sys.executable, "-m", "renew3641", str(i), str(out), str(deadline)],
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
    reports, weights = {"36": ready["36"]}, {}
    for lane in LANES:
        for name in lane:
            reports[name] = load(out / name / "report.json")
            if name in TRAIN:
                _, weights[name] = renew.verify(out / name)
    print("Complete. Keep renew3641 private.", flush=True)
    write(out / "weights.json", weights)
    write(out / "summary.json", reports)


if __name__ == "__main__":
    try:
        worker(int(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
    except Pause:
        sys.exit(75)
