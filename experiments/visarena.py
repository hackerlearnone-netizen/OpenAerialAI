"""Private matched VisDrone transfer. No VisDrone labels enter training."""

import io
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import renew
import torch
import torchvision
from frontier import fit
from hl.checkpoint import Pause, check
from hl.data import fetch, load, write
from maps.data import SOURCE, pixels
from PIL import Image
from renew711 import focus
from renew1217.router import predictions
from renew1819 import audit, degrade, paired
from renew2023 import detector, e2e
from torchvision.ops import batched_nms

from openaerialai.tracks.prepare import digest

W, H = 1344, 768
REFS = {
    "yolo11": (
        "d370ae5666e04330073575f709306c67d4c55d3b",
        "6b8f9ff23bc6e4ab23dad2911067d87d9439ba209ce1f51b5f147e5e8e1edae7",
    ),
    "yolo26": (
        "ed4f6e79529666a452b3f89021a403a663e389d1",
        "b476c4fdbf0ff1ae8acde4b73508cf4eff22246778db70dae85ff196bf2ddb49",
    ),
    "yolov8": (
        "fe0657ddd8a2f678e5596e15efb9189aac198d1b",
        "76fd29a14b58fb7828752551ae8d837533c3f43e314fcdbb4608d787df72dff9",
    ),
}
DOMAINS = {
    "songdo": ("renew-data", "tiny19", [4, 9, 6, 10]),
    "parking": ("renew711-data", "person18", [1, 4]),
}
GROUPS = {"pedestrian": [1, 2], "car": [4, 5], "truck": [6], "bus": [9], "motor": [10]}


def group(label):
    return next((i for i, ids in enumerate(GROUPS.values(), 1) if label in ids), 0)


def jobs(plan):
    return (list(DOMAINS) if plan != "references" else []) + (
        list(REFS) if plan != "open" else []
    )


def test_pairs(names):
    entries = set(names)
    for name in sorted(names):
        path = PurePosixPath(name)
        if path.parent.name != "images" or path.suffix.lower() != ".jpg":
            continue
        label = str(path.parent.parent / "annotations" / (path.stem + ".txt"))
        if label not in entries:
            raise ValueError("Missing annotation for " + name)
        yield name, label


def annotations(text, w, h):
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        x, y, b, d, valid, c = map(int, line.split(",")[:6])
        l, t, r, u = max(0, x), max(0, y), min(w, x + b), min(h, y + d)
        if r <= l or u <= t:
            continue
        g = group(c) if valid else 0
        if g or not valid or c in (0, 11):
            rows.append([g, l, t, r - l, u - t])
    return rows


def acquire(url, path, sha, end):
    check(end)
    if not path.exists() or digest(path) != sha:
        fetch(url, path, sha, end)
    if digest(path) != sha:
        raise ValueError(path.name)


def prepare(bank, source, plan, inputs, end):
    bank.mkdir(exist_ok=True, parents=True)
    identity = {"code": source, "plan": plan}
    lock = bank / "identity.json"
    if lock.exists() and load(lock) != identity:
        raise ValueError("Changed CPU settings")
    write(lock, identity)
    assets = {}

    def stage(name, sha, src):
        check(end)
        dst = bank / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or digest(dst) != sha:
            tmp = dst.with_suffix(".partial")
            shutil.copyfile(src, tmp)
            if digest(tmp) != sha:
                raise ValueError(name)
            tmp.replace(dst)
        assets[name] = sha

    def find(pattern):
        paths = list(inputs.rglob(pattern))
        if len(paths) != 1:
            raise ValueError("Attach exactly one " + pattern)
        return paths[0].parent

    for k in jobs(plan):
        if k in DOMAINS:
            folder, parent, _ = DOMAINS[k]
            base = find(folder + "/ready.json")
            meta = load(base / "ready.json")["assets"]
            for split in ("train", "validation", "test"):
                for ext in ("json", "safetensors"):
                    name = f"{k}-{split}.{ext}"
                    stage(name, meta[name], base / name)
            root = find("renew1819/" + parent + "/fit.json")
            stage(
                parent + ".safetensors",
                load(root / "fit.json")["sha"],
                root / "best.safetensors",
            )
            detector({parent: bank / (parent + ".safetensors")}, parent, k, "cpu")
        else:
            rev, sha = REFS[k]
            url = f"https://huggingface.co/EdgeFirst/visdrone-{k}-det/resolve/{rev}/1344x768/onnx/visdrone-{k}m-det-fp32-1344x768.onnx"
            acquire(url, bank / (k + ".onnx"), sha, end)
            assets[k + ".onnx"] = sha
            reference(bank, k, False)(torch.zeros(3, H, W))
        print("Verified", k, flush=True)
    url, sha = SOURCE["test"]
    acquire(url, bank / "test.zip", sha, end)
    assets["test.zip"] = sha
    rows = []
    with ZipFile(bank / "test.zip") as z:
        for name, label in test_pairs(z.namelist()):
            check(end)
            with Image.open(io.BytesIO(z.read(name))) as im:
                w, h = im.size
            rows.append(
                [name, w, h, annotations(z.read(label).decode("utf-8-sig"), w, h)]
            )
    if len(rows) != 1610 or len({x[0] for x in rows}) != 1610:
        raise ValueError(
            f"Expected 1610 distinct test-dev images, found {len(rows)} entries and {len({x[0] for x in rows})} unique names"
        )
    write(bank / "frames.json", {"rows": rows})
    assets["frames.json"] = digest(bank / "frames.json")
    write(bank / "ready.json", {**identity, "assets": assets})
    print("Ready. Keep the entire CPU output private.", flush=True)


def adapt(folder, bank, domain, device, end):
    _, parent, _ = DOMAINS[domain]
    path = bank / (parent + ".safetensors")

    def build():
        return detector({parent: path}, parent, domain, "cpu")

    baseline = build().to(device).eval()
    data = renew.read(bank, domain, "train")

    def loss(net, ids):
        x, t = renew.batch(data, ids, device)
        images = []
        for i, im in enumerate(x):
            draw = float(torch.rand(()))
            if draw < 0.4:
                im, t[i] = focus(im, t[i], -1)
            elif draw < 0.7:
                im = degrade(im[None], 2 if draw < 0.6 else 4)[0]
            images.append(im)
        return sum(net[domain](images, t).values())

    def evaluate(net, split):
        x, y = renew.read(bank, domain, split)
        scores = {}
        for f in (1, 2):

            def measure(model, f=f):
                p = [
                    r
                    for b in x.split(16)
                    for r in predictions(model[domain], degrade(b, f), device, end)
                ]
                return audit(y, p, renew.LABELS[domain])

            dst = folder / f"control-{split}-{f}.json"
            if not dst.exists():
                write(dst, measure(baseline))
            a, b = load(dst), measure(net)
            delta = paired(a, b)
            penalty = sum(
                v["hits"]["lost"] + v["clean"]["lost"]
                for v in delta["changes"].values()
            ) / len(y)
            scores[str(f)] = {
                "parent": a,
                "model": b,
                **delta,
                "utility": b["AP50"] - a["AP50"] - penalty,
            }
        return {"panels": scores, "score": min(v["utility"] for v in scores.values())}

    cfg = {
        "task": domain,
        "parent": digest(path),
        "epochs": 4,
        "batch": 2,
        "lr": 0.000015,
        "seed": 42,
    }
    return fit(folder, cfg, build, device, end, len(data[1]), loss, evaluate)


REFERENCE_BASE = "415121bfafd0241695c5560c3a7f72579376c2f582bba98cc86c3f4a3fcfb1b8"


def decode(arr):
    if arr.shape != (1, 14, 21168) or not np.isfinite(arr).all():
        raise ValueError("Unexpected ONNX output")
    t = torch.from_numpy(arr[0]).T
    xy, wh = t[:, :2], t[:, 2:4]
    scores, labels = t[:, 4:].max(1)
    # Filter isolated malformed proposals without discarding an entire tile.
    # Preserve the original scale guard for systematic format errors.
    bad = ((wh < 0) | (wh > 3)).any(1) | (scores > 1.000001) | (scores < -0.000001)
    if bad.any():
        print("Invalid ONNX proposals", int(bad.sum()), "wh range",
              float(wh.min()), float(wh.max()), "score range",
              float(scores.min()), float(scores.max()), flush=True)
        if int(bad.sum()) * 100 > len(scores):
            raise ValueError("Unexpected normalized detections across >1% of proposals")
        xy, wh, scores, labels = (v[~bad] for v in (xy, wh, scores, labels))
    scores = scores.clamp(0, 1)
    return (
        torch.cat([xy - wh / 2, xy + wh / 2], 1) * torch.tensor([W, H, W, H]),
        scores,
        labels + 1,
    )


def reference(bank, k, gpu):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    providers = ["CUDAExecutionProvider"] if gpu else ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(bank / (k + ".onnx")), opts, providers=providers)
    if session.get_providers()[0] != providers[0]:
        raise RuntimeError("Missing ONNX execution provider")

    def infer(x):
        return decode(session.run(None, {"images": x[None].float().numpy() / 255})[0])

    return infer


def own(path, k):
    net = detector({k: path}, k, k, "cuda")[k]
    net.transform.min_size = (H,)
    net.transform.max_size = W
    net.score_thresh = 0.001
    net.nms_thresh = 0.6
    classes = torch.tensor(DOMAINS[k][2])

    @torch.no_grad()
    def infer(x):
        d = net(x[None].cuda().float() / 255)[0]
        return d["boxes"].cpu(), d["scores"].cpu(), classes[d["labels"].cpu()]

    return infer


def views(w, h, tiled):
    if not tiled:
        return [(0, 0, w, h)]
    a, b = round(w * 0.6), round(h * 0.6)
    return [(l, t, l + a, t + b) for l in (0, w - a) for t in (0, h - b)]


def frame(im, infer, tiled):
    det = []
    mapping = torch.tensor([group(k) for k in range(11)])
    for l, t, r, b in views(*im.size, tiled):
        scale = min(W / (r - l), H / (b - t))
        w, h = round(scale * (r - l)), round(scale * (b - t))
        x, y = (W - w) // 2, (H - h) // 2
        canvas = Image.new("RGB", (W, H), (114, 114, 114))
        canvas.paste(
            im.crop((l, t, r, b)).resize((w, h), Image.Resampling.BILINEAR), (x, y)
        )
        boxes, s, c = infer(pixels(canvas).contiguous())
        ids = mapping[c]
        boxes[:, ::2] = (boxes[:, ::2] - x).clamp(0, w) * ((r - l) / w) + l
        boxes[:, 1::2] = (boxes[:, 1::2] - y).clamp(0, h) * ((b - t) / h) + t
        keep = (s >= 0.001) & (ids > 0) & (boxes[:, 2:] > boxes[:, :2]).all(1)
        det.append((boxes[keep], s[keep], ids[keep]))
    boxes, s, c = [torch.cat(v) for v in zip(*det, strict=True)]
    idx = batched_nms(boxes, s, c, 0.6)
    boxes[:, 2:] -= boxes[:, :2]
    return torch.cat((c[:, None], s[:, None], boxes), 1)[idx].tolist()


def evaluate(rows, preds, classes):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO()
    images, ann, det = [], [], []
    for i, ((_, w, h, labels), items) in enumerate(zip(rows, preds, strict=True), 1):
        images.append({"id": i, "width": w, "height": h})
        for k, *box in labels:
            for cat in classes:
                if k in (0, cat):
                    ann.append(
                        {
                            "id": len(ann) + 1,
                            "image_id": i,
                            "category_id": cat,
                            "bbox": box,
                            "area": box[2] * box[3],
                            "iscrowd": int(k == 0),
                        }
                    )
        matched = [r for r in items if int(r[0]) in classes][:100]
        for k, s, *box in matched:
            det.append({"image_id": i, "category_id": int(k), "bbox": box, "score": s})
    gt.dataset = {
        "images": images,
        "categories": [{"id": k, "name": list(GROUPS)[k - 1]} for k in classes],
        "annotations": ann,
    }
    gt.createIndex()
    if det:
        dt = gt.loadRes(det)
    else:
        dt = COCO()
        dt.dataset = {**gt.dataset, "annotations": []}
        dt.createIndex()
    ev = COCOeval(gt, dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    def avg(v):
        ok = v[v >= 0]
        return float(ok.mean()) if len(ok) else None

    scores = {
        name: float(ev.stats[i])
        for i, name in enumerate(
            (
                "AP",
                "AP50",
                "AP75",
                "APsmall",
                "APmedium",
                "APlarge",
                "AR1",
                "AR10",
                "AR100",
                "ARsmall",
            )
        )
    }
    scores["classes"] = {
        list(GROUPS)[k - 1]: {
            "AP": avg(ev.eval["precision"][:, :, j, 0, 2]),
            "APsmall": avg(ev.eval["precision"][:, :, j, 1, 2]),
        }
        for j, k in enumerate(classes)
    }
    scores["frames"] = len(images)
    return scores


def benchmark(bank, out, k, tag, infer, end):
    rows = load(bank / "frames.json")["rows"]
    groups = {"people_car": [1, 2], "vehicles": [2, 3, 4, 5]}
    if k in DOMAINS:
        groups.pop("vehicles" if k == "parking" else "people_car")
    with ZipFile(bank / "test.zip") as z:
        for tiled in (False, True):
            folder = out / tag / ("tiles" if tiled else "full")
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "scores.json").exists():
                continue
            preds = []
            for i in range(0, len(rows), 16):
                check(end)
                path = folder / f"{i}.json"
                chunk = rows[i : i + 16]
                if not path.exists():
                    values = []
                    for name, w, h, _ in chunk:
                        check(end)
                        with Image.open(io.BytesIO(z.read(name))) as im:
                            if im.size != (w, h):
                                raise ValueError("Shape changed")
                            values.append(frame(im.convert("RGB"), infer, tiled))
                    write(path, {"rows": values})
                values = load(path)["rows"]
                if len(values) != len(chunk):
                    raise ValueError("Partial predictions")
                preds.extend(values)
                if i % 160 == 0:
                    print(tag, folder.name, i, flush=True)
            scores = {}
            for group_name, cats in groups.items():
                check(end)
                scores[group_name] = evaluate(rows, preds, cats)
            write(folder / "scores.json", scores)


def worker(bank, out, tasks, end):
    for k in tasks:
        check(end)
        write(out / f"status-{k}.json", {"state": "running"})
        if k in DOMAINS:
            torch.manual_seed(42)
            parent = DOMAINS[k][1]
            adapt(out / k, bank, k, torch.device("cuda:0"), end)
            for tag, path in [
                (parent, bank / (parent + ".safetensors")),
                (k, out / k / "best.safetensors"),
            ]:
                benchmark(bank, out, k, tag, own(path, k), end)
        else:
            benchmark(bank, out, k, k, reference(bank, k, True), end)
        write(out / f"status-{k}.json", {"state": "done"})


def report(bank, out, plan, source):
    weights, results = {}, {}
    for k in jobs(plan):
        if k in DOMAINS:
            _, weights[k] = renew.verify(out / k)
        for tag in [k, DOMAINS[k][1]] if k in DOMAINS else [k]:
            results[tag] = {
                p: load(out / tag / p / "scores.json") for p in ("full", "tiles")
            }
    write(out / "weights.json", weights)
    write(
        out / "summary.json",
        {"protocol": source, "frames": digest(bank / "frames.json"), "scores": results},
    )
    print("Complete. Keep all results private.", flush=True)


def main(root, stage, plan, source, minutes, resume):
    end = time.monotonic() + minutes * 60
    kaggle = root == Path("/kaggle/working")
    marker = Path("/tmp/visarena-stop")
    marker.unlink(missing_ok=True)
    os.environ["HL_PAUSE"] = str(marker)
    signal.signal(signal.SIGINT, lambda *_: marker.touch())
    if plan not in ("references", "open", "all"):
        raise ValueError(plan)
    name = "visarena-" + plan
    folder = root / name
    if kaggle and resume and not folder.exists():
        prior = e2e.unique(
            name + ("/identity.json" if stage == "prepare" else "/run.json")
        )
        tmp = root / (name + "-copy-" + str(os.getpid()))
        shutil.copytree(prior, tmp)
        tmp.rename(folder)
    if stage == "prepare":
        if torch.cuda.is_available():
            raise ValueError("Use CPU")
        prepare(folder, source, plan, e2e.INPUT if kaggle else root / "parents", end)
        return
    n = 2 if kaggle else 1
    if torch.cuda.device_count() != n or not all(
        any(
            s in torch.cuda.get_device_name(i)
            for s in (("T4",) if kaggle else ("L4", "A100"))
        )
        for i in range(n)
    ):
        raise ValueError("Select T4 x2 or Colab L4/A100")
    bank = e2e.unique(name + "/ready.json") if kaggle else folder
    ready = load(bank / "ready.json")
    # The decoder recovery changes only proposals that failed the original
    # validation. Keep completed prediction blocks and the original protocol.
    decoder_source = source
    if not kaggle and plan == "references" and ready["code"] == REFERENCE_BASE:
        source = REFERENCE_BASE
    if ready["code"] != source or ready["plan"] != plan:
        raise ValueError("Different CPU version")
    out = folder if kaggle else folder / "runs"
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "cpu": digest(bank / "ready.json"),
        "source": source,
        "torch": str(torch.__version__),
        "vision": str(torchvision.__version__),
    }
    if any(out.iterdir()) and load(out / "run.json") != meta:
        raise ValueError("Resume mismatch")
    write(out / "run.json", meta)
    local = Path("/tmp") / ("visarena-" + meta["cpu"][:16])
    local.mkdir(exist_ok=True)
    for file, sha in ready["assets"].items():
        check(end)
        p = local / file
        if not p.exists() or digest(p) != sha:
            shutil.copyfile(bank / file, p)
            if digest(p) != sha:
                raise ValueError(file)

    def launch(i):
        rc = subprocess.run(
            [
                sys.executable,
                "-m",
                "visarena",
                "worker",
                str(local),
                str(out),
                str(end),
                *jobs(plan)[i::n],
            ],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i)),
            start_new_session=True,
            check=False,
        ).returncode
        if rc not in (0, 75):
            marker.touch()
        return rc

    with ThreadPoolExecutor(n) as pool:
        codes = list(pool.map(launch, range(n)))
    if any(c not in (0, 75) for c in codes):
        raise RuntimeError(codes)
    if 75 in codes:
        raise Pause()
    report(local, out, plan, source)
    if plan == "references" and decoder_source != source:
        summary = load(out / "summary.json")
        summary["decoder_source"] = decoder_source
        summary["decoder_policy"] = "reject isolated invalid rows, fail above 1 percent"
        write(out / "summary.json", summary)


if __name__ == "__main__":
    try:
        if sys.argv[1] == "worker":
            worker(
                Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[5:], float(sys.argv[4])
            )
        else:
            main(
                Path(sys.argv[1]),
                *sys.argv[2:5],
                float(sys.argv[5]),
                sys.argv[6] == "True",
            )
    except Pause:
        print("Paused. Preserve the full output and resume.", flush=True)
        sys.exit(75)
