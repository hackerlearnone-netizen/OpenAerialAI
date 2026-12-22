"""Frozen thermal transfer and end-to-end vehicle detection, association and retrieval."""

import numpy as np
import torch
from hl.checkpoint import check
from hl.data import load, write
from maps.data import WEIGHTS
from maps.models import build
from safetensors.torch import load_file
from sensors02.training import atomic
from sensors34 import detection, detector
from torch.nn import functional as F
from vision4 import retrieval, tracking

from openaerialai.tracks.prepare import digest

from .association import audit, link, scores
from .runner import vehicle


def rgb_detector(bank, kind):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.anchor_utils import AnchorGenerator

    if kind == "coco":
        net = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=608, max_size=1024)
        net.load_state_dict(torch.load(bank / WEIGHTS["det"][0], map_location="cpu", weights_only=True))
        # The COCO checkpoint uses frozen batch normalization.
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eps = 0.0
        return net, {3, 6, 8}
    net = build("drone", bank)
    if kind == "tiny":
        net.rpn.anchor_generator = AnchorGenerator(
            ((6,), (12,), (24,), (48,), (96,)), ((0.5, 1.0, 2.0),) * 5
        )
    net.transform.min_size = (608,)
    net.transform.max_size = 1024
    net.load_state_dict(load_file(str(bank / "drone.safetensors")))
    return net, {4, 5, 6, 9}


def search(z, frames, identities):
    """Query each matched vehicle once. Gallery includes false alarms and other vehicles."""
    ids = np.asarray(identities)
    times = np.asarray(frames)
    results = []
    eligible = 0
    for key in np.unique(ids[ids >= 0]):
        first = int(np.flatnonzero(ids == key)[0])
        later = np.flatnonzero(times >= times[first] + 20)
        if not len(later):
            continue
        eligible += 1
        similarity = z[later] @ z[first]
        rank = later[np.argsort(-similarity, kind="stable")]
        results.append(
            dict(
                query=first,
                top5=rank[:5].tolist(),
                has_match=bool((ids[rank] == key).any()),
                rank1=bool(ids[rank[0]] == key),
                rank5=bool((ids[rank[:5]] == key).any()),
            )
        )
    return results


@torch.no_grad()
def process(images, rows, det, classes, encoder, net, kind, device, deadline):
    events = []
    crops = []
    frames = []
    for offset in range(0, len(rows), 2):
        check(deadline)
        pred = det(images[offset : offset + 2].to(device).float() / 255)
        for j, record in enumerate(pred):
            image = images[offset + j]
            boxes = []
            for c, score, box in zip(
                record["labels"].tolist(), record["scores"].tolist(), record["boxes"].tolist()
            ):
                if score < 0.3 or c not in classes:
                    continue
                a, b, r, d = map(int, box)
                if min(r - a, d - b) < 3:
                    continue
                boxes.append([len(crops), -1, a, b, r - a, d - b])
                crops.append(
                    F.interpolate(
                        image[:, b:d, a:r].float()[None],
                        size=(96, 96),
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )[0].byte()
                )
                frames.append(rows[offset + j]["frame"])
            events.append(dict(**rows[offset + j], detections=boxes))
    z = (
        retrieval.encode(encoder, torch.stack(crops), device, deadline)
        if crops
        else torch.empty((0, 128))
    )
    tracks = link(net, events, z.numpy(), kind, deadline)
    totals, ids = audit(events, tracks)
    results = search(z.numpy(), frames, ids)
    return dict(tracks=tracks, totals=totals, queries=results), z


def integration(bank, out, folder, device, deadline):
    ready = load(bank / "ready.json")
    keys = ("motion", "memory", "velocity")
    kind = max(keys, key=lambda k: load(out / "tracking" / k / "result.json")["score"])
    net = tracking.network("motion" if kind == "motion" else "hybrid")
    net.load_state_dict(load_file(str(out / "tracking" / kind / "best.safetensors")))
    net.eval()
    encoder = vehicle(bank, device)
    det, classes = rgb_detector(bank, ready["detector"])
    det.to(device).eval()
    totals = np.zeros(7, np.int64)
    index = {}
    queries = []
    for seq in ready["splits"]["test"]:
        check(deadline)
        meta = folder / (seq + ".json")
        file = folder / (seq + ".safetensors")
        if not meta.exists():
            name = "full-" + seq
            images = load_file(str(bank / (name + ".safetensors")))["x"]
            rows = load(bank / (name + ".json"))["rows"]
            report, z = process(images, rows, det, classes, encoder, net, kind, device, deadline)
            atomic(dict(embedding=z), file)
            write(meta, dict(**report, sha=digest(file)))
        report = load(meta)
        if digest(file) != report["sha"]:
            raise ValueError("Changed search index")
        totals += report["totals"]
        queries.extend(report["queries"])
        index[seq] = digest(meta)
        print(seq, report["totals"], flush=True)
    write(folder / "sequences.json", index)
    result = scores(totals)
    result.update(detector=ready["detector"], tracker=kind, queries=len(queries))
    for k in ("rank1", "rank5", "has_match"):
        result[k] = float(np.mean([q[k] for q in queries])) if queries else None
    return result, "sequences.json"


def external(bank, out, folder, task, kind, device, deadline):
    if task == "thermal":
        net = detector(bank)
        net.load_state_dict(load_file(str(bank / (kind + ".safetensors"))))
        net.transform.min_size = (512,)
        net.transform.max_size = 640
        rows = load(bank / "thermal.json")["rows"]
        images = load_file(str(bank / "thermal.safetensors"))["x"]
        net.to(device)
        predictions = []
        for start in range(0, len(rows), 50):
            check(deadline)
            chunk = folder / f"chunk-{start}"
            chunk.mkdir(exist_ok=True)
            file = chunk / "detections.json"
            if not file.exists():
                detection.evaluate(
                    net, (images[start : start + 50], rows[start : start + 50]), deadline, device, chunk
                )
            predictions.extend([[start + i, *rest] for i, *rest in load(file)["rows"]])
        report = detection.ap50(rows, predictions)
        write(folder / "detections.json", dict(rows=predictions, labels=detection.LABELS))
        path = "detections.json"
    else:
        report, path = integration(bank, out, folder, device, deadline)
    write(
        folder / "result.json",
        dict(test=report, evaluation_only=True, prediction=path, sha=digest(folder / path)),
    )
