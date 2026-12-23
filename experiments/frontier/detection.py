"""Renew3-6 and vehicle transfer. Reuse original private CPU banks."""

import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import renew
import renew2
import torch
from hl.checkpoint import Pause, check
from hl.data import load, write
from torch import nn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import FeaturePyramidNetwork, box_iou
from vehicle_e2e import run as e2e

from openaerialai.tracks.prepare import digest

from . import fit

VEHICLES = ("native", "dense", "pyramid")
LANES = (("native", "pyramid"), ("dense", "radar"))
BANKS = ("renew-data", "renew2-data", "vehicle-e2e-data")


class Backbone(nn.Module):
    out_channels = 96

    def __init__(self, base, pyramid):
        super().__init__()
        self.blocks = base.blocks
        self.merge = FeaturePyramidNetwork([64, 96, 96, 96], 96) if pyramid else None
        if not pyramid:
            self.proj = nn.Conv2d(64, 96, 1)

    def forward(self, x):
        maps = {}
        for i, layer in enumerate(self.blocks):
            x = layer(x)
            if i:
                maps[str(i)] = x
        if self.merge is not None:
            return self.merge(maps)
        maps["1"] = self.proj(maps["1"])
        return maps


def detector(task):
    if task not in (*VEHICLES, "radar"):
        raise ValueError(task)
    net = renew2.model("ships") if task == "radar" else renew.model("songdo")
    if task != "native":
        net.backbone = Backbone(net.backbone, task != "dense")
        net.anchor_generator = AnchorGenerator(
            ((4,), (8,), (16,), (32,)), ((1.0,),) * 4
        )
    # FCOS applies ReLU after this layer. Keep a gradient for negative logits.
    head = net.head.regression_head
    nn.init.constant_(head.bbox_reg.bias, 0.54)
    head.bbox_reg = nn.Sequential(head.bbox_reg, nn.Softplus())
    if task != "radar":
        net.transform.min_size = (544,)
        net.transform.max_size = 960
    net.detections_per_img = 300
    return net


def audit(rows):
    boxes = torch.tensor([v for r in rows for v in r["boxes"]], dtype=torch.float32)
    labels, l, t, r, b = boxes.T
    if not (
        torch.isfinite(boxes).all()
        and (
            (labels >= 1)
            & (labels <= 4)
            & (labels == labels.long())
            & (l >= 0)
            & (t >= 0)
            & (r <= 960.001)
            & (b <= 544.001)
            & (r > l)
            & (b > t)
        ).all()
    ):
        raise ValueError("Invalid Songdo boxes")
    oracle = [
        {
            "boxes": [a[1:] for a in row["boxes"]],
            "labels": [a[0] for a in row["boxes"]],
            "scores": [1.0] * len(row["boxes"]),
        }
        for row in rows
    ]
    if renew.ap50(rows, oracle, False)["mean"] < 0.99999:
        raise ValueError("AP50 round trip failed")
    sizes = torch.stack([r - l, b - t], 1)
    return {
        "oracle_AP50": 1.0,
        "targets": len(boxes),
        "median_wh": sizes.median(0).values.tolist(),
        "under_8px_old": float((sizes.amin(1) * 2 / 3 < 8).float().mean()),
    }


@torch.no_grad()
def diagnostics(net, x, rows, device, deadline):
    num = dead = hits = total = 0
    max_score = 0.0
    for i in range(0, min(len(x), 32), 2):
        check(deadline)
        preds = net(x[i : i + 2].to(device).float() / 255)
        for p, row in zip(preds, rows[i : i + 2], strict=True):
            boxes = p["boxes"].cpu()
            gt = torch.tensor(row["boxes"]).reshape(-1, 5)
            num += len(boxes)
            total += len(gt)
            if len(boxes):
                dead += int(((boxes[:, 2:] - boxes[:, :2]).amin(1) <= 0).sum())
                hits += int((box_iou(boxes, gt[:, 1:]).amax(0) >= 0.5).sum())
                max_score = max(max_score, float(p["scores"].max()))
    return {
        "boxes": num,
        "degenerate": dead,
        "max_score": max_score,
        "class_agnostic_recall50": hits / max(total, 1),
    }


def tile(x, y):
    # Training-only crop. FCOS scales this crop back to its 960x544 input.
    h, w = x.shape[-2:]
    top = int(torch.randint(h // 2 + 1, ()))
    left = int(torch.randint(w // 2 + 1, ()))
    for t in y:
        boxes = t["boxes"] - t["boxes"].new_tensor([left, top] * 2)
        boxes[:, 0::2].clamp_(0, w // 2)
        boxes[:, 1::2].clamp_(0, h // 2)
        keep = ((boxes[:, 2:] - boxes[:, :2]) >= 2).all(1)
        t["boxes"] = boxes[keep]
        t["labels"] = t["labels"][keep]
    return x[:, :, top : top + h // 2, left : left + w // 2], y


def trial(bank, out, task, device, deadline):
    ship = task == "radar"
    name = "ships" if ship else "songdo"
    read = renew2.read if ship else renew.read
    cfg = {
        "task": task,
        "data": digest(bank / "ready.json"),
        "epochs": 10,
        "seed": 42,
        "batch": 2,
        "lr": 0.0002,
        "initialization": "random",
        "labels": ["ship"] if ship else renew.LABELS["songdo"],
    }
    folder = out / task
    if (folder / "result.json").exists():
        if load(folder / "fit.json")["config"] != cfg:
            raise ValueError("Incompatible detector")
        return renew.verify(folder)
    data = read(bank, name, "train")
    val = read(bank, name, "validation")

    def loss(net, ids):
        x, y = renew.batch(data, ids, device)
        if not ship and torch.rand(()).item() < 0.5:
            x, y = tile(x, y)
        return sum(net(x, y).values())

    def metrics(net, part):
        x, y = val if part == "validation" else read(bank, name, part)
        preds = []
        for images in x.split(2):
            check(deadline)
            for d in net(images.to(device).float() / 255):
                d["labels"] += 1
                preds.append({k: v.cpu().tolist() for k, v in d.items()})
        result = renew.ap50(y, preds, False)
        per = dict(
            zip(
                cfg["labels"],
                list(result["per_class"].values())[: len(cfg["labels"])],
                strict=True,
            )
        )
        return {
            "score": result["mean"],
            "AP50": result["mean"],
            "classes": per,
            "diagnostics": diagnostics(net, x, y, device, deadline),
        }

    torch.manual_seed(42)
    return fit(
        folder,
        cfg,
        lambda: detector(task),
        device,
        deadline,
        len(data[0]),
        loss,
        metrics,
    )


def banks():
    return [e2e.unique(name + "/ready.json") for name in BANKS]


def inputs(paths):
    return {k: digest(p / "ready.json") for k, p in zip(BANKS, paths, strict=True)}


def stage(paths, out, deadline):
    for folder, prefix in zip(paths, ["songdo", "ships", ""], strict=True):
        for k, v in load(folder / "ready.json")["assets"].items():
            check(deadline)
            if k.startswith(prefix) and digest(folder / k) != v:
                raise ValueError("Damaged data " + k)
    rows = load(paths[0] / "songdo-validation.json")["rows"]
    report = audit(rows)
    write(out / "ready.json", {"banks": inputs(paths), "audit": report})
    print(report, flush=True)


def run(version, mode, minutes, resume):
    deadline = time.monotonic() + minutes * 60
    marker = e2e.WORK / "pause-renew36"
    marker.unlink(missing_ok=True)
    os.environ["HL_PAUSE"] = str(marker)
    signal.signal(signal.SIGINT, lambda *_: marker.touch())
    paths = banks()
    try:
        if mode == "prepare":
            if torch.cuda.is_available():
                raise ValueError("Choose CPU")
            out = e2e.workspace(
                "renew36-data", {"source": version, "banks": inputs(paths)}, resume
            )
            stage(paths, out, deadline)
            return
        if torch.cuda.device_count() != 2 or any(
            "T4" not in torch.cuda.get_device_name(i) for i in range(2)
        ):
            raise ValueError("Choose T4 x2")
        audit_dir = e2e.unique("renew36-data/ready.json")
        if load(audit_dir / "identity.json") != {
            "source": version,
            "banks": inputs(paths),
        } or load(audit_dir / "ready.json")["banks"] != inputs(paths):
            raise ValueError("Run matching CPU preparation")
        air = e2e.unique("vehicle-e2e/air/fit.json")
        previous = e2e.unique("renew-kaggle/songdo/fit.json")
        identity = {
            "version": version,
            "torch": str(torch.__version__),
            "banks": inputs(paths),
            "air": e2e.validate(air, "air"),
            "prior": {k: e2e.validate(previous.parent / k, k) for k in renew.LANES},
        }
        if (
            load(air / "fit.json")["config"]["data"]
            != identity["banks"]["vehicle-e2e-data"]
        ):
            raise ValueError("Mismatched tracking bank")
        for k in renew.LANES:
            if (
                load(previous.parent / k / "fit.json")["config"]["data"]
                != identity["banks"]["renew-data"]
            ):
                raise ValueError("Mismatched detector bank")
        out = e2e.workspace("renew36", identity, resume)
        if not (out / "renew3.json").exists():
            x, rows = renew.read(paths[0], "songdo", "validation")
            report = {}
            for k in renew.LANES:
                folder = previous.parent / k
                model = e2e.restore(folder, k, "cuda:0")
                report[k] = {
                    "selected_epoch": load(folder / "fit.json")["epoch"],
                    "best": diagnostics(model, x, rows, "cuda:0", deadline),
                }
                last = folder / "epoch-12.safetensors"
                if digest(last) != load(last.with_suffix(".json"))["sha"]:
                    raise ValueError("Changed last epoch")
                model.load_state_dict(e2e.load_file(str(last)))
                report[k]["last"] = diagnostics(model, x, rows, "cuda:0", deadline)
            write(out / "renew3.json", report)
            print("Renew3", report, flush=True)
            del x, model

        def lane(i):
            args = [
                sys.executable,
                "-m",
                "frontier.detection",
                str(i),
                str(out),
                str(deadline),
                str(paths[0]),
                str(paths[1]),
            ]
            rc = subprocess.run(
                args,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i)),
                start_new_session=True,
                check=False,
            ).returncode
            if rc == 75:
                raise Pause()
            if rc:
                raise RuntimeError(f"Lane {i} failed with exit code {rc}")

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lane, range(2)))
        results, files = {}, {}
        for task in (*VEHICLES, "radar"):
            results[task], files[task] = renew.verify(out / task)
        write(out / "weights.json", files)
        scores = {k: load(out / k / "fit.json")["score"] for k in VEHICLES}
        candidates = {k: out / k for k in VEHICLES if scores[k] > 0}
        transfer = out / "transfer"
        transfer.mkdir(exist_ok=True)
        if candidates:
            e2e.evaluate(
                paths[2], transfer, candidates, air, deadline, detector_factory=detector
            )
        write(
            out / "summary.json",
            {
                "test": results,
                "validation": scores,
                "e2e": load(transfer / "summary.json")
                if candidates
                else {"blocked": "All validation AP50 scores zero"},
            },
        )
        print("Complete. Save the private output.")
    except Pause:
        print("Paused. Save private output before leaving.")


if __name__ == "__main__":
    _, idx, dest, end, land, sea = sys.argv
    try:
        for task in LANES[int(idx)]:
            check(float(end))
            trial(
                Path(sea if task == "radar" else land),
                Path(dest),
                task,
                torch.device("cuda", 0),
                float(end),
            )
    except Pause:
        sys.exit(75)
