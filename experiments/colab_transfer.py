"""Private Colab transfer and fusion evaluation."""

import os
import signal
import sys
import time
from pathlib import Path

import renew
import torch
import torchvision
import visarena as arena
from frontier import fit
from hl.checkpoint import Pause, check
from hl.data import load, write
from hl.seg import confusion, metrics
from renew1819 import audit, paired
from safetensors.torch import load_file
from torchvision.models import detection as det

if ".zip" in __file__:
    from paired_water import Paired
else:
    from fsp.paired import Paired
from openaerialai.tracks.prepare import digest

MODELS = {
    "mobile": (
        det.fasterrcnn_mobilenet_v3_large_fpn,
        det.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1,
    ),
    "resnet": (
        det.fasterrcnn_resnet50_fpn,
        det.FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
    ),
}
MAP = {1: 1, 3: 4, 4: 10, 6: 9, 8: 6}


def build(key):
    factory, w = MODELS[key]
    net = factory(
        weights=w,
        trainable_backbone_layers=0,
        box_score_thresh=0.001,
        box_nms_thresh=0.6,
        box_detections_per_img=300,
    )
    net.requires_grad_(False)
    net.roi_heads.box_predictor.requires_grad_(True)
    return net


def paths(root):
    base = root.parent
    return (
        base / "visarena-v1/visarena-references",
        base / "sensors-next/renew-v1",
        base / "adaptation-v1/fsp-v1",
    )


def prepare(root, bank, plan, source, end):
    vis, old, fsp = paths(root)
    assets = {}

    def add(p, expected=None):
        check(end)
        sha = digest(p)
        if expected and sha != expected:
            raise ValueError(p.name)
        assets[p.relative_to(root.parent).as_posix()] = sha

    meta = {"source": source, "plan": plan}
    if plan == "fusion":
        ready = fsp / "data/ready.json"
        add(ready)
        for part in ("validation", "test"):
            for name, sha in load(ready)["fusion"][part]:
                add(ready.parent / name, sha)
        for kind, sha in {
            "optical": "6e80cbccb08ce519eec1527f0f741307568356adf06276c33185ad92a392fa87",
            "sar": "3506698eddcffb696fdd2a47b508e4593d73a00dc5da51535e20f5032e5f6e51",
        }.items():
            add(ready.parent / (kind + ".safetensors"), sha)
        folder = fsp / "runs/fsp/fusion"
        add(folder / "best.safetensors", load(folder / "summary.json")["fit"]["sha"])
    else:
        ready = load(vis / "ready.json")
        for name in ("frames.json", "test.zip"):
            add(vis / name, ready["assets"][name])
        if len(load(vis / "frames.json")["rows"]) != 1610:
            raise ValueError("Expected VisArena references")
        if plan == "foundation":
            candidates = list(old.glob("*/data/parking-train.json"))
            if len(candidates) != 1:
                raise ValueError("Expected one completed Renew Colab KIOS bank")
            data = candidates[0].parent
            meta["data"] = data.relative_to(root.parent).as_posix()
            for part in ("train", "validation", "test"):
                for ext in ("json", "safetensors"):
                    name = f"parking-{part}.{ext}"
                    add(data / name, load(data / "ready.json")["assets"][name])
        for key, (_, w) in MODELS.items():
            check(end)
            path = Path(torch.hub.get_dir()) / "checkpoints" / Path(w.url).name
            prefix = path.stem.split("-")[-1]
            if path.exists() and not digest(path).startswith(prefix):
                raise ValueError("Invalid model cache")
            build(key)
            add(path)
            print("Verified", key, flush=True)
    write(bank / "ready.json", {**meta, "assets": assets})
    print("Ready", plan, flush=True)


def mapped(p, parking):
    table = torch.zeros(91, dtype=torch.long, device=p["labels"].device)
    for k, v in MAP.items():
        table[k] = v
    ids = table[p["labels"]]
    ok = ((ids == 1) | (ids == 4)) if parking else ids > 0
    return tuple(v[ok].cpu() for v in (p["boxes"], p["scores"], ids))


def infer(net):
    net.eval()
    net.transform.min_size = (arena.H,)
    net.transform.max_size = arena.W

    # VisArena remaps the returned CPU boxes in place after forward returns.
    @torch.no_grad()
    def forward(x):
        return mapped(net(x[None].cuda().float() / 255)[0], False)

    return forward


def adapt(key, data, out, end, device="cuda"):
    # The checkpoint writer and RNG restore path both inspect device.type.
    device = torch.device(device)
    x, rows = renew.read(data, "parking", "train")

    def loss(net, ids):
        x1, labels = renew.batch((x, rows), ids, device)
        for target in labels:
            target["labels"] = 1 + target["labels"] * 2
        return sum(net(x1, labels).values())

    def evaluate(net, part):
        images, y = renew.read(data, "parking", part)
        pred = []
        for b in images.split(2):
            check(end)
            for item in net(b.to(device).float() / 255):
                boxes, s, c = mapped(item, True)
                pred.append(
                    {
                        "labels": torch.where(c == 4, 2, 1).tolist(),
                        "boxes": boxes.tolist(),
                        "scores": s.tolist(),
                    }
                )
        a = audit(y, pred, renew.LABELS["parking"])
        return {**a, "score": a["AP50"]}

    cfg = {"task": key, "lr": 0.0001, "epochs": 3, "seed": 42, "batch": 2}
    before = out / "before.json"
    if not before.exists():
        with torch.no_grad():
            write(before, evaluate(build(key).to(device).eval(), "test"))
    test, files = fit(
        out, cfg, lambda: build(key), device, end, len(rows), loss, evaluate
    )
    base = load(before)
    return {"before": base, "after": test, **paired(base, test)}, files


def condition(x, k):
    x = x.clone()
    h, w = x.shape[-2:]
    if k == "no_sar":
        x[:, :2] = 0
    elif k == "no_optical":
        x[:, 2:] = 0
    elif k == "obscured":
        x[:, 2:, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 0
    return x


def route(x, probs, t):
    fraction = (x[:, 2:] == 0).all(1).float().mean((1, 2))
    absent = (x[:, :2] == 0).flatten(1).all(1)

    def choose(mask, a, b):
        return torch.where(mask[:, None, None, None], a, b)

    return choose(
        absent,
        probs["optical"],
        choose(
            fraction > 0.99,
            probs["sar"],
            choose(fraction >= t, probs["gated"], probs["optical"]),
        ),
    )


@torch.inference_mode()
def fusion(fsp, out, end):
    bank = fsp / "data"
    ready = load(bank / "ready.json")
    nets = {}
    for k in ("gated", "optical", "sar"):
        p = (
            fsp / "runs/fsp/fusion/best.safetensors"
            if k == "gated"
            else bank / (k + ".safetensors")
        )
        net = Paired(k)
        net.load_state_dict(load_file(str(p)))
        nets[k] = net.eval().cuda()
    result = {}
    for part in ("validation", "test"):
        panels = {}
        for mode in ("paired", "no_sar", "no_optical", "obscured"):
            matrices = {}
            for i, (name, _) in enumerate(ready["fusion"][part]):
                check(end)
                dst = out / f"{part}-{mode}-{i}.json"
                if not dst.exists():
                    data = load_file(str(bank / name))
                    cm = {}
                    for x, y in zip(
                        data["x"].split(2), data["y"].split(2), strict=True
                    ):
                        check(end)
                        x = condition(x.cuda().float(), mode)
                        probs = {k: v(x) for k, v in nets.items()}
                        opts = {
                            "gated": probs["gated"],
                            **{str(t): route(x, probs, t) for t in (0.05, 0.15, 0.3)},
                        }
                        for k, p in opts.items():
                            cm[k] = cm.get(k, 0) + confusion(p.argmax(1), y.cuda(), 2)
                    write(dst, {k: v.tolist() for k, v in cm.items()})
                for k, v in load(dst).items():
                    matrices[k] = matrices.get(k, 0) + torch.tensor(v)
            panels[mode] = {
                k: metrics(v, ["negative", "positive"]) for k, v in matrices.items()
            }
        if part == "validation":
            chosen = max(
                matrices,
                key=lambda k: min(row[k]["mean_iou"] for row in panels.values()),
            )
            write(out / "policy.json", {"chosen": chosen})
        result[part] = panels
    return {"chosen": chosen, "panels": result}


def run(root, stage, plan, source, minutes):
    end = time.monotonic() + minutes * 60
    marker = Path("/tmp/transfer-stop")
    marker.unlink(missing_ok=True)
    os.environ["HL_PAUSE"] = str(marker)
    signal.signal(signal.SIGINT, lambda *_: marker.touch())
    torch.hub.set_dir(str(root / "hub"))
    plans = {
        "detection": ["transfer", "foundation"],
        "all": ["transfer", "foundation", "fusion"],
    }.get(plan, [plan])
    for item in plans:
        check(end)
        print(stage, item, flush=True)
        execute(root, stage, item, source, end)
    if len(plans) > 1:
        dst = root / ("visarena-" + plan)
        dst.mkdir(exist_ok=True)
        if stage == "prepare":
            write(dst / "ready.json", {"plans": plans, "source": source})
        else:
            results = {
                k: load(root / ("visarena-" + k) / "runs/summary.json") for k in plans
            }
            if results["transfer"]["frames"] != results["foundation"]["frames"]:
                raise ValueError("Unmatched frames")
            write(dst / "summary.json", results)


def retention(vis, folder, groups, end):
    from collections import Counter

    from audit_visarena import compare

    frames = load(vis / "frames.json")["rows"]
    totals = {k: Counter() for k in groups}
    for i in range(0, len(frames), 16):
        check(end)
        dst = folder / f"audit-{i}.json"
        if not dst.exists():
            block = {k: Counter() for k in groups}
            full, tiles = [
                load(folder / view / f"{i}.json")["rows"] for view in ("full", "tiles")
            ]
            for row, x, y in zip(frames[i : i + 16], full, tiles, strict=True):
                for k in groups:
                    block[k].update(
                        compare(
                            row[3], x, y, [1, 2] if k == "people_car" else [2, 3, 4, 5]
                        )
                    )
            write(dst, block)
        for k, v in load(dst).items():
            totals[k].update(v)
    return totals


# Both runtime fixes preserve the CPU assets and training protocol.
PRE_DEVICE_FIX = "287e094dab32b73287006025ee98aad2a38b2a0a68f1889c9d2062a35f4d93e2"
PRE_FIX_SOURCE = "d9a6cbebe93c5434c45fcff9d24ae36b8f0713457cd6e1c545b349f7036c2a93"


def execute(root, stage, plan, source, end):
    bank = root / ("visarena-" + plan)
    bank.mkdir(parents=True, exist_ok=True)
    if stage == "prepare":
        return prepare(root, bank, plan, source, end)
    if not any(k in torch.cuda.get_device_name() for k in ("L4", "A100")):
        raise ValueError("Use L4 or A100")
    ready = load(bank / "ready.json")
    if (
        ready["source"] not in (source, PRE_FIX_SOURCE, PRE_DEVICE_FIX)
        or ready["plan"] != plan
    ):
        raise ValueError("Wrong CPU output")
    out = bank / "runs"
    out.mkdir(exist_ok=True)
    identity = [
        digest(bank / "ready.json"),
        str(torch.__version__),
        str(torchvision.__version__),
    ]
    if (out / "identity.json").exists() and load(out / "identity.json")[
        "id"
    ] != identity:
        raise ValueError("Changed inputs")
    write(out / "identity.json", {"id": identity})
    for name, sha in ready["assets"].items():
        check(end)
        if digest(root.parent / name) != sha:
            raise ValueError(name)
    if (out / "summary.json").exists():
        if plan == "foundation":
            for key in MODELS:
                renew.verify(out / key)
        print("Reusing completed", plan, flush=True)
        return
    vis, _, fsp = paths(root)
    if plan == "fusion":
        write(out / "summary.json", fusion(fsp, out, end))
    else:
        scores, files, source_tests, audits = {}, {}, {}, {}
        for key in MODELS:
            check(end)
            torch.manual_seed(42)
            folder = out / key
            folder.mkdir(exist_ok=True)
            print("Starting", key, flush=True)
            if plan == "foundation":
                source_tests[key], files[key] = adapt(
                    key, root.parent / ready["data"], folder, end
                )
                write(out / "weights.json", files)
            net = build(key)
            if plan == "foundation":
                net.load_state_dict(load_file(str(folder / "best.safetensors")))
            arena.benchmark(
                vis,
                out,
                "parking" if plan == "foundation" else key,
                key,
                infer(net.cuda()),
                end,
            )
            scores[key] = {
                view: load(folder / view / "scores.json") for view in ("full", "tiles")
            }
            audits[key] = retention(vis, folder, scores[key]["full"], end)
            write(out / "progress.json", {"done": list(scores)})
            del net
        write(
            out / "summary.json",
            {
                "frames": digest(vis / "frames.json"),
                "scores": scores,
                "kios": source_tests,
                "retention": audits,
            },
        )
    print("Complete. Keep private.", flush=True)


if __name__ == "__main__":
    try:
        run(Path(sys.argv[1]), *sys.argv[2:5], float(sys.argv[5]))
    except Pause:
        print("Paused. Rerun unchanged.", flush=True)
