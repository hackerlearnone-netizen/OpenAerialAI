"""Private Colab continuation queue. All choices use validation only."""

import gc
import re

import torch
from arena.batching import AutoBatch
from arena.data import dataset
from arena.hardware import compatible
from arena.models import Patches, encoder, head, tune
from hl.checkpoint import Pause, check, train
from hl.data import load, write
from hl.seg import confusion, metrics, segment_loss
from hl.transfer import multilabel
from maps.models import build
from maps.runner import dataset as maps_data
from maps04.data import PARENTS, parent
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from openaerialai.adaptation import gpu_matches
from openaerialai.tracks.common import resident, restore, trainable
from openaerialai.tracks.prepare import digest

from .drone import detail, drone
from .temporal import Temporal

SPECIALISTS = {"land": "large-full", "benv2": "large-lora", "burn": "prithvi_300-full"}
PLAN = {
    "maps05": ("drone", 42),
    "maps06": ("land", 137),
    "maps07": ("urban", 42),
    "champions02-137": ("benv2", 137),
    "champions02-2026": ("benv2", 2026),
    "champions03-137": ("burn", 137),
    "champions03-2026": ("burn", 2026),
    "champions03-change": ("change", 42),
}
PARTS = ("train", "validation", "test")


def sensor(root):
    return root.parent / "sensors-next"


def change_file(root, part):
    return (
        sensor(root)
        / "sensors2836-v1/28-29-30-31-32-33-34-35-36/data"
        / f"change-{part}.safetensors"
    )


def checkpoint(root, task, seed):
    if task == "drone":
        return root / "maps23-v1/runs/maps23/drone/best.safetensors"
    if task == "urban":
        return root / "maps04-v1/runs/maps04/land/best.safetensors"
    if task == "change":
        return (
            sensor(root)
            / "sensors3745-v1/37-38-39-40-41-42-43-44-45/runs/42-siamese/best.safetensors"
        )
    return (
        root
        / "champions-v1/runs/champions01"
        / f"{task}-champions-{seed}"
        / SPECIALISTS[task]
        / "best.safetensors"
    )


def architecture(root, task, labels, seed, end):
    path = checkpoint(root, task, seed)
    if task == "drone":
        return parent(root / "maps-v1/data", "drone").eval()
    if task == "change":
        net = Temporal(False)
    elif task == "urban":
        net = build("land", root / "maps-v1/data")
    else:
        key, method = SPECIALISTS[task].rsplit("-", 1)
        base, width = encoder(root, key, end)
        dense = task != "benv2"
        if dense:
            base = Patches(base, task)
        tune(base, method)
        net = nn.Sequential(base, head(width, len(labels), dense))
        restore(net, load_file(str(path)))
        return net.eval()
    net.load_state_dict(load_file(str(path)), strict=True)
    return net.eval()


def get_data(root, local, ready, task, end, cpu=False):
    if task in SPECIALISTS:
        info = ready["champions"]
        data, labels = dataset(root, local, info["inputs"], task, end)
        if list(labels) != info["panels"][task]["labels"]:
            raise ValueError("Changed labels")
        return (data if cpu else resident(data)), list(labels)
    if task == "change":
        data = {}
        for part in PARTS:
            p = change_file(root, part)
            if digest(p) != ready["change"][part]:
                raise ValueError("Changed temporal data")
            d = load_file(str(p))
            if d["x"].shape[1] != 9 or len(d["x"]) != len(d["y"]):
                raise ValueError("Unexpected temporal split")
            data[part] = (d["x"][:, 3:9].float(), d["y"])
        return (data if cpu else resident(data)), ["background", "change"]
    return maps_data(
        root / "maps-v1/data",
        ready["maps"]["original"],
        "land" if task == "urban" else "drone",
        end,
    )


def prepare(root, local, end, source):
    if torch.cuda.is_available():
        raise RuntimeError("Choose CPU")
    required = [checkpoint(root, *params) for params in PLAN.values()]
    required.extend(change_file(root, part) for part in PARTS)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing private inputs " + ", ".join(missing))
    dest = root / "atlas-v1/data"
    dest.mkdir(exist_ok=True, parents=True)
    maps = load(root / "maps04-v1/data/ready.json")
    ch = load(root / "champions-v1/data/ready.json")
    if maps["parents"] != PARENTS or maps["original"] != load(
        root / "maps-v1/data/ready.json"
    ):
        raise ValueError("Expected Maps04 CPU preparation and original Maps23 parents")
    ready = {
        "source": source,
        "maps": maps,
        "champions": ch,
        "parents": {},
        "change": {},
    }
    for part in PARTS:
        check(end)
        for name in ("land", "drone"):
            p = root / "maps-v1/data" / f"{name}_{part}.json"
            info = load(p)
            if (
                digest(p) != maps["original"][name][part]["manifest"]
                or digest(p.parent / info["file"]) != info["sha"]
            ):
                raise ValueError("Changed map inputs")
        change = change_file(root, part)
        ready["change"][part] = digest(change)
        if ready["change"][part] != load(change.with_suffix(".json"))["sha"]:
            raise ValueError("Changed temporal data " + part)
    tiles = root / "maps23-v1/data/tiles.json"
    if digest(tiles) != maps["tiles"]:
        raise ValueError("Changed tiles")
    for row in load(tiles):
        check(end)
        if digest(tiles.parent / row["file"]) != row["sha"]:
            raise ValueError("Changed training crop")
    checked = set()
    for name, (task, seed) in PLAN.items():
        check(end)
        print("Checking", name, flush=True)
        p = checkpoint(root, task, seed)
        sha = digest(p)
        if sha != load(p.parent / "fit.json")["sha"]:
            raise ValueError("Incorrect weights " + str(p))
        ready["parents"][name] = sha
        labels = []
        if task in SPECIALISTS or task == "change":
            if task not in checked:
                data, labels = get_data(root, local, ready, task, end, True)
                del data
                checked.add(task)
            elif task in SPECIALISTS:
                labels = ch["panels"][task]["labels"]
        net = architecture(root, task, labels, seed, end)
        del net
        gc.collect()
    write(dest / "ready.json", ready)
    print("Ready for Atlas", flush=True)


def boundary(y):
    valid = y != 255
    edge = torch.zeros_like(valid)
    for axis in (-1, -2):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[axis] = slice(1, None)
        b[axis] = slice(None, -1)
        i, j = tuple(a), tuple(b)
        diff = (y[i] != y[j]) & valid[i] & valid[j]
        edge[i] |= diff
        edge[j] |= diff
    return edge


def objective(task, y, k):
    if task == "benv2":
        n = y.float().sum(0)
        w = ((len(y) - n) / n.clamp_min(1)).sqrt().clamp(1, 4)
        return lambda z, t: F.binary_cross_entropy_with_logits(
            z, t.float(), pos_weight=w
        )
    counts = torch.zeros(k, device=y.device)
    for batch in y.split(32):
        counts += torch.bincount(batch[batch != 255].long(), minlength=k)
    weights = (counts.max() / counts.clamp_min(1)).sqrt().clamp(1, 4)

    def loss(z, t):
        t = t.long()
        ce = F.cross_entropy(
            z,
            t,
            ignore_index=255,
            reduction="none",
            weight=weights if task == "land" else None,
        )
        if task != "land":
            ce = ce * boundary(t)
        return segment_loss(z, t) + 0.5 * ce.sum() / (t != 255).sum().clamp_min(1)

    return loss


def thresholds(p, y):
    grid = torch.arange(2, 9, device=p.device).float() / 10
    pred = p[None] >= grid[:, None, None]
    hits = (pred & y.bool()[None]).sum(1)
    score = 2 * hits / (pred.sum(1) + y.sum(0)).clamp_min(1)
    return torch.where(y.sum(0) > 0, grid[score.argmax(0)], 0.5)


def measure(net, pair, task, labels, auto, cut=None):
    x, y = pair
    if task == "benv2":
        p = auto.predict("inference", net, x).sigmoid()
        if cut is None:
            cut = thresholds(p, y).tolist()
        pred = p >= p.new_tensor(cut)
        v = multilabel(p, y, labels)
        f1 = 2 * (pred & y.bool()).sum(0) / (pred.sum(0) + y.sum(0)).clamp_min(1)
        v.update(
            thresholds=cut,
            calibrated_macro_f1=float(f1.mean()),
            per_label_f1=f1.tolist(),
        )
        return v, (pred == y.bool()).float().mean(1).tolist()
    k = len(labels)
    cm = torch.zeros((k, k), dtype=torch.long, device=y.device)
    quality = []
    for start in range(0, len(x), 32):
        t = y[start : start + 32]
        p = auto.predict("inference", net, x[start : start + 32]).argmax(1)
        cm += confusion(p, t, k)
        quality.extend(
            (
                ((p == t) & (t != 255)).sum((1, 2))
                / (t != 255).sum((1, 2)).clamp_min(1)
            ).tolist()
        )
    return metrics(cm, labels), quality


def snapshot(net, path):
    temp = path.with_suffix(".tmp")
    save_file(trainable(net), str(temp))
    temp.replace(path)
    return digest(path)


def augment(x, y, task):
    if torch.rand(()) < 0.5:
        x = x.flip(-1)
        if task != "benv2":
            y = y.flip(-1)
    if task == "change" and torch.rand(()) < 0.5:
        x = x.clone()
        x[:, :3] = F.pad(x[:, :3], (1, 0, 0, 0), mode="replicate")[..., :-1]
    elif torch.rand(()) < 0.25:
        small = F.avg_pool2d(x.float(), 2)
        x = F.interpolate(
            small, size=x.shape[-2:], mode="bilinear", align_corners=False
        ).to(x.dtype)
    return x, y


def compare(task, a, b, old, new):
    key = "per_class_ap" if task == "benv2" else "iou"
    regressions = [
        k
        for k, v in a[key].items()
        if v is not None and (b[key].get(k) is None or b[key][k] < v)
    ]
    lost = sum(u > v for u, v in zip(old, new, strict=True))
    return {
        "per_class_regressions": regressions,
        "worse_images": lost,
        "better_images": sum(u < v for u, v in zip(old, new, strict=True)),
        "count": len(old),
        "review": bool(lost or regressions),
    }


class DetailModel(nn.Module):
    def __init__(self, net, factor):
        super().__init__()
        self.net = net
        self.factor = factor

    def forward(self, images):
        return self.net(detail(images, self.factor))


def continuation(net, data, labels, task, seed, folder, auto, end, parent_path):
    x, y = data["train"]
    dense = task != "benv2"
    batch = 8 if dense else 16
    key = "macro_ap" if not dense else "mean_iou"

    def scalar(v):
        return v["iou"]["change"] if task == "change" else v[key]

    cfg = {"task": task, "seed": seed, "epochs": 3, "batch": batch}
    auto.select("inference", net, x, 32 if dense else 128)
    meta = folder / "fit.json"
    best = folder / "best.safetensors"
    resume = folder / "resume.pt"
    baseline = folder / "baseline.json"
    if not baseline.exists():
        v, _ = measure(net, data["validation"], task, labels, auto)
        write(baseline, v)
    if not meta.exists():
        loss = objective(task, y, len(labels))
        auto.select("train", net, x, batch, loss, y, dense)
        rate = {
            "benv2": 0.00007,
            "burn": 0.000003,
            "land": 0.000003,
            "urban": 0.00002,
            "change": 0.0001,
        }[task]
        opt = torch.optim.AdamW(
            [p for p in net.parameters() if p.requires_grad], lr=rate, foreach=False
        )
        epoch = (
            torch.load(resume, map_location="cpu", weights_only=True)["epoch"]
            if resume.exists()
            else 0
        )

        def backward(ids):
            a, b = augment(x[ids], y[ids], task)
            return auto.backward(
                net, a, b, torch.arange(len(ids), device=x.device), loss, dense
            )

        def validate():
            nonlocal epoch
            val, _ = measure(net, data["validation"], task, labels, auto)
            epoch += 1
            stem = folder / f"epoch-{epoch:02d}"
            sha = snapshot(net, stem.with_suffix(".safetensors"))
            write(stem.with_suffix(".json"), {"sha": sha, "validation": val})
            print(task, seed, epoch, scalar(val), flush=True)
            return scalar(val)

        result = train(
            net,
            opt,
            folder,
            end,
            config=cfg,
            count=len(x),
            device=x.device,
            loss_fn=None,
            backward_step=backward,
            validate=validate,
            maximize=True,
        )
        del opt
        write(
            meta,
            {
                **result,
                "config": cfg,
                "sha": snapshot(net, best),
                "profile": auto.report,
            },
        )
    report = load(meta)
    if report["config"] != cfg or digest(best) != report["sha"]:
        raise ValueError("Changed fit")
    resume.unlink(missing_ok=True)
    control = load(baseline)

    def evaluate_test(name, cut):
        values = {}
        for factor in (1, 2):
            file = folder / f"{name}-detail-{factor}.json"
            if not file.exists():
                model = DetailModel(net, factor).eval()
                v, q = measure(model, data["test"], task, labels, auto, cut)
                write(file, {"metrics": v, "quality": q})
            values[factor] = load(file)
        return values

    old = folder / "control-detail-2.json"
    # Rebuild the parent for a paired test even if validation finished in this session.
    if not old.exists() or not (folder / "control-detail-1.json").exists():
        if task in ("change", "urban"):
            net.load_state_dict(load_file(str(parent_path)), strict=True)
        else:
            restore(net, load_file(str(parent_path)))
    prior_all = evaluate_test("control", control.get("thresholds"))
    restore(net, load_file(str(best)))
    val = load(folder / f"epoch-{report['epoch']:02d}.json")["validation"]
    new_all = evaluate_test("candidate", val.get("thresholds"))
    prior = prior_all[1]
    test, quality = new_all[1]["metrics"], new_all[1]["quality"]
    a, b = prior_all[2], new_all[2]
    return {
        "fit": report,
        "labels": labels,
        "test": test,
        "control": prior["metrics"],
        "validation_improved": scalar(val) > scalar(control),
        "half_detail": {
            "control": a["metrics"],
            "test": b["metrics"],
            "audit": compare(
                task, a["metrics"], b["metrics"], a["quality"], b["quality"]
            ),
        },
        "audit": compare(task, prior["metrics"], test, prior["quality"], quality),
    }


def execute(out, end, stage):
    results = {}
    weights = {}
    for name in PLAN:
        folder = out / name
        folder.mkdir(exist_ok=True)
        done = folder / "summary.json"
        write(
            out / "progress.json",
            {"complete": False, "completed": list(results), "current": name},
        )
        check(end)
        if not done.exists():
            print("Starting", name, flush=True)
            write(done, stage(name, folder))
            gc.collect()
            torch.cuda.empty_cache()
        row = load(done)
        for i in range(row["fit"]["config"]["epochs"] + 1):
            check(end)
            stem = f"epoch-{i:02d}" if i else "best"
            sha = load(folder / (stem + ".json"))["sha"] if i else row["fit"]["sha"]
            if digest(folder / (stem + ".safetensors")) != sha:
                raise ValueError("Corrupt checkpoint " + name + "/" + stem)
            weights[name + "/" + stem + ".safetensors"] = sha
        results[name] = row
        write(out / "weights.json", weights)
    write(out / "summary.json", results)
    write(out / "progress.json", {"complete": True, "completed": list(results)})
    print("Atlas complete. Keep all outputs private.", flush=True)


def run(job, root, local, deadline, source, run_id="atlas", rate=0.0):
    if job == "prepare":
        return prepare(root, local, deadline, source)
    if job != "atlas" or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id):
        raise ValueError("Invalid run")
    if torch.cuda.device_count() != 1 or not any(
        gpu_matches(k, torch.cuda.get_device_name(0)) for k in ("L4", "A100")
    ):
        raise RuntimeError("Select one L4 or A100")
    base = root / "atlas-v1"
    path = base / "data/ready.json"
    ready = load(path)
    if ready["source"] != source:
        raise ValueError("Use matching Atlas CPU preparation")
    out = base / "runs" / run_id
    out.mkdir(exist_ok=True, parents=True)
    gpu = torch.cuda.get_device_name(0)
    identity = {"gpu": gpu, "torch": str(torch.__version__), "manifest": digest(path)}
    previous = out / "identity.json"
    if previous.exists() and not compatible(load(previous), identity):
        raise ValueError("Changed inputs or runtime")
    write(previous, identity)
    sessions = out / "sessions.json"
    write(
        sessions,
        (load(sessions) if sessions.exists() else []) + [{"gpu": gpu, "rate": rate}],
    )

    def stage(name, folder):
        task, seed = PLAN[name]
        torch.manual_seed(seed)
        p = checkpoint(root, task, seed)
        if digest(p) != ready["parents"][name]:
            raise ValueError("Parent changed " + name)
        data, labels = get_data(root, local, ready, task, deadline)
        net = architecture(root, task, labels, seed, deadline).cuda()
        auto = AutoBatch(
            base / "batch-cache" / source, name, task, "continue", deadline
        )
        if task == "drone":
            result = drone(
                net, data, labels, folder, auto, root, ready["maps"], deadline
            )
        else:
            result = continuation(
                net, data, labels, task, seed, folder, auto, deadline, p
            )
        return {**result, "parent_sha": ready["parents"][name], "gpu": gpu}

    try:
        execute(out, deadline, stage)
    except Pause:
        print("Paused. Resume with the same ID", run_id, flush=True)
