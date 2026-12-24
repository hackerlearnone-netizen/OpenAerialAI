"""Sequential private Colab jobs for sensor fusion and spatial classification."""

import gc
import re

import torch
from arena.batching import AutoBatch
from arena.data import dataset
from arena.hardware import compatible
from arena.models import encoder, head, tune
from arena.trial import score
from hl.checkpoint import Pause, check, train
from hl.data import load, write
from hl.seg import confusion, metrics
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from openaerialai.adaptation import gpu_matches
from openaerialai.tracks.common import resident, restore, trainable
from openaerialai.tracks.prepare import digest
from openaerialai.tracks.spectral import HLS

from .data import PRIVATE, floods, unpack
from .paired import Paired, dense_loss

# The original CPU manifest remains valid. Only GPU scratch paths changed.
ORIGINAL_FSP_SOURCE = "e71c5775b84504735d8264f08187f557ea1d424177ddc01ffdf8fdfe08b14837"
SEEDS = (137, 2026)
PLAN = {
    "fusion": (42, "gated"),
    **{
        f"spatial-{seed}-{mode}": (seed, mode)
        for seed in SEEDS
        for mode in ("native", "normalized")
    },
}
CONDITIONS = ("paired", "obscured", "no_sar", "no_optical")
PARTS = ("train", "validation", "test")


def checkpoint(root, seed):
    return (
        root
        / "champions-v1/runs/champions01"
        / f"spatial_ms6-champions-{seed}"
        / "prithvi_300-full/best.safetensors"
    )


def spatial(root, labels, seed, end):
    net, width = encoder(root, "prithvi_300", end)
    tune(net, "full")
    model = nn.Sequential(net, head(width, len(labels), False)).eval()
    restore(model, load_file(str(checkpoint(root, seed))))
    if tuple(net.indices) != tuple(HLS):
        raise ValueError("Different band order")
    return model


def statistics(x):
    if x.ndim != 4 or x.shape[1] != 13:
        raise ValueError("Expected 13 prepared bands")
    # Pixel moments across training images only, in the native Prithvi order.
    means = []
    squares = []
    for b in x.split(32):
        a = b[:, HLS].double()
        means.append(a.mean((2, 3)))
        squares.append(a.square().mean((2, 3)))
    mean = torch.cat(means).mean(0)
    std = (torch.cat(squares).mean(0) - mean.square()).sqrt()
    if not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError("Invalid training statistics")
    return {"mean": mean.tolist(), "std": std.tolist(), "indices": list(HLS)}


def normalize(model, stats):
    for key in ("mean", "std"):
        buffer = getattr(model[0], key)
        buffer.copy_(buffer.new_tensor(stats[key]).view_as(buffer))


def prepare(root, local, end, source):
    if torch.cuda.is_available():
        raise RuntimeError("Select CPU")
    bank = root / "fsp-v1/data"
    bank.mkdir(parents=True, exist_ok=True)
    receipts = unpack(bank)
    for kind in ("gated", "optical", "sar"):
        Paired(kind).load_state_dict(load_file(str(bank / f"{kind}.safetensors")))
    base = root / "champions-v1"
    ch = load(base / "data/ready.json")
    if (
        digest(base / "data/spatial_ms6.safetensors")
        != ch["panels"]["spatial_ms6"]["sha"]
    ):
        raise ValueError("Modified spatial labels")
    data, labels = dataset(root, local / "spectral", ch["inputs"], "spatial_ms", end)
    if list(labels) != ch["panels"]["spatial_ms6"]["labels"]:
        raise ValueError("Different spatial labels")
    ready = {
        "source": source,
        "labels": list(labels),
        "inputs": ch["inputs"],
        "stats": statistics(data["train"][0]),
        "parents": {},
    }
    for part in ("validation", "test"):
        if not torch.equal(
            data[part][1].long(),
            load_file(str(base / "data/spatial_ms6.safetensors"))[part].long(),
        ):
            raise ValueError("Spatial label mismatch")
    del data
    for seed in SEEDS:
        check(end)
        p = checkpoint(root, seed)
        sha = digest(p)
        if load(p.parent / "fit.json")["sha"] != sha:
            raise ValueError("Changed spatial checkpoint")
        ready["parents"][str(seed)] = sha
        model = spatial(root, labels, seed, end)
        del model
        gc.collect()
    ready["fusion"] = floods(bank, local, end, receipts)
    write(bank / "ready.json", ready)
    print("Ready for Fusion and Spatial", flush=True)


def transform(x, condition):
    if condition == "paired":
        return x
    out = x.clone()
    if condition == "obscured":
        h, w = x.shape[-2:]
        out[:, 2:, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 0
    elif condition == "no_optical":
        out[:, 2:] = 0
    elif condition == "no_sar":
        out[:, :2] = 0
    else:
        raise ValueError(condition)
    return out


def augment(x, y, fusion):
    if torch.rand(()) < 0.5:
        x = x.flip(-1)
        if fusion:
            y = y.flip(-1)
    if fusion:
        x = x.clone()
        draws = torch.rand(len(x))
        for j, mode in enumerate(CONDITIONS[1:]):
            ids = torch.where((draws >= j * 0.15) & (draws < (j + 1) * 0.15))[0]
            if len(ids):
                x[ids] = transform(x[ids], mode)
    elif torch.rand(()) < 0.25:
        x = reduce_detail(x)
    return x, y


def reduce_detail(x):
    return F.interpolate(
        F.avg_pool2d(x.float(), 2),
        size=x.shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).to(x.dtype)


@torch.no_grad()
def evaluate(model, pair, labels, fusion, auto, end, condition):
    x, y = pair
    if not fusion:
        p = (
            auto.predict(
                "inference", model, x if condition == "native" else reduce_detail(x)
            )
            .float()
            .softmax(1)
            .cpu()
        )
        t = y.long().cpu()
        report = score(p, t, labels)
        pred = p.argmax(1)
        report["recall"] = {
            k: float((pred[t == i] == i).float().mean())
            for i, k in enumerate(labels)
            if (t == i).any()
        }
        return {"metrics": report, "quality": (pred == t).int().tolist()}
    cm = torch.zeros(2, 2, dtype=torch.long, device=x.device)
    quality = []
    for i in range(0, len(x), 4):
        check(end)
        t = y[i : i + 4]
        p = model(transform(x[i : i + 4], condition).float()).argmax(1)
        cm += confusion(p, t, 2)
        valid = t != 255
        union = (((p == 1) | (t == 1)) & valid).sum((1, 2))
        hits = ((p == 1) & (t == 1)).sum((1, 2))
        quality.extend(
            [
                float(a / b) if b else (1.0 if n else None)
                for a, b, n in zip(
                    hits.tolist(),
                    union.tolist(),
                    valid.sum((1, 2)).tolist(),
                    strict=True,
                )
            ]
        )
    return {"metrics": metrics(cm, ["negative", "positive"]), "quality": quality}


def compare(a, b):
    old, new = a["metrics"], b["metrics"]
    key = "recall" if "recall" in old else "iou"
    classes = [
        k
        for k, v in old[key].items()
        if v is not None and (new[key].get(k) is None or new[key][k] < v)
    ]
    pairs = list(zip(a["quality"], b["quality"], strict=True))
    if any((u is None) != (v is None) for u, v in pairs):
        raise ValueError("Changed coverage")
    lost = sum(u > v for u, v in pairs if u is not None)
    return {
        "worse": lost,
        "better": sum(u < v for u, v in pairs if u is not None),
        "unsupported": sum(u is None for u, v in pairs),
        "total": len(pairs),
        "regressions": classes,
        "review": bool(lost or classes or any(u is None for u, v in pairs)),
    }


def snapshot(model, path):
    tmp = path.with_suffix(".tmp")
    save_file(trainable(model), str(tmp))
    tmp.replace(path)
    return digest(path)


def flood_data(bank, ready, end):
    result = {}
    for part, files in ready["fusion"].items():
        chunks = []
        for name, sha in files:
            check(end)
            if digest(bank / name) != sha:
                raise ValueError("Bad fusion tensor")
            chunks.append(load_file(str(bank / name)))
        result[part] = tuple(
            torch.cat([d[k] for d in chunks]).cuda() for k in ("x", "y")
        )
        a, b = result[part]
        keep = (b != 255).flatten(1).any(1)
        if not keep.any() or not (b == 1).any():
            raise ValueError("No labeled water pixels for " + part)
        if part == "train":
            print("Excluded unlabeled training frames", int((~keep).sum()), flush=True)
            a, b = a[keep], b[keep]
        result[part] = a, b.long()
    return result


def fit(model, data, labels, auto, folder, end, seed, mode):
    fusion = mode == "gated"
    x, y = data["train"]
    dense = fusion
    cfg = {
        "task": mode,
        "epochs": 6 if fusion else 3,
        "batch": 4 if fusion else 32,
        "seed": seed,
    }
    loss = dense_loss if fusion else lambda z, t: F.cross_entropy(z, t.long())
    meta = folder / "fit.json"
    best = folder / "best.safetensors"
    resume = folder / "resume.pt"
    if not meta.exists():
        auto.select("train", model, x, cfg["batch"], loss, y, dense)
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=0.00012 if fusion else 0.000003,
            foreach=False,
        )
        epoch = (
            torch.load(resume, map_location="cpu", weights_only=True)["epoch"]
            if resume.exists()
            else 0
        )

        def backward(ids):
            a, b = augment(x[ids], y[ids], fusion)
            return auto.backward(
                model, a, b, torch.arange(len(ids), device=x.device), loss, dense
            )

        def validate():
            nonlocal epoch
            values = {}
            for c in CONDITIONS if fusion else ("native", "half"):
                report = evaluate(
                    model, data["validation"], labels, fusion, auto, end, c
                )["metrics"]
                values[c] = report["iou"]["positive"] if fusion else report["accuracy"]
            epoch += 1
            path = folder / f"epoch-{epoch:02d}.safetensors"
            write(
                path.with_suffix(".json"),
                {"sha": snapshot(model, path), "validation": values},
            )
            print(mode, seed, epoch, values, flush=True)
            return 0.5 * min(values.values()) + 0.5 * sum(values.values()) / len(values)

        result = train(
            model,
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
                "sha": snapshot(model, best),
                "config": cfg,
                "batches": auto.report,
            },
        )
    info = load(meta)
    if info["config"] != cfg or info["sha"] != digest(best):
        raise ValueError("Changed model or settings")
    restore(model, load_file(str(best)))
    resume.unlink(missing_ok=True)
    return info


def evaluate_saved(folder, tag, net, data, labels, fusion, auto, end):
    results = {}
    for cond in CONDITIONS if fusion else ("native", "half"):
        if (tag, cond) in (("sar", "no_sar"), ("optical", "no_optical")):
            continue
        check(end)
        dst = folder / f"{tag}-{cond}.json"
        if not dst.exists():
            write(dst, evaluate(net, data["test"], labels, fusion, auto, end, cond))
        results[cond] = load(dst)
    return results


def stage(name, folder, root, local, bank, ready, end):
    seed, mode = PLAN[name]
    fusion = mode == "gated"
    torch.manual_seed(seed)
    labels = ready["labels"]
    auto = AutoBatch(
        bank.parent / "batch-cache" / ready["source"], name, mode, "continue", end
    )
    controls = {}
    if fusion:
        data = flood_data(bank, ready, end)
        for kind in ("sar", "optical", "gated"):
            model = Paired(kind).eval()
            path = bank / (kind + ".safetensors")
            if digest(path) != PRIVATE[path.name]:
                raise ValueError("Changed private weight")
            model.load_state_dict(load_file(str(path)))
            model.cuda()
            controls[kind] = evaluate_saved(
                folder, kind, model, data, labels, True, auto, end
            )
    else:
        if digest(checkpoint(root, seed)) != ready["parents"][str(seed)]:
            raise ValueError("Changed spatial weights")
        data, actual = dataset(
            root, local / name / "spectral", ready["inputs"], "spatial_ms", end
        )
        if list(actual) != labels:
            raise ValueError("Changed classes")
        data = resident(data)
        model = spatial(root, labels, seed, end).cuda()
        auto.select("inference", model, data["train"][0], 128)
        controls["parent"] = evaluate_saved(
            folder, "parent", model, data, labels, False, auto, end
        )
        if mode == "normalized":
            normalize(model, ready["stats"])
    torch.manual_seed(seed)
    info = fit(model, data, labels, auto, folder, end, seed, mode)
    candidate = evaluate_saved(
        folder, "candidate", model, data, labels, fusion, auto, end
    )
    return {
        "fit": info,
        "test": candidate,
        "controls": controls,
        "normalization": ready["stats"] if mode == "normalized" else None,
        "audit": {
            k: {cond: compare(old, candidate[cond]) for cond, old in panel.items()}
            for k, panel in controls.items()
        },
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
    print("Fusion and Spatial complete. Keep all outputs private.", flush=True)


def run(job, root, local, deadline, source, run_id="fsp", rate=0.0):
    if job == "prepare":
        try:
            return prepare(root, local, deadline, source)
        except Pause:
            print(
                "Preparation paused. Run CPU again to reuse completed chunks.",
                flush=True,
            )
            return
    if job != "fsp" or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id):
        raise ValueError("Invalid run")
    if torch.cuda.device_count() != 1 or not any(
        gpu_matches(k, torch.cuda.get_device_name(0)) for k in ("L4", "A100")
    ):
        raise RuntimeError("Select one L4 or A100")
    base = root / "fsp-v1"
    path = base / "data/ready.json"
    ready = load(path)
    if ready["source"] not in (source, ORIGINAL_FSP_SOURCE):
        raise ValueError("Use matching Fusion and Spatial CPU preparation")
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

    try:
        execute(
            out,
            deadline,
            lambda name, folder: stage(
                name, folder, root, local, path.parent, ready, deadline
            ),
        )
    except Pause:
        print("Paused. Keep the same RUN_ID", run_id, flush=True)
