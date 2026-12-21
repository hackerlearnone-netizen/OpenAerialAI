"""Two independent T4 workers continuing the measured Kaggle Sensors01 run."""

import gc

import torch
from hl.checkpoint import Pause, check
from hl.data import load, write
from safetensors.torch import load_file
from sensors import EXPERTS, inputs

from openaerialai.adaptation.cache import _fetch
from openaerialai.tracks.prepare import digest

from .routing import compare
from .training import fit, predict

MOCO = "906e4356da0ff06ce0388cba50dd4f310ba6abbee706c5303c129d8aead98082"
URL = "https://huggingface.co/torchgeo/resnet50_sentinel1_all_moco/resolve/78659dc90b7b27c97bd381380f8dcbb834c64359/resnet50_sentinel1_all_moco.pth"


def plan(transfer):
    lanes = [[], []]
    for i, (task, keys) in enumerate(EXPERTS.items()):
        for j, key in enumerate(keys):
            lanes[(i + j) % 2].append((task, key))
    if transfer:
        lanes[1].insert(1, ("sar", "moco"))
    return lanes


def parents(bank, old, record):
    if (
        digest(bank / "ready.json") != record["identity"]["ready"]
        or load(old / "identity.json") != record["identity"]
    ):
        raise ValueError("Attach the original Sensors01 CPU and two-T4 training outputs")
    found = {}
    for task, keys in EXPERTS.items():
        for k in keys:
            paths = list(old.glob(f"*/{task}/{k}/best.safetensors"))
            expected = record["tasks"][task]["experts"][k]
            if len(paths) != 1 or digest(paths[0]) != expected["sha256"]:
                raise ValueError(f"Missing or changed Sensors01 weights for {task}/{k}")
            m = load(paths[0].parent / "fit.json")
            if m["sha256"] != expected["sha256"] or m["epoch"] != expected["epoch"]:
                raise ValueError("Inconsistent Sensors01 fit")
            found[task, k] = paths[0].parent
    return found


def backbone(file):
    from torchvision.models import resnet50

    if digest(file) != MOCO:
        raise ValueError("Unexpected MoCo weights")
    net = resnet50()
    net.conv1 = torch.nn.Conv2d(2, 64, 7, 2, 3, bias=False)
    net.fc = torch.nn.Identity()
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return net.eval().requires_grad_(False)


def transfer_weights(out, deadline):
    path = out / "moco.pth"
    if not path.exists():
        path.with_suffix(".part").unlink(missing_ok=True)
        _fetch(URL, path, 94349125, MOCO, deadline)
    backbone(path)


def verified(folder):
    row = load(folder / "result.json")
    if (
        digest(folder / "best.safetensors") != row["sha256"]
        or digest(folder / "pred.safetensors") != row["pred_sha"]
    ):
        raise ValueError(f"Damaged output {folder}")
    return row


def worker(bank, old, out, record, lane, deadline, transfer, device):
    parent = parents(bank, old, record)
    info = load(bank / "ready.json")["tasks"]
    queue = plan(transfer)[lane]
    progress = out / f"lane{lane}.json"
    try:
        for i, (task, kind) in enumerate(queue):
            folder = out / task / kind
            if (folder / "result.json").exists():
                verified(folder)
                continue
            write(progress, dict(complete=False, done=i, total=len(queue), task=task, kind=kind))
            check(deadline)
            print("Lane", lane, i + 1, "of", len(queue), task, kind, flush=True)
            data, novel, norm = inputs(bank / task, info[task], task, device, deadline)
            if kind == "moco":
                net = backbone(out / "moco.pth").to(device)
                data = {
                    k: (normalize_features(predict(net, x, deadline, 128)), y)
                    for k, (x, y) in data.items()
                }
                del net
            fit(
                task,
                kind,
                folder,
                data,
                novel,
                info[task]["labels"],
                norm,
                MOCO if kind == "moco" else parent[task, kind],
                deadline,
            )
            verified(folder)
            del data
            gc.collect()
            torch.cuda.empty_cache()
        write(progress, dict(complete=True, done=len(queue), total=len(queue)))
    except Pause:
        print("Paused lane", lane, flush=True)


def normalize_features(x):
    return torch.nn.functional.normalize(x, dim=1)


def summarize(bank, out, record, transfer):
    from safetensors import safe_open

    info = load(bank / "ready.json")["tasks"]
    summary = {}
    weights = {}
    for task, keys in EXPERTS.items():
        if task == "sar" and transfer:
            keys = keys + ("moco",)
        rows = {}
        saved = {}
        for k in keys:
            folder = out / task / k
            row = verified(folder)
            rows[k] = row
            weights[f"{task}/{k}/best.safetensors"] = row["sha256"]
            saved[k] = load_file(str(folder / "pred.safetensors"))
        targets = {}
        seen = set()
        for split in ("train", "validation", "test"):
            path = bank / task / (split + ".safetensors")
            if digest(path) != info[task]["files"][split]:
                raise ValueError("Changed labels")
            with safe_open(str(path), framework="pt") as f:
                targets[split] = f.get_tensor("y")
                if task == "temporal":
                    seq = f.get_tensor("x").numpy()
                    if split != "test":
                        seen.update(x.tobytes() for x in seq)
                    else:
                        novel = torch.tensor([x.tobytes() not in seen for x in seq])
        router = compare(
            task, saved, targets["validation"], targets["test"], novel if task == "temporal" else None
        )
        chosen = min(rows, key=lambda k: rows[k]["validation_loss"])
        prior = record["tasks"][task]
        original = prior["experts"][prior["selected"]]["test"]

        def delta(test, original=original):
            return {
                k: test[k] - original[k]
                for k in original
                if k in ("accuracy", "macro_ap", "macro_f1", "unseen_accuracy")
            }

        summary[task] = dict(
            selected=chosen,
            experts=rows,
            router=router,
            previous=original,
            single_delta=delta(rows[chosen]["test"]),
            router_delta=delta(router["test"]),
        )
        print(
            task,
            chosen,
            "router",
            router["policy"]["order"],
            "change",
            summary[task]["router_delta"],
            flush=True,
        )
    if transfer:
        weights["moco.pth"] = MOCO
    write(out / "weights.json", weights)
    write(out / "summary.json", summary)
