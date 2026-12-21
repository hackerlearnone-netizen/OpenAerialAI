"""Independent sequential queue for the three sensor families."""

import re
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from sklearn.metrics import average_precision_score, f1_score

from arena.hardware import compatible, supported
from hl.checkpoint import Pause, check, train
from hl.data import load, write
from openaerialai.tracks.prepare import digest, read
from .data import PARTS, prepare
from .models import EXPERTS, model


def inputs(folder, info, task, device, deadline):
    data = {}
    for k in PARTS:
        check(deadline)
        data[k] = read(folder, k, info["files"][k])
    novel = None
    if task == "temporal":
        seen = {x.tobytes() for k in PARTS[:2] for x in data[k][0].numpy()}
        novel = torch.tensor([x.tobytes() not in seen for x in data["test"][0].numpy()])
    # Estimate all normalization parameters on training data only.
    x = data["train"][0].float()
    dims = (0, *range(2, x.ndim))
    std, mean = torch.std_mean(x, dim=dims, keepdim=True)
    std = std.clamp_min(1e-6)
    for k, (x, y) in data.items():
        data[k] = (((x.float() - mean) / std).to(device), y.to(device))
    return data, novel, dict(mean=mean.flatten().tolist(), std=std.flatten().tolist())


def metrics(task, logits, y, novel):
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite predictions")
    if task == "thermal":
        ap = average_precision_score(y.numpy(), logits.sigmoid().numpy(), average=None)
        return dict(macro_ap=float(ap.mean()), ap=ap.tolist())
    pred = logits.argmax(1)
    correct = (pred == y).double()
    scores = dict(accuracy=float(correct.mean()), macro_f1=float(f1_score(y, pred, average="macro")))
    if novel is not None:
        scores["unseen_n"] = int(novel.sum())
        scores["unseen_accuracy"] = float(correct[novel].mean()) if novel.any() else None
    return scores


def trial(task, kind, folder, data, novel, labels, norm, deadline):
    torch.manual_seed(42)
    x, y = data["train"]
    net = model(task, kind, len(labels)).to(x.device)
    batch = 64 if task == "thermal" else 128
    config = dict(seed=42, task=task, kind=kind, epochs=12, batch=batch, lr=0.001)
    objective = F.binary_cross_entropy_with_logits if task == "thermal" else F.cross_entropy

    @torch.no_grad()
    def infer(split):
        net.eval()
        rows = []
        for part in data[split][0].split(batch):
            check(deadline)
            rows.append(net(part))
        return torch.cat(rows)

    def loss(ids):
        net.train()
        a = x[ids]
        if task != "temporal" and torch.rand(()) < 0.5:
            a = a.flip(-1)
        return objective(net(a), y[ids])

    def validation():
        value = objective(infer("validation"), data["validation"][1])
        print(task, kind, "validation loss", round(float(value), 5), flush=True)
        return value

    meta = folder / "fit.json"
    weights = folder / "best.safetensors"
    if meta.exists():
        fit = load(meta)
        if fit["config"] != config or fit["sha256"] != digest(weights):
            raise ValueError("Incompatible fit")
        net.load_state_dict(load_file(str(weights)))
    else:
        fit = train(
            net,
            torch.optim.AdamW(net.parameters(), lr=config["lr"]),
            folder,
            deadline,
            config=config,
            count=len(y),
            device=x.device,
            loss_fn=loss,
            validate=validation,
        )
        tmp = weights.with_suffix(".tmp")
        save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(tmp))
        tmp.replace(weights)
        fit.update(config=config, sha256=digest(weights), labels=labels, normalization=norm)
        write(meta, fit)
        (folder / "resume.pt").unlink(missing_ok=True)
    scores = metrics(task, infer("test").cpu(), data["test"][1].cpu(), novel)
    return dict(validation_loss=fit["score"], epoch=fit["epoch"], test=scores, sha256=fit["sha256"])


def execute(bank, out, ready, device, deadline):
    summary = {}
    total = sum(map(len, EXPERTS.values()))
    done = 0
    for task, kinds in EXPERTS.items():
        info = ready["tasks"][task]
        rows = {}
        bundle = None
        for kind in kinds:
            folder = out / task / kind
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "result.json"
            if not path.exists():
                write(
                    out / "progress.json",
                    dict(done=done, total=total, task=task, expert=kind, complete=False),
                )
                check(deadline)
                print(f"[{done + 1}/{total}] {task} {kind}", flush=True)
                if bundle is None:
                    bundle = inputs(bank / task, info, task, device, deadline)
                data, novel, norm = bundle
                result = trial(task, kind, folder, data, novel, info["labels"], norm, deadline)
                write(path, result)
                print("Completed", task, kind, result["test"], flush=True)
                del data
            rows[kind] = load(path)
            if digest(folder / "best.safetensors") != rows[kind]["sha256"]:
                raise ValueError(f"Damaged weights for {task}/{kind}")
            done += 1
        selected = min(rows, key=lambda k: rows[k]["validation_loss"])
        summary[task] = dict(selected=selected, experts=rows)
        write(out / "summary.json", summary)
        print("Selected by validation", task, selected, flush=True)
        del bundle
    write(out / "progress.json", dict(done=done, total=total, complete=True))


def run(job, root, local, deadline, source, run_id="sensors01", rate=0.0):
    base = root / "sensors-v1"
    bank = base / "data"
    if job == "prepare":
        if torch.cuda.is_available():
            raise RuntimeError("Select CPU for preparation")
        return prepare(bank, local, deadline, source)
    if (
        job != "sensors"
        or torch.cuda.device_count() != 1
        or not supported(torch.cuda.get_device_name(0))
    ):
        raise RuntimeError("Choose one L4, A100 or G4")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id):
        raise ValueError("Invalid run ID")
    ready = load(bank / "ready.json")
    original = "360f2185dbafe93633dd3ac0d3d391e0cf6ab516903064b5e3b08e20b0682faa"
    if ready["source"] not in (source, original) or set(ready["tasks"]) != set(EXPERTS):
        raise ValueError("Complete matching sensors_prepare on CPU")
    out = base / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(ready=ready, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__))
    path = out / "identity.json"
    if path.exists() and not compatible(load(path), identity):
        raise ValueError("Changed data, source or runtime. Choose another run ID.")
    write(path, identity)
    log = out / "sessions.json"
    write(log, (load(log) if log.exists() else []) + [dict(gpu=identity["gpu"], rate=rate)])
    try:
        execute(bank, out, ready, torch.device("cuda"), deadline)
    except Pause:
        print("Paused. Resume with the same ID", run_id, flush=True)
