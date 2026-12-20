"""Bounded RGB adaptation experiments. No network access or automatic retries."""
import gc
import json
from hashlib import sha256
from math import isfinite
import re
from time import monotonic

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from ..environment_gpu import _deadline_guard, _write_json_atomic
from ..environment_runtime import require_terra_runtime
from ..landcover_data import LABELS, SEED
from ..landcover_suite import GRID, EXPERTS, _metrics, _paired
from .cache import local_cache, HASHES
from . import gpu_matches
from .models import FAMILY, METHODS, Classifier, registry

# Every stage starts from the same original base. The family limit counts models, not methods.
PLANS = {
    "dino": ("dino",),
    "duo": ("dino", "mobile"),
    "all": ("dino", "mobile", "terra"),
    "mobile": ("mobile",),
    "terra": ("terra",),
}
BATCH = 64
LR = {"frozen": 0., "lora": 0.0005, "partial": 0.00003, "full": 0.00001}
EPOCHS = {"frozen": 32, "lora": 12, "partial": 12, "full": 12}


def schedule(plan, include_full):
    methods = METHODS if include_full else METHODS[:-1]
    return [(key, m) for key in PLANS[plan] for m in methods]


def _batched(model, x, deadline, amp):
    outputs = []
    with torch.no_grad():
        for batch in x.split(BATCH):
            _deadline_guard(deadline)
            with torch.autocast(batch.device.type, dtype=torch.bfloat16, enabled=amp):
                outputs.append(model(batch).float())
    return torch.cat(outputs)


def _optimizer(model, method):
    groups = [{"params": model.head.parameters(), "lr": 0.003}]
    if method != "frozen":
        groups.append({"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": LR[method]})
    return torch.optim.AdamW(groups, weight_decay=0.01)


def _fit(model, method, data, deadline, amp):
    x, y = data["train"]
    vx, vy = data["validation"]
    if method == "frozen":
        encode = lambda b: model.expert.feature_fn(model.encoder, b)
        x = _batched(encode, x, deadline, amp)
        vx = _batched(encode, vx, deadline, amp)
        predict = model.head
    else:
        predict = model
    opt = _optimizer(model, method)
    gen = torch.Generator().manual_seed(SEED)
    best, history = float("inf"), []
    for epoch in range(1, EPOCHS[method]+1):
        order = torch.randperm(len(y), generator=gen).to(x.device)
        losses = []
        for ids in order.split(BATCH):
            _deadline_guard(deadline)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
                logits = predict(x[ids])
                loss = F.cross_entropy(logits.float(), y[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if not losses and epoch == 1 and method != "frozen":
                if not any(p.grad is not None and p.grad.abs().max() > 0 for p in model.encoder.parameters()):
                    raise RuntimeError("No gradient reached the selected backbone weights.")
            opt.step()
            losses.append(loss.detach()*len(ids))
        val = float(F.cross_entropy(_batched(predict, vx, deadline, amp), vy))
        if not isfinite(val):
            raise ArithmeticError("Invalid validation loss.")
        history.append(dict(epoch=epoch, train_nll=float(sum(losses)/len(y)), validation_nll=val))
        if val < best:
            best, chosen, state = val, epoch, model.tuned_state()
        print(model.expert.name, method, epoch, "validation NLL", round(val, 4), flush=True)
    model.restore(state)
    cx, cy = data["calibration"]
    logits = _batched(model, cx, deadline, amp).cpu()
    cy = cy.cpu()
    nll = {t: float(F.cross_entropy(logits/t, cy)) for t in GRID}
    temperature = min(GRID, key=lambda t: (nll[t], abs(t-1)))
    return state, dict(selected_epoch=chosen, validation_nll=best, history=history,
                       temperature=temperature, calibration_nll=nll[temperature])


def _digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def _trial(expert, method, folder, cache, data, device, deadline, amp, runtime):
    start = monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint, log = folder/"best.safetensors", folder/"report.json"
    key = expert.name
    identity = dict(protocol="rgb-adaptation-1", family=FAMILY, expert=key, method=method,
                    seed=SEED, labels=list(LABELS), split_hashes=HASHES, bf16=amp,
                    backbone_sha256=EXPERTS[key].cfg.MODEL_SHA256, runtime=runtime,
                    batch=BATCH, max_epochs=EPOCHS[method], encoder_lr=LR[method])
    if log.exists():
        report = json.loads(log.read_text(encoding="utf-8"))
        if report["identity"] != identity or report["sha256"] != _digest(checkpoint):
            raise ValueError("Completed trial identity changed. Use a fresh experiment ID.")
        print("Verified completed trial", key, method, flush=True)
        return report
    encoder = expert.loader(cache/key, device, deadline)
    torch.manual_seed(SEED)
    model = Classifier(expert, encoder, method, len(LABELS))
    # Adapter initialization consumes RNG. Use the same fresh head across all four arms.
    torch.manual_seed(SEED)
    model.head.reset_parameters()
    model.to(device)
    state, info = _fit(model, method, data, deadline, amp)
    temp = folder/"pending.safetensors"
    save_file(state, str(temp))
    temp.replace(checkpoint)
    model.restore(load_file(str(checkpoint)))
    x, y = data["test"]
    p = (_batched(model, x, deadline, amp).cpu()/info["temperature"]).softmax(1)
    report = dict(identity=identity, sha256=_digest(checkpoint), **info,
                  targets=model.targets, trainable_encoder=sum(p.numel() for p in encoder.parameters() if p.requires_grad),
                  trainable_head=sum(p.numel() for p in model.head.parameters()),
                  test=_metrics(p, y.cpu(), torch), elapsed_seconds=monotonic()-start)
    _write_json_atomic(log, report)
    print(key, method, "test accuracy", report["test"]["accuracy"], flush=True)
    return report

def _route(families, experts, reports, output, cache, data, device, deadline, amp):
    models, choices = {}, {}
    for expert in experts:
        key = expert.name
        # Test metrics are deliberately excluded from model and policy selection.
        best = min(reports[key].values(), key=lambda r: r["validation_nll"])
        method = best["identity"]["method"]
        choices[key] = method
        model = Classifier(expert, expert.loader(cache/key, device, deadline), method, len(LABELS)).to(device)
        model.restore(load_file(str(output/key/method/"best.safetensors")))
        models[key] = model, best["temperature"]

    def predict(expert, x):
        model, temperature = models[expert.name]
        return (_batched(model, x, deadline, amp)/temperature).softmax(1)

    a = experts[0]
    px, py = data["policy"]
    first = predict(a, px)
    candidates = []
    for b in experts[1:]:
        pair = (first + predict(b, px))/2
        for t in (0., 0.5, 0.65, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99):
            mask = first.max(1).values < t
            p = torch.where(mask[:, None], pair, first)
            hits = int((p.argmax(1) == py).sum())
            candidates.append((hits, -int(mask.sum()), b.name, t))
    hits, _, second, threshold = max(candidates)
    b = families.select(FAMILY, [second])[0]
    x, y = data["test"]
    run = {
        "primary": lambda: predict(a, x),
        "pair": lambda: (predict(a, x) + predict(b, x))/2,
        "cascade": lambda: families.cascade(FAMILY, a.name, b.name, x, predict, threshold)[0],
    }
    elapsed, scores = {name: [] for name in run}, {}
    for step in range(6):
        keys = list(run)
        offset = step % len(keys)
        for name in keys[offset:] + keys[:offset]:
            torch.cuda.synchronize(device)
            started = monotonic()
            result = run[name]()
            torch.cuda.synchronize(device)
            duration = monotonic()-started
            if step:
                elapsed[name].append(duration)
            else:
                scores[name] = result.cpu()
    from statistics import median
    rows = {name: dict(**_metrics(p, y.cpu(), torch), seconds=elapsed[name],
                       median_seconds=median(elapsed[name]), vs_primary=_paired(p, scores["primary"], y.cpu()))
            for name, p in scores.items()}
    return dict(selected_methods=choices, primary=a.name, secondary=b.name, threshold=threshold,
                policy_correct=hits, secondary_calls=int((scores["primary"].max(1).values < threshold).sum()),
                methods=rows)


def train(root, scratch, approval, plan, include_full, run_id, deadline, expected_gpu):
    if plan not in PLANS or type(include_full) is not bool or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", run_id):
        raise ValueError("Invalid training plan or run ID.")
    if approval != plan + ("+full" if include_full else ""):
        raise PermissionError("Confirm the exact set of methods.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected a single supported GPU.")
    gpu = torch.cuda.get_device_name(0)
    if not gpu_matches(expected_gpu, gpu):
        raise RuntimeError(f"Expected {expected_gpu}, received {gpu}.")
    device = torch.device("cuda:0")
    amp = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    runtime = dict(**require_terra_runtime(), gpu=gpu, torch=str(torch.__version__))
    families = registry()
    experts = families.select(FAMILY, PLANS[plan])
    data = local_cache(root/"cache", scratch, experts, deadline)
    data = {n: (x.to(device), y.to(device)) for n, (x, y) in data.items()}
    output = root/"runs"/run_id
    output.mkdir(parents=True, exist_ok=True)
    reports = {e.name: {} for e in experts}
    selected = {e.name: e for e in experts}
    tag = plan + ("-full" if include_full else "")
    for key, method in schedule(plan, include_full):
        _deadline_guard(deadline)
        reports[key][method] = _trial(selected[key], method, output/key/method,
                                      scratch, data, device, deadline, amp, runtime)
        gc.collect()
        torch.cuda.empty_cache()
    summary = dict(reports=reports)
    if len(experts) > 1:
        summary["routing"] = _route(families, experts, reports, output, scratch, data, device, deadline, amp)
    _write_json_atomic(output/f"summary-{tag}.json", summary)
    print("Completed. Private artifacts and aggregate report:", output, flush=True)
