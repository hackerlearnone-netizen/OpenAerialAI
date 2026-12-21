"""One encoder, one task, one optimizer schedule. No test input during fitting."""

from time import monotonic

import torch
from hl.checkpoint import check, predict, train
from hl.data import load, write
from hl.seg import confusion, metrics, segment_loss
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from openaerialai.tracks.common import autocast, restore, trainable
from openaerialai.tracks.prepare import digest
from openaerialai_studies.public import classification

from .batching import effective_batch
from .models import FP32Linear, MASKS, Patches, head, tune


def score(p, y, labels):
    confidence, pred = p.max(1)
    error = confidence - (pred == y).float()
    bins = (confidence * 15).long().clamp_max(14)
    ece = torch.zeros(15).scatter_add_(0, bins, error).abs().sum() / len(y)
    return dict(classification(p, y, labels), ece15=float(ece))


@torch.no_grad()
def convnext_probe(model, x, folder, deadline):
    from hl.checkpoint import check

    sample = x[:2]
    info = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        shape=list(sample.shape),
    )
    print("convnext_t GPU check", info, flush=True)
    check(deadline)
    print("convnext_t forward fp32 (BF16 disabled)", flush=True)
    with torch.autocast("cuda", enabled=False):
        logits = model(sample)
    torch.cuda.synchronize()
    if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
        raise FloatingPointError("Invalid convnext_t FP32 logits")
    info["fp32"] = dict(dtype=str(logits.dtype), shape=list(logits.shape))
    write(folder / "cuda_probe.json", info)
    print("convnext_t FP32 check passed", flush=True)


def fit(net, width, data, task, labels, method, seed, folder, deadline, rate, *, auto=None):
    x, y = data["train"]
    device = x.device
    dense = task in MASKS
    multi = task == "benv2"
    batch = 8 if dense else 16
    if dense:
        net = Patches(net, task)
    torch.manual_seed(seed)
    tune(net, method)
    fp32 = getattr(net, "key", None) == "convnext_t"
    linear = (FP32Linear(width, len(labels)) if fp32 else head(width, len(labels), dense)).to(device)
    model = nn.Sequential(net, linear).eval()
    frozen = method == "frozen"
    config = dict(
        seed=seed,
        method=method,
        batch=128 if frozen and not dense else batch,
        epochs=12 if frozen else 5,
        head_lr=0.003,
        encoder_lr={"frozen": 0, "lora": 0.0003, "full": 0.00001}[method],
    )

    if auto:
        config["batch"] = effective_batch(dense, frozen)

    def loss(z, t):
        if dense:
            return segment_loss(z, t.long())
        return (
            F.binary_cross_entropy_with_logits(z, t.float()) if multi else F.cross_entropy(z, t.long())
        )

    def infer(module, images):
        if auto:
            return auto.predict("inference", module, images)
        return predict(module, images, deadline, batch)

    trace = auto is not None and fp32 and x.is_cuda
    if trace:
        convnext_probe(model, x, folder, deadline)
    if auto:
        auto.select("inference", model, x, 128 if dense else 512)
    if x.is_cuda:
        torch.cuda.reset_peak_memory_stats()
    meta = folder / "fit.json"
    best = folder / "best.safetensors"
    if meta.exists():
        report = load(meta)
        if report["config"] != config or digest(best) != report["sha"]:
            raise ValueError("Changed fit")
        restore(model, load_file(str(best)))
    else:
        vx, vy = data["validation"]
        start = monotonic()
        if frozen:
            if trace:
                print("convnext_t extracting train", len(x), flush=True)
            x = infer(net, x)
            if trace:
                print("convnext_t extracting validation", len(vx), flush=True)
            vx = infer(net, vx)
        extraction = monotonic() - start
        forward = linear if frozen else model
        groups = [dict(params=linear.parameters(), lr=config["head_lr"])]
        if not frozen:
            groups.append(
                dict(params=[p for p in net.parameters() if p.requires_grad], lr=config["encoder_lr"])
            )
        opt = torch.optim.AdamW(groups, foreach=False if auto else None)
        if auto:
            if trace:
                print("convnext_t selecting train batch", flush=True)
            auto.select("train", forward, x, config["batch"], loss, y, dense)
            print("Samples per optimizer step", config["batch"], flush=True)
            write(folder / "batches.json", auto.report)

        def step(ids):
            with autocast(x):
                return loss(forward(x[ids]).float(), y[ids])

        def validate():
            if auto and frozen:
                return loss(auto.predict("train", forward, vx), vy)
            return loss(infer(forward, vx), vy)

        info = train(
            model,
            opt,
            folder,
            deadline,
            config=config,
            count=len(y),
            device=device,
            loss_fn=step,
            backward_step=(lambda ids: auto.backward(forward, x, y, ids, loss, dense)) if auto else None,
            validate=validate,
        )
        tmp = best.with_suffix(".tmp")
        save_file(trainable(model), str(tmp))
        tmp.replace(best)
        report = dict(info, config=config, sha=digest(best), extraction_last_attempt_s=extraction)
        if auto:
            report["training_batch"] = auto.report["train"]
        write(meta, report)
        del opt
    (folder / "resume.pt").unlink(missing_ok=True)
    peak = torch.cuda.max_memory_allocated() if x.is_cuda else None
    tx, ty = data["test"]
    # Warm up using validation, then time the complete deployed path.
    val = infer(model, data["validation"][0])
    if tx.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    logits = infer(model, tx)
    if tx.is_cuda:
        torch.cuda.synchronize()
    sec = (monotonic() - start) * 1000 / len(ty)
    test_peak = torch.cuda.max_memory_allocated() if tx.is_cuda else None
    if dense:
        result = metrics(confusion(logits.argmax(1), ty, len(labels)), labels)
    elif multi:
        from hl.transfer import multilabel

        result = multilabel(logits.sigmoid(), ty, labels)
    else:
        probs = logits.softmax(1).cpu()
        result = score(probs, ty.cpu().long(), labels)
        save_file(dict(validation=val.softmax(1).cpu(), test=probs), str(folder / "pred.safetensors"))
    check(deadline)
    return dict(
        test=result,
        fit=report,
        inference_batch=auto.report["inference"] if auto else batch,
        precision="fp32" if fp32 or not x.is_cuda else "bf16_autocast",
        params=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        seconds_per_1000=sec,
        estimated_cu_per_1000=sec * rate / 3600,
        rate=rate,
        peak_bytes_before_test_this_attempt=peak,
        test_peak_bytes=test_peak,
    )
