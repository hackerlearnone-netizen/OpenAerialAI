"""Smart throughput probes. Only physical chunk sizes depend on the accelerator."""

import gc
import json
from hashlib import sha256
from statistics import median
from time import monotonic

import torch
from hl.checkpoint import check
from hl.data import load, write

from openaerialai.tracks.common import autocast


def effective_batch(dense, frozen):
    return 32 if dense else 512 if frozen else 128


def retry_oom(size, work, shrink):
    while True:
        try:
            return work(size)
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
        # Release the exception traceback before reclaiming CUDA blocks.
        size = max(1, size // 2)
        shrink(size)
        gc.collect()
        torch.cuda.empty_cache()


def backward_group(model, x, y, ids, size, loss, dense, deadline):
    """Accumulate a single optimizer update, including a short final group."""

    def forward(part):
        check(deadline)
        with autocast(x):
            return model(x[part]).float()

    chunks = ids.split(size)
    if dense and len(chunks) > 1:
        # Dice couples samples. Get dL/dlogits on the entire group before
        # replaying deterministic eval-mode chunks with gradients enabled.
        with torch.no_grad():
            logits = torch.cat([forward(part) for part in chunks])
        value = loss(logits.requires_grad_(), y[ids])
        (grad,) = torch.autograd.grad(value, logits)
        for part, g in zip(chunks, grad.split(size), strict=True):
            forward(part).backward(g)
        return value.detach()
    total = x.new_zeros((), dtype=torch.float32)
    for part in chunks:
        value = loss(forward(part), y[part]) * (len(part) / len(ids))
        value.backward()
        total.add_(value.detach())
    return total


def unsupported_plan(exc):
    return any(
        s in str(exc)
        for s in (
            "CUDNN_STATUS_NOT_SUPPORTED",
            "GET was unable to find an engine",
            "FIND was unable to find an engine",
        )
    )


def benchmark(candidates, run, measure, deadline, trace=None):
    records = []
    for size in candidates:
        check(deadline)
        if trace:
            trace(size)
        try:
            run(size)
            rates = []
            peak = 0
            for _ in range(3):
                check(deadline)
                seconds, used, limit = measure(lambda: run(size))
                peak = max(peak, used)
                rates.append(size / max(seconds, 1e-9))
            ok = peak <= limit
            records.append(dict(size=size, images_s=median(rates), peak=peak, limit=limit, safe=ok))
            if not ok:
                break
        except torch.cuda.OutOfMemoryError:
            records.append(dict(size=size, oom=True, safe=False))
            break
        except RuntimeError as exc:
            # An unsupported larger convolution plan does not invalidate an
            # already measured smaller batch. Never hide arbitrary CUDA faults.
            if not trace or not unsupported_plan(exc) or not any(r["safe"] for r in records):
                raise
            print("Unsupported convolution batch", size, str(exc), flush=True)
            records.append(dict(size=size, error=str(exc), safe=False))
            break
    return records


class AutoBatch:
    def __init__(self, cache, key, task, method, deadline):
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.context = dict(
            model=key,
            task=task,
            method=method,
            gpu=torch.cuda.get_device_name(),
            memory=torch.cuda.get_device_properties(0).total_memory,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
        )
        self.deadline = deadline
        self.report = {}
        self.paths = {}

    def select(self, phase, model, x, maximum, loss=None, y=None, dense=False):
        training = loss is not None
        trace = None
        if self.context["model"] == "convnext_t":

            def trace(size):
                print("convnext_t", phase, "probe batch", size, flush=True)

        signature = dict(
            self.context, phase=phase, shape=list(x.shape), dtype=str(x.dtype), maximum=maximum
        )
        path = self.cache / (
            sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest() + ".json"
        )
        self.paths[phase] = path
        if path.exists():
            record = load(path)
            if record["context"] != signature or not 1 <= record["size"] <= maximum:
                raise ValueError("Invalid automatic batch cache")
            self.report[phase] = record
            print(phase, "cached batch", record["size"], flush=True)
            return
        cap = min(maximum, len(x))
        sizes = [min(cap, 2 if trace else 4 if dense else 16)]
        while sizes[-1] < cap:
            sizes.append(min(cap, 2 * sizes[-1]))
        # Leave room for Adam's two FP32 moments plus temporary allocations.
        reserve = (
            2 * sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
            if training
            else 0
        )

        def run(n):
            model.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training), autocast(x):
                z = model(x[:n]).float()
                if training:
                    value = loss(z, y[:n])
            if training:
                value.backward()

        def measure(fn):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = monotonic()
            fn()
            torch.cuda.synchronize()
            seconds = monotonic() - start
            free, total = torch.cuda.mem_get_info()
            limit = min(total, free + torch.cuda.memory_reserved()) - int(total * 0.12) - reserve
            return seconds, torch.cuda.max_memory_allocated(), limit

        with torch.random.fork_rng(devices=[0]):
            try:
                records = benchmark(sizes, run, measure, self.deadline, trace)
                while not any(r["safe"] for r in records) and sizes[0] > 1:
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    sizes = [sizes[0] // 2]
                    records.extend(benchmark(sizes, run, measure, self.deadline, trace))
            finally:
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
        valid = [r for r in records if r["safe"]]
        if not valid:
            raise RuntimeError("Insufficient CUDA memory with Smart safety margin at batch 1.")
        chosen = max(valid, key=lambda r: r["images_s"])
        self.report[phase] = dict(context=signature, size=chosen["size"], measurements=records)
        write(path, self.report[phase])
        print(phase, "batch", chosen["size"], round(chosen["images_s"], 1), "images/s", flush=True)

    def execute(self, phase, model, work):
        record = self.report[phase]

        def shrink(size):
            model.zero_grad(set_to_none=True)
            record["size"] = size
            record["fallbacks"] = record.get("fallbacks", 0) + 1
            write(self.paths[phase], record)
            print("Retrying", phase, "at batch", size, flush=True)

        return retry_oom(record["size"], work, shrink)

    @torch.no_grad()
    def predict(self, phase, model, x):
        results = []
        start = 0
        with autocast(x):
            while start < len(x):
                check(self.deadline)
                z = self.execute(phase, model, lambda size: model(x[start : start + size]).float())
                results.append(z)
                start += len(z)
        return torch.cat(results)

    def backward(self, model, x, y, ids, loss, dense):
        def work(size):
            return backward_group(model, x, y, ids, size, loss, dense, self.deadline)

        return self.execute("train", model, work)
