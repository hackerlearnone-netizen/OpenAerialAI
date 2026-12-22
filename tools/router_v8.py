"""Guarded BreizhCrops routing. Fit from private cached probabilities or run a V6 request."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import router_v7 as v7
    from .evaluate_router_v6 import metrics
else:
    import router_v7 as v7
    from evaluate_router_v6 import metrics


def execute(policy, refs, get, n):
    trace = [[] for _ in range(n)]
    p, _ = v7.cascade(refs["multi"], get, np.arange(n), policy["stop"], trace)
    alpha = np.where(p.max(1) < 0.75, policy["blend"], 0.0)
    ids = np.flatnonzero(alpha)
    if len(ids):
        q, _ = v7.cascade(refs["breizh"][:1], get, ids, 0, trace)
        p[ids] += alpha[ids, None] * (q - p[ids])
    p *= policy["scale"]
    return v7.checked(p / p.sum(1, keepdims=True), n), alpha, trace


def parcels(x, policy, predict):
    refs, hashes = v7.pool()
    if (
        policy["version"] != 8
        or policy["hashes"] != hashes
        or policy["first"] != "multi"
    ):
        raise ValueError("Incompatible V8 policy")
    x = np.asarray(x, dtype=np.float32)
    v7.v6.route(x, v7.v6.PROTOCOLS["multi"][2], "BreizhCrops")

    def get(name, rows):
        return predict(
            name, v7.v6.derive_ndvi(x[rows]) if name in refs["breizh"] else x[rows]
        )

    return execute(policy, refs, get, len(x))


def run(streams, policy, predict, workers=1):
    return v7.run(streams, policy, predict, workers, parcel_fn=parcels, version="v8")


def report(p, y, alpha, trace):
    correct = p.argmax(1) == y
    return {
        "all_rows": metrics(p, y, np.ones(len(y), bool)),
        "accepted": metrics(p, y, p.max(1) >= 0.75),
        "calls": float(np.mean(list(map(len, trace)))),
        "fused": int((alpha > 0).sum()),
        "recall": {k: float(correct[y == i].mean()) for i, k in enumerate(v7.LABELS)},
    }


def fit(pred, y):
    refs, hashes = v7.pool()
    a, b = np.split(np.random.default_rng(42).permutation(len(y)), [len(y) // 2])
    counts = np.bincount(y[a], minlength=7)
    if counts.min() == 0 or np.bincount(y[b], minlength=7).min() == 0:
        raise ValueError("Missing validation class")
    best = -np.inf
    for stop in (0.75, 0.0, 0.60, 0.90):
        for blend in (0.0, 0.15, 0.35):
            for power in (0.0, 0.25, 0.5, 0.75, 1.0):
                policy = {
                    "version": 8,
                    "first": "multi",
                    "hashes": hashes,
                    "accept": 0.75,
                    "stop": stop,
                    "blend": blend,
                    "scale": (counts.max() / counts) ** power,
                }
                p, alpha, trace = execute(
                    policy, refs, lambda k, i: pred[k][b[i]], len(b)
                )
                r = report(p, y[b], alpha, trace)
                recall = np.array(list(r["recall"].values()))
                if best == -np.inf:
                    floor = recall - 0.02
                score = r["all_rows"]["macro_f1"] - v7.CALL_COST * r["calls"]
                if score > best and (recall >= floor).all():
                    best = score
                    winner = dict(policy, scale=policy["scale"].tolist())
    return winner


def prepare(cache, bank, archive, original, bundle):
    if __package__:
        from .evaluate_router_v6 import parcels as read_split
    else:
        from evaluate_router_v6 import parcels as read_split
    cache.mkdir(parents=True, exist_ok=True)
    predict = v7.v6.cpu_predictor(bundle, 256)
    refs, hashes = v7.pool()
    for part in ("validation", "test"):
        path = cache / (part + ".npz")
        x, y, _ = read_split(bank, archive, original, part)
        scores = {}
        for task, names in refs.items():
            data = x if task == "multi" else v7.v6.derive_ndvi(x)
            for ref in names:
                scores[ref] = predict(ref, data)
        np.savez(path, y=y, hashes=json.dumps(hashes), **scores)


def evaluate(cache):
    def read(part):
        with np.load(cache / (part + ".npz"), allow_pickle=False) as f:
            if "hashes" in f and json.loads(str(f["hashes"])) != v7.pool()[1]:
                raise ValueError("Changed expert pool")
            return {k: f[k] for k in v7.pool()[1]}, f["y"]

    pred, y = read("validation")
    policy = fit(pred, y)
    path = cache / "v8-private.json"
    path.write_text(json.dumps(policy, allow_nan=False))
    pred, y = read("test")
    result = {}
    for key, cfg in [
        ("v6", {"stop": 0.75, "blend": 0.0, "scale": 1.0}),
        ("v8", policy),
    ]:
        p, alpha, trace = execute(cfg, v7.pool()[0], lambda k, i: pred[k][i], len(y))
        result[key] = report(p, y, alpha, trace)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument(
        "--prepare", type=Path, nargs=3, metavar=("MULTI", "ARCHIVE", "ORIGINAL")
    )
    args = parser.parse_args()
    if args.prepare:
        if not args.cache or not args.bundle:
            parser.error("Preparation requires --bundle and --cache")
        prepare(args.cache, *args.prepare, args.bundle)
    if args.cache:
        result = evaluate(args.cache)
    else:
        streams = v7.v6.read(args.request)["streams"]
        for item in streams:
            item["x"] = np.load(args.request.parent / item["path"], allow_pickle=False)
        result = run(streams, v7.v6.read(args.policy), v7.v6.cpu_predictor(args.bundle))
    print(json.dumps(result, indent=2, allow_nan=False))
