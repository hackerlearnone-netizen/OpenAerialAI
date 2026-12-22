"""Learn when to consult a second compatible representation. CPU inference only."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

if __package__:
    from . import router_v6 as v6
    from .route_prepared import shortlist
else:
    import router_v6 as v6
    from route_prepared import shortlist


LABELS = ["0", "1", "2", "3", "5", "7", "8"]
FAMILIES = ("multi", "breizh")
BINS = (0.5, 0.7, 0.85, 0.95)
# One extra expert call must earn 0.25 percentage points of macro F1.
CALL_COST = 0.0025


def pool():
    catalog = v6.read(v6.RELEASE / "manifest.json")["models"]
    refs = {task: [c["reference"] for c in shortlist(task, catalog)] for task in FAMILIES}
    for task, names in refs.items():
        for name in names:
            rec = catalog[name]
            if (rec["task"], rec["source"], rec["labels"], rec["activation"]) != (
                task, "BreizhCrops", LABELS, "softmax"
            ):
                raise ValueError("Incompatible output space")
    return refs, {name: catalog[name]["sha256"] for names in refs.values() for name in names}


def checked(scores, n):
    a = np.asarray(scores, dtype=float)
    if (a.shape != (n, len(LABELS)) or not np.isfinite(a).all() or (a < 0).any()
            or (a > 1).any() or not np.allclose(a.sum(1), 1, atol=1e-5)):
        raise ValueError("Expected one probability distribution per parcel")
    return a


def buckets(a):
    # Routing features are observable before the second family runs.
    return a.argmax(1) * (len(BINS) + 1) + np.searchsorted(BINS, a.max(1), side="right")


def fit_gate(first, second, y):
    """Estimate the squared-error reduction of consulting the other family."""
    target = np.eye(len(LABELS))[y]
    groups = buckets(first)
    weights = np.zeros(len(LABELS) * (len(BINS) + 1))
    for group in np.unique(groups):
        mask = groups == group
        if mask.sum() < 40:
            continue
        delta = second[mask] - first[mask]
        residual = target[mask] - first[mask]
        # Ridge penalty shrinks the secondary contribution in sparse groups.
        alpha = np.clip((residual * delta).sum() / ((delta ** 2).sum() + 5), 0, 1)
        gain = (residual ** 2 - (residual - alpha * delta) ** 2).sum() / mask.sum()
        if gain > CALL_COST and alpha >= 0.05:
            weights[group] = alpha
    return weights


def cascade(names, get, rows, threshold, trace=None):
    scores = np.zeros((len(rows), len(LABELS)))
    active = np.arange(len(rows))
    calls = np.zeros(len(rows), dtype=int)
    for count, name in enumerate(names, 1):
        if not len(active):
            break
        batch = rows[active]
        prob = checked(get(name, batch), len(batch))
        scores[active] += (prob - scores[active]) / count
        calls[active] += 1
        if trace is not None:
            for i in batch:
                trace[i].append(name)
        active = active[scores[active].max(1) < threshold]
    return scores, calls


def execute(policy, refs, get, n):
    """Invoke models only for rows that reach them, including the optional second family."""
    primary = policy["first"]
    secondary = next(t for t in FAMILIES if t != primary)
    trace = [[] for _ in range(n)]
    a, _ = cascade(refs[primary], get, np.arange(n), policy["escalate"], trace)
    alpha = np.asarray(policy["weights"])[buckets(a)]
    rows = np.flatnonzero(alpha > 0)
    if len(rows):
        b, _ = cascade(refs[secondary], get, rows, policy["escalate"], trace)
        a[rows] += alpha[rows, None] * (b - a[rows])
    return a, alpha, trace


def macro_f1(scores, y):
    k = len(LABELS)
    matrix = np.bincount(k * y + scores.argmax(1), minlength=k*k).reshape(k, k)
    return float((2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1)).clip(min=1)).mean())


def fit(predictions, y):
    """Fit, choose and calibrate on disjoint portions of a validation region."""
    refs, hashes = pool()
    if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer) or set(y) != set(range(len(LABELS))):
        raise ValueError("Expected all seven validation classes")
    if min(np.bincount(y)) < 4:
        raise ValueError("Too few validation examples")
    arrays = {k: checked(predictions[k], len(y)) for k in hashes}
    rng = np.random.default_rng(7)
    folds = [[], [], []]
    for label in range(len(LABELS)):
        ids = rng.permutation(np.flatnonzero(y == label))
        for dst, subset in zip(folds, np.split(ids, [len(ids)//2, 3*len(ids)//4]), strict=True):
            dst.extend(subset)
    train, select, calibrate = map(np.asarray, folds)
    best = None
    trials = []
    for threshold in (0.0, 0.55, 0.65, 0.75, 0.85, 1.0):
        cached = {
            t: cascade(refs[t], lambda key, rows: arrays[key][rows], np.arange(len(y)), threshold)
            for t in FAMILIES
        }
        for first, second in (FAMILIES, FAMILIES[::-1]):
            a, ca = cached[first]
            b, cb = cached[second]
            learned = fit_gate(a[train], b[train], y[train])
            for mode, weights in (("single", np.zeros_like(learned)), ("conditional", learned),
                                  ("equal", np.full_like(learned, 0.5))):
                alpha = weights[buckets(a)]
                p = a + alpha[:, None] * (b - a)
                calls = float((ca + (alpha > 0) * cb)[select].mean())
                f1 = macro_f1(p[select], y[select])
                rank = (f1 - CALL_COST * (calls - 1), -calls)
                row = dict(first=first, mode=mode, escalate=threshold, macro_f1=f1, calls=calls)
                trials.append(row)
                if best is None or rank > best[0]:
                    best = rank, row, weights, p
    _, winner, weights, prob = best
    # Estimate a confidence cutoff without using the test set.
    cutoff = 1.01
    for threshold in np.arange(50, 101) / 100:
        keep = calibrate[prob[calibrate].max(1) >= threshold]
        if len(keep) >= 0.2 * len(calibrate) and (prob[keep].argmax(1) == y[keep]).mean() >= 0.9:
            cutoff = float(threshold)
            break
    policy = dict(schema=7, labels=LABELS, hashes=hashes, refs=refs, first=winner["first"],
                  mode=winner["mode"], escalate=winner["escalate"], weights=weights.tolist(),
                  accept=cutoff)
    return policy, dict(fold_sizes=list(map(len, folds)), trials=len(trials), selected=winner,
                        calibration_target_met=cutoff <= 1)


def validate(policy):
    refs, hashes = pool()
    if (policy["schema"] != 7 or policy["labels"] != LABELS or policy["hashes"] != hashes
            or policy["refs"] != refs or policy["first"] not in FAMILIES
            or not 0 <= policy["escalate"] <= 1 or not 0.5 <= policy["accept"] <= 1.01):
        raise ValueError("Policy and verified model catalog do not match")
    weights = np.asarray(policy["weights"])
    if (weights.dtype.kind not in "fiu" or weights.shape != (len(LABELS) * (len(BINS) + 1),)
            or not ((weights >= 0) & (weights <= 1)).all()):
        raise ValueError("Invalid fusion table")
    return refs


def parcels(x, policy, predict):
    refs = validate(policy)
    x = np.asarray(x, dtype=np.float32)
    v6.route(x, v6.PROTOCOLS["multi"][2], "BreizhCrops")
    if ((x[:, 2] + x[:, 6] <= 0).all(axis=1)).any():
        raise ValueError("Parcel without a valid NDVI date")

    def get(name, rows):
        batch = x[rows]
        if name in refs["breizh"]:
            batch = v6.derive_ndvi(batch)
        return predict(name, batch)

    return execute(policy, refs, get, len(x))


def run(streams, policy, predict, workers=1, *, parcel_fn=parcels, version='v7'):
    plans = v6.prepare(streams)
    if not 1 <= workers <= len(v6.PROTOCOLS):
        raise ValueError("Invalid worker count")
    catalog = v6.read(v6.RELEASE / "manifest.json")["models"]
    # One parcel may arrive in both forms. Reuse the learned route only for
    # verified pairs. Standalone NDVI rows still go through the V6 specialist.
    paired = []
    if "multi" in plans and "breizh" in plans:
        _, x, ids = plans["multi"]
        decision, ndvi, keys = plans["breizh"]
        positions = {key: i for i, key in enumerate(ids)}
        paired = [i for i, key in enumerate(keys) if key in positions]
        if paired:
            indices = [positions[keys[i]] for i in paired]
            expected = v6.derive_ndvi(x[indices].astype(np.float32))
            if not np.allclose(expected, ndvi[paired], rtol=0, atol=5e-6):
                raise ValueError("Inconsistent NDVI for matching parcel IDs")
            rest = [i for i, key in enumerate(keys) if key not in positions]
            if rest:
                plans["breizh"] = decision, ndvi[rest], [keys[i] for i in rest]
            else:
                del plans["breizh"]

    def call(task):
        if task != "multi":
            return dict(v6.evaluate(plans[task], catalog, predict, 3, 0.75), policy="v6")
        _, x, ids = plans[task]
        scores, alpha, trace = parcel_fn(x, policy, predict)
        rows = {}
        for i, key in enumerate(ids):
            p = scores[i]
            accepted = bool(p.max() >= policy["accept"])
            rows[key] = dict(scores=p.tolist(), accepted=accepted, experts=trace[i],
                             label=LABELS[p.argmax()] if accepted else None,
                             second_family_share=float(alpha[i]))
        return dict(source="BreizhCrops", policy=version, labels=LABELS, primary=policy["first"], rows=rows)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(experimental=True, paired_inputs=len(paired),
                    families=dict(zip(plans, pool.map(call, plans), strict=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    streams = v6.read(args.request)["streams"]
    for item in streams:
        item["x"] = np.load(args.request.parent / item["path"], allow_pickle=False)
    result = run(streams, v6.read(args.policy), v6.cpu_predictor(args.bundle), args.workers)
    print(json.dumps(result, allow_nan=False))
