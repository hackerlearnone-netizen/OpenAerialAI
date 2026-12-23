import renew
import torch
from hl.checkpoint import check
from hl.data import load, write

from openaerialai.tracks.prepare import digest

from . import expert


def score(y, pred):
    s = renew.ap50(y, pred, False)
    return {
        "AP50": s["mean"],
        "per_class": list(s["per_class"].values())[:4],
        "frames": len(y),
    }


@torch.inference_mode()
def predictions(net, x, device, deadline, car=None):
    rows = []
    for batch in x.split(2):
        check(deadline)
        for d in net(batch.to(device).float() / 255):
            b = d["boxes"]
            valid = (
                (b[:, 2:] > b[:, :2]).all(1)
                & torch.isfinite(b).all(1)
                & torch.isfinite(d["scores"])
            )
            if car is not None:
                valid &= d["labels"] == car
            labels = (
                (d["labels"][valid] + 1).tolist()
                if car is None
                else [1] * int(valid.sum())
            )
            rows.append(
                {
                    "boxes": b[valid].tolist(),
                    "labels": labels,
                    "scores": d["scores"][valid].tolist(),
                }
            )
    return rows


def cache(out, key, paths, domain, x, device, deadline, car=None):
    name, tag = key
    dst = out / f"{name}-{tag}.json"
    if not dst.exists():
        net = expert(name, domain, paths, out, device)
        write(dst, {"pred": predictions(net, x, device, deadline, car)})
    return load(dst)["pred"]


def features(x, p):
    sides = [
        min(r - l, b - t)
        for (l, t, r, b), s in zip(p["boxes"], p["scores"], strict=True)
        if s >= 0.4
    ]
    return (
        float(x[:, ::16, ::16].float().std()),
        sorted(sides)[len(sides) // 2] if sides else 0,
    )


def choose(policy, f):
    key = "".join(str(int(a >= b)) for a, b in zip(f, policy["median"], strict=True))
    return policy["bins"].get(key, policy["default"])


def route(banks, paths, out, device, deadline):
    names = ["small", "tiny13", "truck14", "shared16"]
    for part in ["validation", "test"]:
        x, y = renew.read(banks["songdo"], "songdo", part)
        pred = {
            n: cache(out, (n, part), paths, "songdo", x, device, deadline)
            for n in names
        }
        f = [features(a, p) for a, p in zip(x, pred["small"], strict=True)]

        def rank(ids, truth=y, preds=pred):
            scores = {}
            for candidate in names:
                guesses = preds[candidate]
                scores[candidate] = score(
                    [truth[i] for i in ids], [guesses[i] for i in ids]
                )["AP50"]
            return max(scores, key=scores.get)

        if part == "validation":
            policy = {
                "version": 14,
                "private": True,
                "median": torch.tensor(f).median(0).values.tolist(),
                "bins": {},
                "default": rank(range(len(y))),
            }
            for key in ["00", "01", "10", "11"]:
                ids = [
                    i
                    for i, a in enumerate(f)
                    if choose(dict(policy, bins={key: "yes"}), a) == "yes"
                ]
                if len(ids) >= 30 and {b[0] for i in ids for b in y[i]["boxes"]} == {
                    1,
                    2,
                    3,
                    4,
                }:
                    policy["bins"][key] = rank(ids)
            policy["sha"] = {
                n: digest(paths[n] if n == "small" else out / n / "best.safetensors")
                for n in names
            }
            write(out / "router-v14.json", policy)
        else:
            choices = [choose(policy, a) for a in f]
            return {
                "policy": policy,
                "fixed": score(y, pred[policy["default"]]),
                "adaptive": score(y, [pred[n][i] for i, n in enumerate(choices)]),
                "counts": {n: choices.count(n) for n in names},
            }
        del x, y, pred


def external(banks, paths, out, device, deadline):
    x, y = renew.read(banks["hit"], "hit", "test")
    x = x.expand(-1, 3, -1, -1)
    rows = [{"boxes": [[1, *b[1:]] for b in r["boxes"] if b[0] == 2]} for r in y]
    result = {}
    for name, domain, label in [
        ("joint", "songdo", 0),
        ("small", "songdo", 0),
        ("people", "parking", 1),
        ("shared16", "songdo", 0),
    ]:
        pred = cache(out, (name, "hit"), paths, domain, x, device, deadline, label)
        result[name] = score(rows, pred)
    return result
