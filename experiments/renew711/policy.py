"""Validation-only selection for tracking, semantic fusion and detector routing."""

import io
from collections import Counter
from zipfile import ZipFile

import renew2
import torch
from frontier.sensors import metrics
from hl.checkpoint import check
from hl.data import load, write
from PIL import Image
from safetensors.torch import load_file
from vehicle_e2e import predict, score, tracks
from vehicle_e2e.run import SPLITS
from vehicle_e2e.run import restore as original

from openaerialai.tracks.prepare import digest

from . import restore

MIX = {
    "rgb": (1, 0, 0),
    "thermal": (0, 1, 0),
    "fusion": (0, 0, 1),
    "average": (0.5, 0.5, 0),
    "blend": (0.25, 0.25, 0.5),
}
MODES = ("rgb", "thermal", "fusion")


def blend(probs, name):
    return sum(w * probs[k] for k, w in zip(MODES, MIX[name], strict=True) if w)


def segmenters(weights, device):
    models = {}
    for name in MODES:
        net = renew2.model(name)
        net.load_state_dict(load_file(str(weights[name])))
        models[name] = net.to(device).eval()
    return models


@torch.inference_mode()
def fusion(bank, weights, out, device, deadline):
    nets = segmenters(weights, device)
    for part in ("validation", "test"):
        report = out / f"paired-{part}.json"
        if report.exists():
            continue
        x, y = renew2.read(bank, "fusion", part)
        cache = out / f"paired-{part}-partial.json"
        state = load(cache) if cache.exists() else {"offset": 0}
        cms = {
            name: torch.tensor(state["cms"][name])
            if "cms" in state
            else torch.zeros((10, 10), dtype=torch.long)
            for name in MIX
        }
        for i in range(state["offset"], len(x), 2):
            check(deadline)
            batch = x[i : i + 2].to(device)
            target = y[i : i + 2].to(device).long()
            probs = {k: v(renew2.inputs(batch, k)).softmax(1) for k, v in nets.items()}
            for name, cm in cms.items():
                mask = blend(probs, name).argmax(1)
                cm += (
                    torch.bincount((10 * target + mask).flatten(), minlength=100)
                    .reshape(10, 10)
                    .cpu()
                )
            if (i + 2) % 32 == 0:
                write(
                    cache,
                    {"offset": i + 2, "cms": {k: c.tolist() for k, c in cms.items()}},
                )
        values = {name: metrics(cm, 29) for name, cm in cms.items()}
        if part == "validation":
            write(
                out / "fusion-choice.json",
                {"name": max(values, key=lambda k: values[k]["score"])},
            )
        write(report, values)
        del x, y
    return {
        "chosen": load(out / "fusion-choice.json")["name"],
        "test": load(out / "paired-test.json"),
    }


def filter_tracks(rows, n):
    counts = Counter(r["track"] for r in rows)
    return [r for r in rows if counts[r["track"]] >= n]


def options(frames, truth, detector, deadline):
    results = []
    for threshold in (0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8):
        for weight in (0.0, 0.45):
            check(deadline)
            rows = tracks(frames, threshold, weight)
            for n in (1, 2, 4):
                policy = {
                    "detector": detector,
                    "threshold": threshold,
                    "weight": weight,
                    "min_hits": n,
                }
                results.append({**policy, **score(truth, filter_tracks(rows, n))})
    return results


def baseline(r):
    return (
        r["detector"] == "pyramid"
        and r["threshold"] == 0.5
        and r["weight"] == 0.45
        and r["min_hits"] == 1
    )


def choose(results):
    (base,) = [r for r in results if baseline(r)]
    candidates = [
        r
        for r in results
        if r["FP"] <= base["FP"]
        and r["recall"] >= base["recall"] - 0.03
        and r["IDF1"] >= base["IDF1"]
    ]
    return max(candidates, key=lambda r: (r["MOTA"], r["IDF1"], -r["FP"]))


def frames(bank, out, weights, part, name, device, deadline):
    folder = out / "predictions" / name / part
    folder.mkdir(parents=True, exist_ok=True)
    net = restore(name, weights[name], device)
    encoder = original(weights["air"].parent, "air", device)
    results = {}
    with ZipFile(bank / "frames.zip") as z:
        for i in SPLITS[part]:
            check(deadline)
            p = folder / f"{i}.json"
            if not p.exists():
                with Image.open(io.BytesIO(z.read(f"{i}.jpg"))) as im:
                    rows = predict(im.convert("RGB"), net, encoder, device)
                write(p, {"rows": rows})
            results[i] = load(p)["rows"]
    return results


def tracking(bank, out, weights, device, deadline):
    def truth(part):
        return {int(k): v for k, v in load(bank / (part + ".json")).items()}

    sel = out / "selection.json"
    if not sel.exists():
        results = []
        for name in ("pyramid", "dense", "small"):
            cache = out / f"grid-{name}.json"
            if not cache.exists():
                print("Validation", name, flush=True)
                data = frames(bank, out, weights, "validation", name, device, deadline)
                write(
                    cache, {"rows": options(data, truth("validation"), name, deadline)}
                )
            results.extend(load(cache)["rows"])
        write(
            sel,
            {
                "winner": choose(results),
                "baseline": next(r for r in results if baseline(r)),
            },
        )
    selected = load(sel)
    test = truth("test")
    report = {}
    for key, r in selected.items():
        check(deadline)
        data = frames(bank, out, weights, "test", r["detector"], device, deadline)
        rows = tracks(data, r["threshold"], r["weight"])
        kept = filter_tracks(rows, r["min_hits"])
        report[key] = score(test, kept)
        write(out / (key + "-tracks.json"), {"rows": kept})
    return {"validation": selected, "test": report}


def registry(weights, scores, fusion_name, tracking_policy):
    def best(keys, metric):
        return max(keys, key=lambda name: scores[name][metric])

    routes = {
        "songdo": best(["dense", "pyramid", "small"], "AP50"),
        "motorcycle": best(["dense", "pyramid", "small"], "motorcycle"),
        "parking": "people",
        "mixed_car": "joint",
        "urban_rgb": "rgb",
        "urban_thermal": "thermal",
        "urban_paired": fusion_name,
        "video": tracking_policy["detector"],
    }
    return {
        "version": 12,
        "private": True,
        "routes": routes,
        "tracking": tracking_policy,
        "sha": {k: digest(v) for k, v in weights.items()},
    }


@torch.inference_mode()
def route(index, weights, context, x, device="cpu"):
    """Prepared uint8 BCHW images. Video policies are applied by tracking()."""
    if (
        index["version"] != 12
        or index["private"] is not True
        or context not in index["routes"]
    ):
        raise ValueError("Unknown private route")
    if x.ndim != 4 or x.dtype != torch.uint8:
        raise ValueError("Use uint8 BCHW")
    name = index["routes"][context]

    def verified(key):
        if digest(weights[key]) != index["sha"][key]:
            raise ValueError("Changed model " + key)
        return weights[key]

    if context.startswith("urban"):
        if (
            x.shape[1]
            != {"urban_rgb": 3, "urban_thermal": 1, "urban_paired": 4}[context]
        ):
            raise ValueError("Incorrect bands")
        if context == "urban_rgb":
            x = torch.cat([x, torch.zeros_like(x[:, :1])], 1)
        if context == "urban_thermal":
            x = torch.cat([torch.zeros_like(x).repeat(1, 3, 1, 1), x], 1)
        probs = {}
        for k, w in zip(MODES, MIX[name], strict=True):
            if not w:
                continue
            net = renew2.model(k)
            net.load_state_dict(load_file(str(verified(k))))
            probs[k] = net.to(device).eval()(renew2.inputs(x.to(device), k)).softmax(1)
        return blend(probs, name)
    if context == "video" or x.shape[1] != 3:
        raise ValueError("Use tracking for video or RGB for single frames")
    if context == "songdo" and "lighting" in index:
        return adaptive(
            index["lighting"],
            x,
            lambda key: restore(key, verified(key), device),
            device,
        )
    return restore(name, verified(name), device)(x.to(device).float() / 255)


def brightness(x):
    return x[:, :, ::16, ::16].float().mean((1, 2, 3))


def adaptive(policy, x, loader, device):
    dark = brightness(x) < policy["cut"]
    result = [None] * len(x)
    for key in ("dim", "bright"):
        ids = torch.where(dark if key == "dim" else ~dark)[0]
        if not len(ids):
            continue
        net = loader(policy[key])
        for chunk in ids.split(2):
            for i, row in zip(
                chunk.tolist(), net(x[chunk].to(device).float() / 255), strict=True
            ):
                result[i] = row
    return result


@torch.no_grad()
def lighting(bank, out, weights, default, device, deadline):
    import renew

    from . import evaluate

    policy_file = out / "lighting.json"
    if not policy_file.exists():
        x, _ = renew.read(bank, "songdo", "train")
        cut = float(brightness(x).median())
        del x
        x, y = renew.read(bank, "songdo", "validation")
        dim = brightness(x) < cut
        policy = {"cut": cut, "fallback": default}
        for name, mask in (("dim", dim), ("bright", ~dim)):
            ids = torch.where(mask)[0]
            rows = [y[i] for i in ids.tolist()]
            scores = {}
            if len(ids) >= 20 and {b[0] for r in rows for b in r["boxes"]} == {
                1,
                2,
                3,
                4,
            }:
                for key in ("dense", "pyramid", "small"):
                    check(deadline)
                    net = restore(key, weights[key], device)
                    scores[key] = evaluate(
                        net, (x[ids], rows), device, deadline, "songdo"
                    )["AP50"]
            policy[name] = max(scores, key=scores.get) if scores else default
            policy[name + "_validation"] = {"frames": len(ids), "AP50": scores}
        write(policy_file, policy)
        del x, y
    policy = load(policy_file)
    x, y = renew.read(bank, "songdo", "test")

    def dynamic(batch):
        check(deadline)
        return adaptive(policy, (batch * 255).round().byte(), nets.__getitem__, device)

    nets = {
        k: restore(k, weights[k], device)
        for k in {default, policy["dim"], policy["bright"]}
    }
    return {
        "policy": policy,
        "fixed": evaluate(nets[default], (x, y), device, deadline, "songdo"),
        "adaptive": evaluate(dynamic, (x, y), device, deadline, "songdo"),
    }
