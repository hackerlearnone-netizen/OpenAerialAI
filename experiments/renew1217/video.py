import io
from zipfile import ZipFile

from hl.checkpoint import check
from hl.data import load, write
from PIL import Image, ImageOps
from renew711.policy import filter_tracks, options, original
from vehicle_e2e import predict, score, tracks
from vehicle_e2e.run import SPLITS

from . import expert


def baseline(r):
    return (
        r["detector"] == "pyramid"
        and r["threshold"] == 0.5
        and r["weight"] == 0.45
        and r["min_hits"] == 4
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
    net = expert(
        "pyramid" if name == "contrast" else name, "songdo", weights, out.parent, device
    )
    if name == "tiny13":
        net.transform.min_size = (672,)
        net.transform.max_size = 1200
    encoder = original(weights["air"].parent, "air", device)
    results = {}
    with ZipFile(bank / "frames.zip") as z:
        for i in SPLITS[part]:
            check(deadline)
            p = folder / f"{i}.json"
            if not p.exists():
                with Image.open(io.BytesIO(z.read(f"{i}.jpg"))) as im:
                    rgb = im.convert("RGB")
                    if name == "contrast":
                        rgb = ImageOps.autocontrast(rgb, cutoff=1)
                    rows = predict(rgb, net, encoder, device)
                write(p, {"rows": rows})
            results[i] = load(p)["rows"]
    return results


def tracking(bank, out, weights, device, deadline):
    def truth(part):
        return {int(k): v for k, v in load(bank / (part + ".json")).items()}

    sel = out / "selection.json"
    if not sel.exists():
        results = []
        for name in ("pyramid", "contrast", "tiny13"):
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
