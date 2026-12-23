"""Private conditional routing over frozen V17 experts."""

from collections import Counter

import sensors6370 as base
import torch
from hl.checkpoint import check
from hl.data import load, write
from sensors5562.router import signature

from openaerialai.tracks.prepare import digest


def prior(bank):
    return bank.parents[2] / "sensors6370-v1/63-64-65-66-67-68-69-70"


def prepare(bank, source, deadline, tasks):
    if tasks != [71, 72] or torch.cuda.is_available():
        raise ValueError("Use CPU and tasks 71,72")
    bank.mkdir(parents=True, exist_ok=True)
    prev = prior(bank)
    root = bank.parents[2]
    manifest = prev / "data/ready.json"
    registry = prev / "runs/router-v17.json"
    summary = prev / "runs/summary.json"
    meta, reg = load(manifest), load(registry)
    contexts = set(base.MENUS) | {"flood"}
    if (
        reg["version"] != 17
        or not reg["private"]
        or set(meta["splits"]) != contexts
        or reg["choices"] != dict.fromkeys(contexts, "V16")
        or len(load(summary)["70"]["panels"]) != 13
    ):
        raise ValueError("Expected completed private V17 fallback run")
    assets = dict(meta["assets"])
    for p in (manifest, registry, summary):
        assets[p.relative_to(root).as_posix()] = digest(p)
    for n, sha in reg["sha"].items():
        p = base.file(prev / "data", prev / "runs", n)
        assets[p.relative_to(root).as_posix()] = sha
    for name, sha in assets.items():
        check(deadline)
        if digest(root / name) != sha:
            raise ValueError("Changed input " + name)
    write(
        bank / "ready.json",
        {
            "source": source,
            "tasks": tasks,
            "assets": assets,
            "private": True,
            "splits": meta["splits"],
        },
    )
    print("Ready for Router V18", flush=True)


def veto(a, b):
    if a["support"] != b["support"] or a["domains"].keys() != b["domains"].keys():
        raise ValueError("Different evaluation rows")
    reasons = []
    if b["score"] <= a["score"]:
        reasons.append("overall")
    reasons.extend(
        "domain:" + str(k) for k, v in a["domains"].items() if b["domains"][k] < v
    )
    reasons.extend(
        "class:" + str(i)
        for i, (n, u, v) in enumerate(
            zip(a["support"], a["per_class"], b["per_class"], strict=True)
        )
        if n and v < u
    )
    return reasons


def nominate(search):
    control = search["V17"]
    reasons = {k: veto(control, v) for k, v in search.items() if k != "V17"}
    valid = [k for k, v in reasons.items() if not v]
    key = max(
        valid,
        key=lambda k: base.quality(search[k]) - 0.001 * k.count("+"),
        default="V17",
    )
    return key, reasons


def picks(key, g, x, reg, available):
    old = base.members("V16", g, x, reg, available)
    if key == "V17":
        return old
    region, action = key.split(":", 1)
    new = base.members(action, g, x, reg, available)
    if region == "all":
        return new
    if set(available) != set(range(x.shape[1])):
        return old
    bins = (signature(g, x) >= reg["groups"][g]["cut"]).long().tolist()
    return [
        b if j == int(region) else a for a, b, j in zip(old, new, bins, strict=True)
    ]


def expert(bank, n, reg, device):
    prev = prior(bank)
    return base.expert(prev / "data", prev / "runs", n, device, reg["sha"])


@torch.inference_mode()
def route(bank, out, g, x, available, device="cpu", *, flood=False):
    reg = load(out / "router-v18.json")
    if reg["version"] != 18 or not reg["private"]:
        raise ValueError("Expected private V18")
    a = x.to(device).float() / (255 if g == "urban" else 1)
    choices = picks(reg["choices"][base.context(g, flood)], g, a, reg, list(available))
    pred = torch.empty((len(a), *a.shape[2:]), device=device, dtype=torch.long)
    conf = torch.empty_like(pred, dtype=torch.float)
    for names in set(choices):
        ids = [i for i, c in enumerate(choices) if c == names]
        ps = [
            base.logits(expert(bank, n, reg, device), base.parent(n), a[ids]).softmax(1)
            for n in names
        ]
        conf[ids], pred[ids] = torch.stack(ps).mean(0).max(1)
    return choices, pred, conf


def menu(g, reg):
    return [
        "V17",
        *[
            f"{region}:{k}"
            for k in base.candidates(g, reg)
            for region in ("all", "0", "1")
        ],
    ]


@torch.inference_mode()
def measure(bank, g, data, reg, device, end, keys, indices=None):
    x, y, domains = data
    ids = torch.arange(len(y)) if indices is None else torch.tensor(indices)
    names = set(base.MENUS[g])
    for k in keys[1:]:
        names.update(k.split(":")[1].split("+"))
    nets = {n: expert(bank, n, reg, device) for n in sorted(names)}
    cms = {k: {} for k in keys}
    counts = Counter()
    better = worse = unsupported = 0
    for i in ids.split(2 if x.ndim == 4 else 1024):
        check(end)
        a = base.batch(x, i, g, device)
        ps = {
            n: base.logits(net, base.parent(n), a).softmax(1) for n, net in nets.items()
        }
        if not all(torch.isfinite(p).all() for p in ps.values()):
            raise ValueError("Nonfinite probabilities")
        truth = y[i]
        region = [domains[j] for j in i.tolist()]
        old = picks("V17", g, a, reg, range(a.shape[1]))
        cache = {}

        def labels(combo, cache=cache, ps=ps):
            if combo not in cache:
                cache[combo] = base.average(ps, combo).argmax(1).cpu()
            return cache[combo]

        control = torch.empty_like(truth, dtype=torch.long)
        for combo in set(old):
            mask = torch.tensor([m == combo for m in old])
            control[mask] = labels(combo)[mask]
        bins = (signature(g, a) >= reg["groups"][g]["cut"]).long().cpu()
        for key in keys:
            pred = control
            if key != "V17":
                part, action = key.split(":")
                new = labels(tuple(action.split("+")))
                if part == "all":
                    pred = new
                else:
                    mask = bins == int(part)
                    pred = control.clone()
                    pred[mask] = new[mask]
            base.update(cms[key], truth, pred, region, base.CLASSES[g])
        if indices is None:
            counts.update(
                "+".join(row) for row in picks(keys[-1], g, a, reg, range(a.shape[1]))
            )
            ok = truth != 255
            delta = (
                (((pred == truth).long() - (control == truth).long()) * ok)
                .reshape(len(i), -1)
                .sum(1)
            )
            worse += int((delta < 0).sum())
            better += int((delta > 0).sum())
            unsupported += int((~ok.reshape(len(i), -1).any(1)).sum())
    scores = {k: base.report(cm, g) for k, cm in cms.items()}
    if indices is not None:
        return scores
    return {
        "V17": scores["V17"],
        "V18": scores[keys[-1]],
        "better": better,
        "worse": worse,
        "total": len(ids),
        "unsupported": unsupported,
        "routes": dict(counts),
        "review": veto(scores["V17"], scores[keys[-1]]) if keys[-1] != "V17" else [],
    }


def choose(bank, out, reg, device, end):
    src = base.previous(bank) / "data"
    decisions = {}
    for ctx, ids in load(bank / "ready.json")["splits"].items():
        check(end)
        g = "change" if ctx == "flood" else ctx
        search = out / f"{ctx}-search.json"
        dst = out / f"{ctx}-decision.json"
        if not dst.exists():
            data = base.read(src, g, "calibration" if ctx == "flood" else "validation")
            if not search.exists():
                write(
                    search,
                    measure(bank, g, data, reg, device, end, menu(g, reg), ids[::2]),
                )
            key, reasons = nominate(load(search))
            rejected = []
            if key != "V17":
                confirm = measure(
                    bank, g, data, reg, device, end, ["V17", key], ids[1::2]
                )
                rejected = veto(confirm["V17"], confirm[key])
                write(out / f"{ctx}-confirm.json", confirm)
            write(
                dst,
                {
                    "nominated": key,
                    "chosen": "V17" if rejected else key,
                    "search_veto": reasons,
                    "confirmation_veto": rejected,
                },
            )
            del data
        decisions[ctx] = load(dst)
        print(ctx, decisions[ctx]["chosen"], flush=True)
    locked = {
        **reg,
        "version": 18,
        "choices": {k: v["chosen"] for k, v in decisions.items()},
    }
    p = out / "router-v18.json"
    if p.exists() and load(p) != locked:
        raise ValueError("Policy changed")
    write(p, locked)
    return decisions


def trial(bank, out, task, device, deadline):
    prev = prior(bank) / "runs"
    if task == 71:
        return choose(bank, out, load(prev / "router-v17.json"), device, deadline), {}
    if task != 72:
        raise ValueError(task)
    reg = load(out / "router-v18.json")
    src = base.previous(bank) / "data"
    panels = {}
    for name, prior_panel in load(prev / "summary.json")["70"]["panels"].items():
        check(deadline)
        g, part = name.split("-")
        key = reg["choices"][base.context(g, g == "change" and part == "locked")]
        dst = out / (name + ".json")
        if not dst.exists():
            if key == "V17":
                orig = prior_panel["scores"]["V17"]
                result = {
                    "V17": orig,
                    "V18": orig,
                    "better": 0,
                    "worse": 0,
                    "total": prior_panel["total"],
                    "unsupported": prior_panel["unsupported"],
                    "routes": prior_panel["routes"],
                    "review": [],
                    "reused": True,
                }
            else:
                result = measure(
                    bank,
                    g,
                    base.read(src, g, part),
                    reg,
                    device,
                    deadline,
                    ["V17", key],
                )
                result["reused"] = False
            write(dst, result)
        panels[name] = load(dst)
        print(name, panels[name]["V18"]["score"], flush=True)
    return panels, {}
