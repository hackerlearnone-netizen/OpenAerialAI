"""V19. Search triplets over the frozen V17 expert registry."""

from itertools import combinations

import sensors7172 as old
import torch
from sensors7172 import base, check, load, prior, write


def prepare(bank, source, deadline, tasks):
    if tasks != [73, 74, 75]:
        raise ValueError(tasks)
    old.prepare(bank, source, deadline, [71, 72])
    manifest = bank / "ready.json"
    write(manifest, {**load(manifest), "tasks": tasks})
    print("Ready for V19", flush=True)


def menu(g, reg):
    names = sorted(k for k in base.candidates(g, reg) if "+" not in k)
    return ["V17"] + [
        region + ":" + "+".join(combo)
        for combo in combinations(names, 3)
        for region in ("all", "0", "1")
    ]


def search(bank, out, reg, device, end, confirm):
    src = base.previous(bank) / "data"
    decisions = {}
    for ctx, ids in load(bank / "ready.json")["splits"].items():
        check(end)
        g = "change" if ctx == "flood" else ctx
        dst = out / (ctx + ("-decision.json" if confirm else "-search.json"))
        if not dst.exists():
            data = base.read(src, g, "calibration" if ctx == "flood" else "validation")
            if not confirm:
                keys = menu(g, reg)
                scores = {}
                for i in range(1, len(keys), 12):
                    check(end)
                    block = out / f"{ctx}-triples-{i}.json"
                    if not block.exists():
                        write(
                            block,
                            old.measure(
                                bank,
                                g,
                                data,
                                reg,
                                device,
                                end,
                                ["V17", *keys[i : i + 12]],
                                ids[::2],
                            ),
                        )
                    scores.update(load(block))
                if not scores:
                    scores = old.measure(
                        bank, g, data, reg, device, end, ["V17"], ids[::2]
                    )
                write(dst, scores)
            else:
                key, reasons = old.nominate(load(out / (ctx + "-search.json")))
                rejected = []
                if key != "V17":
                    panel = old.measure(
                        bank, g, data, reg, device, end, ["V17", key], ids[1::2]
                    )
                    rejected = old.veto(panel["V17"], panel[key])
                    write(out / (ctx + "-confirm.json"), panel)
                write(
                    dst,
                    {
                        "chosen": "V17" if rejected else key,
                        "candidate": key,
                        "veto": rejected,
                        "screened": len(reasons),
                    },
                )
            del data
        decisions[ctx] = load(dst) if confirm else len(load(dst)) - 1
        print(ctx, decisions[ctx], flush=True)
    if confirm:
        write(
            out / "router-v19.json",
            {
                **reg,
                "version": 19,
                "choices": {k: v["chosen"] for k, v in decisions.items()},
            },
        )
    return decisions


@torch.inference_mode()
def route(bank, out, g, x, available, device="cpu", *, flood=False):
    reg = load(out / "router-v19.json")
    if reg["version"] != 19 or not reg["private"]:
        raise ValueError("Expected private V19")
    a = x.to(device).float() / (255 if g == "urban" else 1)
    choices = old.picks(
        reg["choices"][base.context(g, flood)], g, a, reg, list(available)
    )
    pred = torch.empty((len(a), *a.shape[2:]), device=device, dtype=torch.long)
    conf = torch.empty_like(pred, dtype=torch.float)
    for names in set(choices):
        ids = [i for i, c in enumerate(choices) if c == names]
        ps = [
            base.logits(
                old.expert(bank, n, reg, device), base.parent(n), a[ids]
            ).softmax(1)
            for n in names
        ]
        conf[ids], pred[ids] = torch.stack(ps).mean(0).max(1)
    return choices, pred, conf


def trial(bank, out, task, device, deadline):
    prev = prior(bank) / "runs"
    if task in (73, 74):
        return search(
            bank, out, load(prev / "router-v17.json"), device, deadline, task == 74
        ), {}
    if task != 75:
        raise ValueError(task)
    reg = load(out / "router-v19.json")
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
                    "V19": orig,
                    "better": 0,
                    "worse": 0,
                    "total": prior_panel["total"],
                    "unsupported": prior_panel["unsupported"],
                    "routes": prior_panel["routes"],
                    "review": [],
                    "reused": True,
                }
            else:
                result = old.measure(
                    bank,
                    g,
                    base.read(src, g, part),
                    reg,
                    device,
                    deadline,
                    ["V17", key],
                )
                result["V19"] = result.pop("V18")
                result["reused"] = False
            write(dst, result)
        panels[name] = load(dst)
        print(name, panels[name]["V19"]["score"], flush=True)
    return panels, {}
