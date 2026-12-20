"""Validation-only promotion. Results are populated by the serial executor between yields."""

from statistics import mean

from hl.data import load, write

RGB = ("small", "base", "large", "geo", "remote", "terra", "convnext_t")
ORDER = (
    "resisc45",
    "spatial",
    "ms13",
    "ms6",
    "aid",
    "land",
    "burn",
    "benv2",
    "spatial_ms13",
    "spatial_ms6",
    "ucmerced",
    "eurosat",
)
STAGES = (("frozen", 42), ("frozen", 137), ("frozen", 2026), ("lora", 42), ("full", 42))


def candidates(panel, panels):
    return RGB if "remote" in panels[panel] else panels[panel]


def ranking(results, panel, keys, method, seeds):
    scores = {
        key: mean(results[f"{panel}-{method}-{s}"][key]["fit"]["score"] for s in seeds) for key in keys
    }
    return dict(sorted(scores.items(), key=lambda pair: (pair[1], pair[0])))


def plan(out, results, panels):
    log = out / "promotions.json"
    selected = load(log) if log.exists() else {}
    for method, seed in STAGES:
        for panel in ORDER:
            keys = candidates(panel, panels)
            evidence = {}
            if (method, seed) != STAGES[0]:
                evidence = ranking(results, panel, keys, "frozen", [42])
                keys = tuple(evidence)[:4]
            if method != "frozen":
                evidence = ranking(results, panel, keys, "frozen", [42, 137, 2026])
                keys = tuple(evidence)[:3]
            if method == "full":
                evidence = ranking(results, panel, keys, "lora", [42])
                keys = tuple(evidence)[:1]
            name = f"{panel}-{method}-{seed}"
            entry = dict(keys=list(keys), prior_validation_loss=evidence)
            if name in selected and selected[name] != entry:
                raise ValueError("Promotion history differs from the saved validation results.")
            if name not in selected:
                selected[name] = entry
                write(log, selected)
            task = (
                "spatial_ms"
                if panel.startswith("spatial_ms")
                else "ms"
                if panel.startswith("ms")
                else panel
            )
            yield name, task, method, seed, keys


def finalists(out, results, name, rows):
    """Pick one checkpoint per architecture at seed 42 before simulating the final cascade."""
    panel = name.rsplit("-", 2)[0]
    best = {}
    for method in ("frozen", "lora", "full"):
        trial = f"{panel}-{method}-42"
        for key, row in (rows if method == "full" else results[trial]).items():
            if key == "OpenAerialAI":
                continue
            loss = row["fit"]["score"]
            if key not in best or loss < best[key][0]:
                best[key] = (loss, method, out / trial / key / "pred.safetensors")
    return {f"{k}-{method}": path for k, (_, method, path) in best.items()}
