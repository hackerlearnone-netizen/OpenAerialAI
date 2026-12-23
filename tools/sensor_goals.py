# Final paired report. Preserve the training archive for resume.

from math import isfinite


def compare_panel(scores, metric):
    old, new = scores["V15"], scores["V16"]
    if (
        not sum(old["support"])
        or old["support"] != new["support"]
        or old["domain_support"] != new["domain_support"]
        or not old["domains"]
        or set(old["domains"]) != set(new["domains"])
        or set(old["domains"]) != set(old["domain_support"])
    ):
        raise ValueError("Unmatched evaluation coverage")
    deltas = {}

    def compare(key, a, b):
        if not all(isfinite(x) and 0 <= x <= 1 for x in (a, b)):
            raise ValueError("Invalid score")
        deltas[key] = 100 * (b - a)

    compare("overall", old["score"], new["score"])
    for name, value in old["domains"].items():
        compare("domain/" + name, value, new["domains"][name])
    missing = []
    for i, (n, a, b) in enumerate(
        zip(old["support"], old["per_class"], new["per_class"], strict=True)
    ):
        if n:
            compare(f"class/{i}", a, b)
        else:
            missing.append(i)
    return {
        "metric": metric,
        "delta_pp": deltas,
        "regressions": [k for k, d in deltas.items() if d < 0],
        "unsupported_classes": missing,
        "world_rank": None,
        "rank_status": "private_protocol",
        "image_retention": "unmeasured",
    }


def round_goals(panels):
    tests = {}
    for key, panel in panels.items():
        tests[key] = panel["target"] = compare_panel(
            panel["scores"], panel["target"]["metric"]
        )
    return {
        "objective": "lead matched public benchmarks and continue improving",
        "tests": tests,
        "regressions": [k for k, t in tests.items() if t["regressions"]],
        "incomplete": [k for k, t in tests.items() if t["unsupported_classes"]],
        "promotion": "hold_pending_independent_image_and_benchmark_checks",
    }
