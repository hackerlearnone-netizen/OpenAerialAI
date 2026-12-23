# Report round goals after scoring, without changing training identities.

from decimal import Decimal


def next_goal(score):
    prior = Decimal(str(score))
    if not 0 <= prior <= 1:
        raise ValueError("Scores must be fractions between zero and one")
    if prior < Decimal("0.5"):
        return 0.5
    return float(min(Decimal(1), prior * Decimal("1.10")))


def round_goals(reports, baseline):
    tests = {}
    for key, panel in reports.items():
        previous = baseline.get(key)
        current = panel["scores"]["V16"]["score"]
        goal = next_goal(previous) if previous is not None else 0.5
        result = {
            "previous": previous,
            "score": current,
            "required": goal,
            "met": current >= goal,
            "shortfall_pp": 100 * max(0, goal - current),
            "ceiling_limited": previous is not None and previous * 11 > 10,
            "next_required": next_goal(current),
        }
        tests[key] = result
        panel["target"]["round_goal"] = result
    missed = [key for key, result in tests.items() if not result["met"]]
    return {
        "tests": tests,
        "passed": len(tests) - len(missed),
        "total": len(tests),
        "missed": missed,
        "all_met": len(tests) == 13 and not missed,
    }
