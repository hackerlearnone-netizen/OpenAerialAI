"""Offline evidence completeness check. Never authorizes publication."""

import json
import math
import re
import sys
from pathlib import Path


def reviewed(result):
    rank = result.get("matched_rank")
    if type(rank) is int and 1 <= rank <= 5:
        return True
    bound = result.get("gap_upper95")
    margin = result.get("preregistered_margin")
    return (
        all(type(x) in (float, int) and math.isfinite(x) for x in (bound, margin))
        and margin > 0
        and bound <= margin
        and result.get("margin_reviewed") is True
    )


def blockers(record):
    sha = record.get("package_sha256")
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
        yield "package_sha256"
    for field in (
        "license_chain",
        "clean_install",
        "regression_suite",
        "model_card",
        "scope_review",
    ):
        if record.get(field) is not True:
            yield field
    families = record.get("families")
    if not isinstance(families, dict) or not families:
        yield "missing scope"
        return
    for family, details in families.items():
        for field in (
            "generalization",
            "low_resolution",
            "routing_review",
            "provenance",
        ):
            if details.get(field) is not True:
                yield f"{family}/{field}"
        required = details.get("required_benchmarks")
        if not isinstance(required, list) or not required:
            yield f"{family}/missing benchmarks"
            continue
        for name in required:
            r = details.get("results", {}).get(name, {})
            prefix = f"{family}/{name}"
            if (
                not name
                or not sha
                or r.get("package_sha256") != sha
                or r.get("mode") != "auto"
            ):
                yield prefix + "/candidate"
            for field in (
                "official_unmodified",
                "comparable",
                "complete",
                "no_leakage",
            ):
                if r.get(field) is not True:
                    yield prefix + "/" + field
            for field in ("protocol_url", "comparison_url", "report_sha256"):
                pattern = (
                    "[0-9a-f]{64}"
                    if field == "report_sha256"
                    else r"https://[^\s/]+/\S+"
                )
                if not re.fullmatch(pattern, str(r.get(field, ""))):
                    yield prefix + "/" + field
            if not reviewed(r):
                yield prefix + "/world comparison"


if __name__ == "__main__":
    missing = list(blockers(json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))))
    print(json.dumps({"blockers": missing, "publication_authorized": False}, indent=2))
    raise SystemExit(int(bool(missing)))
