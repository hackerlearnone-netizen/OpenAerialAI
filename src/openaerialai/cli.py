"""Offline CLI; intentionally does not provide run, deploy or train commands."""
import argparse
import json
from pathlib import Path

from .planning import build_plan
from .spectral import ReflectanceSummary, reference_indices


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline environmental research tools")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Calculate a proposal without executing it")
    plan.add_argument("--config", type=Path, required=True)
    plan.add_argument("--sources", type=Path, required=True)
    spectral = commands.add_parser("spectral-reference", help="Calculate reference indices")
    spectral.add_argument("--sample", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        result = build_plan(args.config, args.sources)
    else:
        raw = json.loads(args.sample.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Sample must be a JSON object")
        result = reference_indices(ReflectanceSummary.from_dict(raw))
    print(json.dumps(result, indent=2, allow_nan=False))
