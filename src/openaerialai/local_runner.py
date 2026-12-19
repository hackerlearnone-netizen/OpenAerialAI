"""Single-run, standard-library launcher for CPU environments.

No Modal dependency, authentication, network transfer or training is invoked
at import time. Colab and Kaggle notebooks call the same launcher.
"""
import argparse
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from .first_experiment import ALGORITHM_SECONDS, EXPERIMENT_ID, MAX_EPOCHS

CPU_APPROVAL = "APPROVE_ONE_SYNTHETIC_CPU_RUN"
PROVIDERS = ("local", "colab", "kaggle")


def local_proposal(provider: str) -> dict[str, Any]:
    if provider not in PROVIDERS:
        raise ValueError("Unsupported CPU execution environment")
    return {
        "experiment_id": EXPERIMENT_ID,
        "provider": provider,
        "device": "CPU only",
        "algorithm_seconds": ALGORITHM_SECONDS,
        "max_epochs": MAX_EPOCHS,
        "data": "generated artificial aggregate reflectance; no real imagery",
        "modal_api": False,
        "external_data_download": False,
        "automatic_upload": False,
        "requires_owner_approval": True,
        "host_billing": "Check the selected environment's resource and billing rules.",
    }


def _require_approval(approval: str, approval_reference: str) -> None:
    if approval != CPU_APPROVAL:
        raise PermissionError("Explicit approval is required for this one CPU training.")
    if not isinstance(approval_reference, str) or not approval_reference.strip():
        raise ValueError("Provide a non-sensitive reference to the actual owner approval.")
    if len(approval_reference) > 200:
        raise ValueError("Approval reference must be at most 200 characters.")


def run_local_synthetic(
    *, provider: str, approval: str, approval_reference: str, output_root: str | Path
) -> Path:
    """Perform exactly one explicitly approved fixed synthetic CPU training.

    Returns the directory containing the proposal, JSON report and status.
    The launcher does not install packages, use the GPU, or upload artifacts.
    """
    plan = local_proposal(provider)
    _require_approval(approval, approval_reference)
    # Import the training routine only after approval and provider validation.
    from .synthetic_training import train_fixed_synthetic_experiment

    run_id = str(uuid4())
    output = Path(output_root) / f"synthetic-training-{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    record = {
        "run_id": run_id,
        "approval_reference": approval_reference,
        "proposal": plan,
        "state": "started_or_attempted",
    }
    (output / "proposal.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    try:
        report = train_fixed_synthetic_experiment()
        if report.get("experiment_id") != EXPERIMENT_ID:
            raise ValueError("Unexpected result; do not retry automatically.")
        with (output / "report.json").open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
    except BaseException:
        (output / "status.txt").write_text(
            "Interrupted or failed. Review the error before another approved run.\n",
            encoding="utf-8"
        )
        raise
    (output / "status.txt").write_text(
        "Finished. Metrics apply only to synthetic data.\n", encoding="utf-8"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline CPU synthetic experiment")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="Show the local proposal without training")
    run = commands.add_parser("run", help="Run once only after explicit approval")
    run.add_argument("--approval", required=True)
    run.add_argument("--approval-reference", required=True)
    run.add_argument("--output-root", default="artifacts", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(local_proposal("local"), indent=2, allow_nan=False))
        return
    path = run_local_synthetic(
        provider="local", approval=args.approval, approval_reference=args.approval_reference,
        output_root=args.output_root,
    )
    print(f"Result saved in {path}")


if __name__ == "__main__":
    main()
