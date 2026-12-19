"""Explicit, manual launcher for a single ephemeral Modal training function.

The default planning path does not import Modal. No work is invoked merely
by importing this module or publishing the repository.
"""
import argparse
import json
from pathlib import Path
from uuid import uuid4

from .first_experiment import proposal, validate_approval


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic-only first-training proposal")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="Display the proposal without importing Modal")
    run = sub.add_parser("run", help="Run once only after specific project-owner approval")
    run.add_argument("--approval", required=True)
    run.add_argument("--remaining-usd", required=True)
    run.add_argument("--dashboard-verified", action="store_true")
    run.add_argument("--approval-reference", required=True,
                     help="Short reference to the actual project-owner approval")
    args = parser.parse_args()

    plan = proposal()
    if args.command == "plan":
        print(json.dumps(plan, indent=2, allow_nan=False))
        return

    try:
        balance = validate_approval(args.approval, args.remaining_usd, args.dashboard_verified)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.approval_reference.strip() or len(args.approval_reference) > 200:
        parser.error("Provide a short non-sensitive approval reference")

    # The optional cloud SDK is loaded only after all local approval checks.
    try:
        import modal
        from .modal_job import app, train_once
    except ImportError as exc:
        raise SystemExit("Install the pinned optional Modal SDK after approval.") from exc

    run_id = str(uuid4())
    output = Path("artifacts") / f"synthetic-training-{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    record = {
        "run_id": run_id,
        "approval_reference": args.approval_reference,
        "remaining_budget_usd_owner_reported": str(balance),
        "proposal": plan,
        "state": "submitted_or_attempted",
    }
    (output / "proposal.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    # Attached, synchronous ephemeral App: no deploy, schedule, detach, spawn,
    # repeated submission, or long-lived Volume. Billing may include startup
    # and infrastructure retries; the dashboard remains the authoritative cap.
    try:
        with modal.enable_output():
            with app.run(detach=False):
                result = train_once.remote(args.approval)
        if not isinstance(result, dict) or result.get("experiment_id") != plan["experiment_id"]:
            raise ValueError("Unexpected remote result; do not resubmit automatically")
        with (output / "report.json").open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write("\n")
    except BaseException:
        (output / "status.txt").write_text(
            "Interrupted or failed. Check Modal dashboard; do not automatically resubmit.\n",
            encoding="utf-8"
        )
        raise
    (output / "status.txt").write_text("Finished; review report and actual billing.\n",
                                       encoding="utf-8")
    print(f"Saved result in {output / 'report.json'}")


if __name__ == "__main__":
    main()
