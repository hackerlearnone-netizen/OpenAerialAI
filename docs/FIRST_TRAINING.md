# First Modal training — approval pending

Version 0.10.0 retains all code for a small, attached, synthetic-only CPU
training experiment. It validates the software path rather than trying to
establish scientific accuracy or train a general-purpose vision model.

The same computation is also available in local, Colab and Kaggle CPU environments. For the lowest-cost initial validation, see [the provider guide](COMPUTE_PROVIDERS.md). This page describes only the separately gated Modal route.

## Exact proposal

| Field | Value |
|---|---|
| Task | Classify fictional vegetation, bare soil, and surface water summaries |
| Input | In-memory, non-spatial toy reflectance values; no actual images |
| Model | Three-class softmax classifier with learned weights |
| Training/validation/test examples | 360 / 90 / 120; separately seeded |
| Training | Up to 40 epochs; 60-second algorithm stop |
| Cloud | One ephemeral Modal CPU container |
| CPU | 1 physical core request and limit |
| Memory | 1 GiB request and hard limit |
| Function execution timeout | 120 seconds |
| Startup timeout | 120 seconds |
| Scale-down | 5 seconds; no kept-warm containers |
| Explicit application retries | 0 |
| Storage | Only a small JSON result returned to the client; no Volume |
| Reserve | $0.25 of the $30 monthly project limit |

Compute estimate using prices checked 2026-12-19: assuming 245 seconds of
billable CPU and memory, approximately $0.00375. This excludes possible
additional setup, scheduling-related overhead, infrastructure retries,
changes to prices and unrelated account usage. The reserve is a planning
allowance, not a service-side charge guarantee. Modal may retry inputs after
infrastructure interruptions even when our application retries are zero.

## Approval checklist (do not execute yet)

- [ ] Project owner specifically agrees to this exact one-run proposal.
- [ ] Confirm intended Modal workspace/profile; no credentials shared or committed.
- [ ] Confirm current prices, remaining credits and the net spend limit in the dashboard.
- [ ] Inspect the code for altered parameters or external inputs.
- [ ] Separately approve local installation/test execution before performing it.
- [ ] Only then submit this single ephemeral job. No automatic re-submission.
- [ ] After completion or failure, inspect the Modal dashboard and record actual cost.

## Commands for the authorized operator, after approval

Install Python 3.11+ and the project/optional SDK (SDK is pinned to 1.7.0).
These commands are documented for later use only; do not run on publication.

```sh
python -m pip install -e ".[modal]"
openaerialai-modal plan
```

The plan command uses no network or Modal imports. The launch command is
deliberately separate. Supply actual remaining budget and a non-secret
approval reference; do not claim to have checked the dashboard unless true.
The approval phrase is a local guard, not a replacement for the owner's
approval, account authorization, or platform spend limit.

After explicit approval, the operator may invoke the documented
`openaerialai-modal run` command. Use its help to inspect required arguments.
The application has no automatic entrypoint, and no scheduling, deployment,
workflow, or automatic retry logic is included. Do not use the raw Modal
function entrypoint or the Modal deploy CLI.

Expected local output after a successful run:

```text
artifacts/synthetic-training-<run-id>/
  proposal.json
  report.json
  status.txt
```

The report includes the best validation checkpoint, evaluation of a distinct
synthetic test split, confusion matrix, accuracy, macro-F1, cross-entropy,
a majority-label reference, convergence history, seeds and elapsed time.
There are no measured results yet and no real imagery is accepted by this job.
Its learned parameters and scores must not be used as real-world claims.

## References

- Modal pricing: https://modal.com/pricing
- Resources and limits: https://modal.com/docs/guide/resources
- Timeouts: https://modal.com/docs/guide/timeouts
- Ephemeral execution: https://modal.com/docs/sdk/py/latest/App
- Local Python source in images: https://modal.com/docs/reference/modal.Image
- SDK 1.7.0: https://pypi.org/project/modal/1.7.0/
- Budget controls: https://modal.com/docs/guide/budgets

No command in this document has been run as part of preparing this release.
