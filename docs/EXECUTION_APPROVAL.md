# Execution approval procedure

No configuration change, command-line flag, or publication constitutes
authorization to run code or to incur charges. The project owner must
explicitly approve each actual experiment. Default state is planning only.

Before each execution prepare a proposal for the project owner containing:
1. The specific environmental task and input data scope.
2. Source/license review, release identifier and attribution where applicable.
3. Exact workloads, run time and stop conditions.
4. Provider resources, current prices, cost estimate, reserve and remaining budget.
5. Artifact/checkpoint plan and confirmation that no jobs persist after completion.
6. A specific request for approval. Wait for explicit confirmation.
7. Once approved, verify provider settings and perform only that workload.
   Stop on material deviations; do not retry failed runs without new approval.

Version 0.14.0 includes the [synthetic-only Modal proposal](FIRST_TRAINING.md) and the same fixed experiment for [local CPU, Colab and Kaggle](COMPUTE_PROVIDERS.md). The notebook approval fields are empty by default. Choose one provider for an approved run; do not launch on multiple providers without separate approval.
The Modal launcher checks the approval phrase, a manually verified remaining budget,
dashboard check and a short approval reference before importing Modal. These
checks are safeguards, not a legal or platform-level authorization mechanism.
Set provider-side limits and verify the intended workspace separately.

The separate [real-imagery Colab GPU pilot](ENVIRONMENT_GPU_PILOT.md) requires specific source-review confirmation, compute-unit verification and new approval; it is not activated by approval for the CPU smoke test.

The [frozen DINOv2-Small transfer proposal](ENVIRONMENT_TRANSFER_PILOT.md) additionally requires model-rights review, precise weight identity verification, and its own explicit owner approval; approval of any earlier pilot does not authorize it.

The [TerraMind comparison proposal](ENVIRONMENT_MODEL_COMPARISON.md) specifies a separate experimental approval, model rights/weights review and compute-unit check. Environment installation requires separate permission. The offline two-report comparison is manual and requires authorization; no combined run or retry is launched automatically.

The [fixed ensemble evaluation](ENVIRONMENT_ENSEMBLE.md) requires both completed 0.14.0 expert runs, the exact trusted checkpoints and test-split identities, separate approval, both model/source reviews and a Colab unit check. It does not launch either training automatically.

The [MobileNetV3 and five-way comparison proposal](ENVIRONMENT_ADDITIONAL_EXPERTS.md) adds another independent approval and a separate fixed three-expert evaluation approval, requiring trusted completed runs and model/source/compute reviews. No automatic pipeline, retraining or job submission.

The [learned router pilot](ENVIRONMENT_LEARNED_ROUTER.md) requires three trusted completed expert runs with exact validation and test digests, the separately completed five-way reference, separate specific approval, model/source review and a compute-unit check. No automatic training chain, rerun or deployment.

The [unified notebook](COLAB_SUITE.md) may prepare the fixed source, packages and verified data/model files and execute the fixed seven-stage sequence only when the setup, each actual individual stage, exact suite, same-suite verified artifact reuse, source/model rights, dependency review and owner-reviewed Colab units have been explicitly approved. Its one consolidated authorization covers these individually named actions; no action begins from an empty approval cell. The sequence accepts no externally supplied completed-run paths, and stops at the first failure. It does not relax the standalone authorization requirements.

The optional [confirmatory holdout](CONFIRMATORY_EVALUATION.md) additionally requires specific permission of the 900-sample evaluation and fresh suite artifact reuse, with the added 8-minute budget reviewed before setup. No model fitting or tuning is authorized on the new holdout.

The optional [calibration and correctness-supervised router study](CALIBRATION_ROUTER.md) requires specific separate approval of its data partitions, fitting and final comparison, matching source/artifact reuse and the added 12-minute reviewed budget before setup. No reuse of new test outcomes for tuning.

The optional [published geographic split study](SPATIAL_EVALUATION.md) requires explicit permission for the metadata downloads, source/terms review, freshly fitted spatial heads and validation-only calibration/gates, and final held-out evaluation, with the extra 15-minute allowance checked before setup. No geographic test-driven tuning.

The draft GPU plan in configs/experiment.toml remains execution-disabled; it
is not used by the CPU experiment. Do not modify it into an executable job
before a separate review and approval. Initial scope is non-identifying
environmental research; operational intelligence, surveillance and personal
information are outside the project scope.

Current developer state: no test, installation, dataset/model download, inference, training, deployment or Modal job has been executed for v0.14.0. The operator separately reported earlier-run results and a dependency failure. No secrets stored.
