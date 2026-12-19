# Execution approval procedure

The repository starts disabled and provides offline planning only. No configuration change is an authorization to run a billable operation.

Before each actual future execution, prepare a proposal for the project owner containing:
1. Environmental task and exact input data scope.
2. Source/license review status, version and attribution.
3. Workloads to be run and the bound on run time.
4. Provider and resource type, estimated cost including CPU/memory and margin, and remaining monthly budget.
5. Stop conditions, checkpoint plan, and confirmation that no jobs persist after completion.
6. A specific request for approval. Wait for explicit confirmation.
7. Once approved, verify current provider settings and perform only the approved workload. Stop on material deviations.

Initial scope is non-identifying environmental research; live imagery, personal information, surveillance and operational intelligence are out of scope.

Current state: no test, download, inference, training, deployment, or Modal job has been executed. No secrets are stored here.
