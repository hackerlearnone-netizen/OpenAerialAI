# Static code review — v0.10.0

Scope: Python source modules (offline planning, budget, registry,
spectral reference, CPU synthetic/Modal launchers, real-image fixed
CNN and transfer training, artifact checks, reports, dense and sparse
evaluators), notebooks, configuration and written test source.
No project code was imported or executed for verification.

| Finding | Change |
|---|---|
| Three near-identical frozen-head training loops could drift or diverge | Consolidated into environment_training_common.py, preserving exact head architectures, learning rates, seed and epoch counts |
| Fixed small feature/label tensors were transferred from CPU on each train/validation minibatch | Stage training/validation features on GPU once for head fitting; test features remain computed after validation-based selection |
| Non-finite loss could proceed until output serialization failed | Explicit finite-loss checks for CNN and shared head training/evaluation; reject nonfinite head weights before checkpointing |
| Baseline lacked exact ordered validation/test identity in completed report | Record the same coarse split digests as the expert reports for the unified comparison |
| Two-report digest check only checked length | Require 64 lowercase hexadecimal characters when a digest is present |
| Imported test_split_sha256 name in a test file could be collected as a pytest test | Alias away from the test_ prefix |
| Sequential notebook imports would conflict with prior modules and each separate notebook needs source setup | One reviewed source import, one suite, closed ordered stages and per-stage reporting |
| Five-way comparison already contains the fixed dual result | Do not run a redundant dual evaluation or duplicate CPU launch |
| Missing files/dependencies could waste prior stage work | Approval-gated preflight checks source/archive identity, all three pinned weights, required package APIs/versions and GPU before stages |
| Multi-stage failure could lose track of completed work | Atomic manifest after each stage; fixed overall soft time allowance, stop on first error, no automatic rerun/resume; clear unused CUDA cache between stages |

Tradeoffs and unresolved items:
- Preflight repeats small checksum reads that individual stages independently
  verify; retaining repeat verification is deliberate. We do not bypass
  archive/weight identities, change input resolution, alter datasets,
  change the model architecture or tune on test scores. The shared head
  refactor has not been performance-tested.
- Dependency interoperability, exact official checkpoint compatibility,
  CUDA memory behavior, notebook source imports, numerical reproducibility,
  execution time and actual provider credits remain unverified until
  explicit owner-approved setup and tests. Do not claim runtime correctness.
- The internal random hold-out may overlap geography; the router's
  validation data were used for expert-head selection. Future evaluation
  needs a new independent authorized environmental split.
- The suite's cooperative execution checks cannot hard-cap Colab charges;
  actual billing is the provider's measurement.
- Optional standalone Modal and Kaggle paths remain unexecuted, with the
  same approval requirements and no automated job launch.
