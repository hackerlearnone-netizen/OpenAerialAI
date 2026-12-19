# Learned sparse top-1 environmental router — research pilot

**Status: proposal and implementation only, not executed.** This is a
system-level, learned conditional mixture of the three fixed coarse
natural-cover classifiers. It is not a token-level sparse Transformer
MoE or a new general vision foundation model.

## Research question

Can a small learned router preserve the quality of a fixed dense
ensemble while calling only one expert for each held-out sample?
Conditional expert selection is an established MoE idea (Fedus, Zoph,
Shazeer, Switch Transformers, JMLR 2022:
https://jmlr.org/papers/v23/21-0998.html). Our independently initialized
small scene-level linear router is materially different from a sparse
Transformer's internal routing layers.

The only input remains the original fixed EuroSAT RGB archive, with
three broad natural-cover classes (Forest, HerbaceousVegetation,
SeaLake) and source information reduced to 16 x 16. It does not use raw
geographic coordinates, spatial routing maps, other images, object
localization, operational intelligence or an inference service.

| Factor | Fixed triple vote | Learned top-1 route |
|---|---|---|
| Expert heads | Three frozen completed expert heads | Same frozen heads |
| Expert selection | Always all three | One selected by a learned gate |
| New trainable parameters | 0 | 21 |
| Gate inputs | Not applicable | Six global RGB means and standard deviations |
| Held-out test samples | 180 | Same 180 |
| Theoretical expert-sample calls | 540 | 180 |
| Outcome | Not measured | Not measured |

These are counts of expert executions over samples, not kernel launches
or a guarantee of 3x faster or cheaper inference. The three models have
different costs, GPU batching can change, and multiple model loads
remain possible within a route-grouped evaluation.

## Preregistered fitting plan

The three expert heads are first selected on validation loss using
their separate completed 0.14.0 experiments. The router is then fitted
only on the same existing validation split, with fixed 40 examples per
class for gate fitting (120 in total) and 20 per class for gate
development (60 in total). The exact ordered validation and test
digests are verified against all three completed expert reports.

The learned gate is a CPU linear layer (six summary inputs, three
expert outputs, 21 parameters), AdamW, 0.03 learning rate, at most
20 epochs. It receives labels representing which frozen expert gave
the highest log-probability to the known true natural-cover class on
validation examples. Gate input scaling uses the gate-train subset
only. Choose the epoch with the lowest gate development cross-entropy,
freeze the gate, and never use the held-out test labels or dense test
metrics in fitting or selection. Ties use fixed listed expert order.
This is a small experiment; the gate may route every sample to one
expert and may not improve accuracy. We measure aggregate counts rather
than force artificial balancing.

On test, the code computes the global summaries once, chooses a
single expert for each sample, groups that expert's assigned samples,
and runs ONLY that subset through the corresponding frozen backbone
and head. An expert with no assigned test samples is not loaded for
the test pass. Validation expert inference does execute all three
models to supply training supervision. No test-time dense inference
is performed by this router pilot. It reuses the separately approved
completed five-way report as its dense comparator, requiring exact
test split, model hashes, head hashes and experiment identities.

The full validation split was already used for expert checkpoint
selection; the gate fitting/development examples are therefore not
independent of expert selection. The test split is the previous
small internal random hold-out, not independent geographic evaluation.
This is a preregistered comparison only. Do not adjust gate
hyperparameters or choose a final model based on repeated test runs.

## Workload and cost

| Item | Value |
|---|---|
| Device | One Colab L4 or A100, no expert CPU fallback |
| Router training | CPU, 20 maximum epochs |
| Validation expert-sample calls | 540 for gate supervision |
| Test expert-sample calls | 180 (one selected expert per sample) |
| Soft application time allowance | 420 seconds (7 minutes) for this separate pilot |

The prior three expert proposals plus the five-way evaluation have
21 minutes total soft allowance; adding this router experiment gives
28 minutes of application allowances, excluding environment setup,
data handling, allocation and provider overhead. These limits are not
hard billing limits; actual Colab units are unknown and must be
verified in the owner's dashboard. No Modal operation is performed by
this plan. We do not repeat the dense reference evaluation for this
pilot. Sparse and dense pass timings come from separate runs. Prefer
the same reviewed GPU type and runtime; even the same device name
does not guarantee equivalent load, batching, dependency versions or cost.

## Approvals and artifacts

1. Complete the three independently approved 0.14.0 expert runs with
   the new validation and test identity fields. Save their trusted
   report.json, status.txt and best_head.pt. Older reports missing
   the validation digest are not accepted for learned routing.
2. Independently approve and complete the
   [five-way evaluation](ENVIRONMENT_ADDITIONAL_EXPERTS.md), preserving
   its private report/status.
3. Obtain new authorization for this exact router research pilot,
   review the three exact model/source terms, trusted artifacts and
   available Colab units, and provide an approval reference. The
   [router notebook](../notebooks/colab_environment_router.ipynb)
   starts with empty/false approval fields. No pipeline is triggered
   automatically.
4. Supply the original exact EuroSAT archive, the three reviewed
   official weight directories, all three completed expert directories,
   reference directory and trusted repository source. Use reviewed
   Python 3.11+, PyTorch CUDA 2.6+, Pillow, Transformers, safetensors,
   TerraTorch 1.2.5 with TorchGeo 0.8.1, timm 1.0.15 and compatible dependencies already
   present. Environment installation is a separately approved step.
   No network fetch, package setup, mount or retry is automatic.

The report compares the router's accuracy, macro-F1 and cross-entropy
with all five previous aggregate results, plus percentage-point
deltas, aggregate expert counts, validation/CPU routing/test pass
timings and the expert-sample call count. The local router parameter
JSON contains only the 21 learned weights/biases and training-subset
normalization statistics; no general inference interface, pretrained
weights, inputs, spatial outputs, per-sample routes or probabilities
are exported. No credentials or external publication. Hashes identify
artifacts, not their trustworthiness. Only the owner's trusted
locally produced checkpoints are accepted; weights-only loading is
not a guarantee of safety.

The original project code remains Apache-2.0. Review the models'
declared Apache-2.0 terms and training-data provenance, EuroSAT's
terms and underlying Copernicus notice before training or sharing
derived materials; see NOTICE and the prior source proposals. No
weights are included. No runtime compatibility, accuracy, measured
cost or speed advantage has been verified.

For the reported TorchGeo 0.10.1 import failure and the fixed candidate dependency set, see [unified Colab setup](COLAB_SUITE.md). The standalone notebook does not install or download anything.
