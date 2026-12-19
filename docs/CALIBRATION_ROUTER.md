# Calibration and correctness-supervised router pilot — v0.13.0

Status: prepared, unexecuted. The measured [December 19 report](COLAB_RESULTS_2026-12-19.md)
is preserved exactly. The original top-1 router selected MobileNetV3 for
164/180 samples, DINOv2 for 16 and TerraMind for none; its macro F1
(0.862) was below the fixed triple (0.928). The prior router's oracle
target was largest true-class log probability, not expert correctness.
Different confidence scales may contribute to its behavior, but the
existing aggregate data do not establish causality or calibration.

## Fixed data and separation

The experiment is only for the existing three coarse 16x16 natural-cover
classes (Forest, HerbaceousVegetation, SeaLake) from the original,
checksum-verified EuroSAT RGB ZIP. All original train/validation/test
content and the reserved v0.12 confirmatory holdout are excluded by exact
coarse tensor identity, irrespective of whether the holdout is run.
The new partitions use seed 20261220, balanced classes and no exact
coarse duplicates between any partitions:

| Partition | Per class | Total | Used for |
|---|---:|---:|---|
| Calibration | 100 | 300 | Fit one positive temperature per frozen expert |
| Router train | 150 | 450 | Fit small correctness-supervised gates |
| Router development | 60 | 180 | Select gate epoch; never touch final test |
| New test | 300 | 900 | One final aggregate comparison only |

The split identity and all source/head hashes remain checked. This is
sample-level separation in one archive, not independent geography;
near duplicates and spatial dependence may remain. After evaluation,
treat the final test as consumed; do not use it to tune another gate.
No change to imagery resolution, labels, architecture or expert weights.

## Methods

1. **Temperature scaling:** fit one scalar per frozen expert on the
   calibration-only set, using a preregistered positive grid
   (0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 3, 4), choosing minimum NLL.
   The identity is present and preferred for exact ties. Scaling can
   alter confidence, not the individual expert's class argmax; it is
   not guaranteed to improve new-sample calibration or mixture accuracy.
   Source: Guo et al., *On Calibration of Modern Neural Networks* (ICML
   2017), https://proceedings.mlr.press/v70/guo17a.html.
2. **Correctness-supervised top-1:** train a 21-parameter linear gate on
   the same six global channel means and standard deviations as before.
   All expert choices that predict the right class are positive targets;
   ties are not broken by confidence, and all-wrong examples are valid.
   Use binary cross entropy on the three correctness indicators.
3. **Correctness-supervised top-2:** use an independent 21-parameter
   gate over the three fixed expert pairs. On training and development,
   targets indicate whether each calibrated equal-weight pair would
   correctly classify the sample. At final evaluation, choose the pair
   before evaluating any expert and only execute its two members.
4. Both gates use the fixed 40-epoch AdamW schedule. Normalize features
   using only router-training data; select epoch by development routed
   accuracy, then BCE, then earliest epoch. No forced equal routing.
   Dominance of a single expert/pair remains possible and is reported.

## Outputs

One new fixed test, compared with:
- All three individual experts before and after temperature scaling.
- Uncalibrated equal-weight triple (the original dense control).
- Calibrated equal-weight triple.
- Original top-1 gate replay, using the trusted same-suite gate
  parameters and dense test scores for accuracy-only comparison.
- Learned calibrated top-1 and learned calibrated top-2, with actual
  conditional passes and aggregate counts. They execute exactly one or
  two expert-sample calls respectively, versus three for dense.

The primary comparison is calibrated top-2 vs original fixed triple:
report paired counts and the exact two-sided McNemar p-value.
Other comparisons are descriptive. Spatial correlation can violate
the independence assumption of the exact paired test. Report accuracy,
Macro-F1, cross-entropy, multiclass Brier score (sum across classes),
10-bin expected calibration error, aggregate route frequencies and
expert load/pass timings. Pass timings include model loading but exclude
gate/fusion overhead; they do not establish production latency or
billable savings. The replay is not a measured sparse pass.

Only report-level metrics, temperatures, selected epochs, aggregate
learning histories, counts and split/head hashes are saved. No
per-image predictions, locations, routes, embeddings or new gate
weights are exported. No deployment or operational-use interface.

## Approval and runtime

The unified Colab notebook includes the optional extra study.
`CALIBRATION_ROUTER_APPROVAL` and `CALIBRATION_ROUTER_REFERENCE` are
blank by default. Obtain explicit specific approval of these experiments,
the fresh holdout and verified same-suite reuse, sources and terms,
and owner-reviewed units before running. The runner accepts only a
completed trusted original suite (including its original router), with
matching source and heads; previous summary JSON hashes alone cannot
serve as checkpoints. The new module has no automatic downloads or
training of any backbone/head, retries, upload or deployment. The
same previously prepared dependency set is used, not newly tested.

Additional application allowance: 720 seconds (12 minutes). With setup
and original suite: 62 minutes; if the v0.12 confirmation is approved
too: 70 minutes. These are cooperative allowances/child timeout bounds,
not provider billing caps. The original seven-stage suite and optional
confirmation are preserved if the subsequent phase fails, but no
automatic restart or retry is allowed. No experiments, cloud jobs,
model/data downloads, installations or tests were executed in the
preparation of v0.13.0.
