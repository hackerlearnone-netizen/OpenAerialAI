# Confirmatory environmental evaluation — v0.12.0

Status: **prepared only, no run**. The [December 19 results](COLAB_RESULTS_2026-12-19.md)
are preserved unchanged, including the reported 36/36 tests and 0.84 Colab
units. The exploratory 180-example comparison found 167 correct predictions
for the fixed triple versus 163 for DINOv2. That is only four additional
correct predictions, not proof of superiority. Separate confusion matrices
cannot reconstruct which individual errors overlap, and lower cross-entropy
does not by itself establish calibration. The old test is now exploratory:
do not use it to tune another model and claim an independent evaluation.

## Preregistered phase

- One fixed holdout of 900 samples (300 each of Forest,
  HerbaceousVegetation and SeaLake), selected with seed 20261219.
- Same exact author EuroSAT RGB ZIP, same 16x16 representation, same
  approved fixed experts, heads, training schedules and probability mixtures.
- Reconstruct the original train/validation/test split with the existing
  reader; verify the original validation and test digests against the
  recorded exploratory run and the newly trained expert reports.
- For selection of the new holdout, exclude every exact coarse tensor in
  all original splits and every exact coarse duplicate selected for the
  holdout, independent of label. No arbitrary imagery or spatial outputs.
- No new fitting or calibration. Three frozen expert heads and the
  preregistered fixed 50/50 dual and equal triple are compared without
  altering their weights. Router architecture and resolution are unchanged.
- Primary contrast: fixed triple versus DINOv2 on paired accuracy.
  Count both correct, only triple correct, only DINO correct and both
  wrong, then report the two-sided exact McNemar/binomial p-value.
  Secondary results (accuracy, Macro-F1, cross-entropy and per-class
  confusion) are descriptive; no multiple-comparison claims. Reference:
  https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/mcnemar.htm
- No per-case predictions, input hashes, or coordinates are published or
  saved. One aggregate holdout digest records exact ordering and content.

This is sample-level disjointness **within the same archive**, not a
geographically independent split. Near duplicates, geographic correlation
or prior pretraining overlap may remain. The exact paired p-value assumes
independent pairs; spatial dependence can make this optimistic. The
primary contrast was chosen based on the previous exploratory result,
so do not generalize beyond the fixed new holdout. Treat the holdout as
consumed once evaluated; do not tune on it. Future geographic evaluation
requires a separately reviewed environmental dataset with suitable
independent grouping and rights, rather than inventing coordinates.

## Run only after approval

The unified Colab notebook includes an optional final phase, gated by
`CONFIRMATORY_APPROVAL` and `CONFIRMATORY_REFERENCE`. Both are blank
by default. It accepts only a freshly completed trusted suite, checks
its artifact metadata and head hashes, and preserves the completed
original suite if the extra stage fails. The distinct phase requires
specific approval of the new holdout and reuse of the freshly trained
heads; no automatic retry. Allow an additional 480 seconds (8 minutes)
beyond the original 50-minute setup/suite cooperative allowance. Actual
Colab charges are separately checked by the owner. No provider billing
cap, automatic upload or runtime deletion.

If no previous trusted heads were retained, a fresh approved suite
is required before confirmation. The summary JSON from the earlier
operator run contains hashes, not model parameters. Do not treat those
hashes as checkpoints.

## Runtime alignment

The operator's report observed Transformers 5.24.1 rather than the
previous untested 4.57.6 pin. Match this reported version in the unified
notebook and update safetensors to 0.8.0, its declared minimum; retain
the working TerraTorch 1.2.5, TorchGeo 0.8.1 and timm 1.0.15 pins and
the candidate other dependencies. Sources:
- https://pypi.org/project/transformers/5.24.1/
- https://github.com/huggingface/transformers/blob/v5.24.1/setup.py
- https://pypi.org/project/safetensors/0.8.0/

The complete new candidate environment is not a reproduced lockfile,
and package compatibility has not been runtime-tested. No tests,
downloads, setup, training, evaluation or cloud jobs were executed
to prepare this release.
