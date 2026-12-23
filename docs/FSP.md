# Fusion and Spatial · private Colab queue

[Results and decisions](ROUND_FSP_RENEW28_31_HE.md) | [Aggregate metrics](../results/fsp_summary.json) | [Next detection and tracking experiments](RENEW3235.md)

[CPU preparation](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/fsp_prepare.ipynb) · [L4/A100 queue](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/fsp_queue.ipynb) · [Evaluation policy](NEXT_IMPROVEMENT_SETS.md)

## Inputs and CPU

Keep all weights, results and source images private. Review [Vision3](VISION3.md),
[Champions01](CHAMPIONS.md) and [source notices](THIRD_PARTY_LICENSES.md).
Use the same MyDrive/OpenAerialAI/adaptation-v1 original cache, tracks-v1,
studies-v2 and champions-v1 as Champions01. Keep the two spatial_ms6-champions
runs for 137 and 2026 with prithvi_300-full weights, fit records and labels.
No Atlas results are required. This queue uses fsp-v1 for all new Drive files.

1. Open the CPU notebook. Set SOURCE_AND_WEIGHT_REVIEW to True and
   APPROVED_ACTION to `prepare-fsp`. Run all.
2. After mounting Drive, choose the private file
   `artifacts/fsp-private/fusion-private.zip` on your computer. Alternatively
   place it beforehand at `MyDrive/OpenAerialAI/adaptation-v1/fsp-v1/data/fusion-private.zip`.
   The notebook verifies the three Vision3 checkpoints and the source hashes
   before reusing the bundle. No Kaggle credentials are needed.
3. Wait for **Ready for Fusion and Spatial** and Drive synchronization.
   Preparation reads the original Sen1Floods11 v1.1 hand-labeled lists,
   verifies the SHA-256 of each source against Vision3, aligns Sentinel-1 VV/VH
   and Sentinel-2 RGB/NIR to the reference masks and caches twelve scenes per
   chunk. The original 252/89/90 train/validation/test split is unchanged.
   Unlabeled scenes are omitted from training and counted as unsupported in evaluation. Completed chunks can be reused after a CPU interruption. Spatial checks
   band order, parent digests, validation and test labels, and computes
   normalization statistics exclusively from training images.

If the private archive is missing, run `python tools/pack_fusion.py PATH_TO_VISION3_DATA PATH_TO_VISION3_KAGGLE`
locally on your original Kaggle outputs. It expects the CPU ready.json and
the GPU fusion/{gated,optical,sar} folders. The public repository contains
code and hashes only. The bundle must match the pinned inputs.

## Run and resume

Select a single L4 or A100. Set SOURCE_AND_WEIGHT_REVIEW to True and
APPROVED_ACTION to `fsp`. Leave RUN_ID at `fsp`. Enter the current
UNITS_PER_HOUR and AVAILABLE_UNITS. Set APPROVED_UNITS to cover this
session's rate times MINUTES divided by 60, within the available balance.
Allow 5 to 90 minutes per session. This is a separate session check. It
does not share a cumulative ledger with Atlas, Sensors or Smart.

Run all. Interrupt once and wait for the worker to save and Drive to sync.
On the next session use the same ID, source, data and compatible PyTorch
version. Update the rate when changing GPUs. Only one writer per ID.
Training checkpoints include optimizer, random state, epoch and next batch.
A hard stop can lose recent updates. Loading, unfinished validation and
one unfinished evaluation condition may repeat.

Keep all of `fsp-v1/runs/fsp`, including progress.json, weights.json,
summary.json, all 18 epoch files and five best files. Plan for about 35 GB
of free Drive space for full Prithvi snapshots, temporary optimizer state and
data. Keep the base encoders and the CPU manifest as well. Recreate the
architecture and restore the trainable parameters. For normalized runs apply
the saved training statistics to the input normalization buffers.

## Comparisons

- **Fusion** continues the Vision3 gated expert for six epochs. Training
  randomly removes radar, removes optical or masks the central quarter of
  the optical image. The remaining examples keep both modalities. Compare
  against the original gated, radar and optical experts under conditions
  where their input is available. Report water IoU, mean IoU and paired
  scene changes. Synthetic occlusion is a stress test. It does not label
  real cloud cover. The task is water mapping.
- **Spatial** continues the same two Champions01 Prithvi 300M checkpoints
  for three epochs each with original and training-derived normalization.
  Both variants use the same bands, seed, augmentation and schedule within
  each pair. Compare per-class recall, accuracy, macro F1 and lost or gained
  correct images at native and half linear detail on EuroSATSpatial.
  The earlier 88.78% single run and 85.19% three-seed mean are historical
  context. Use the corresponding restored parent for each paired comparison.
- Validation utility equally weights the mean and worst condition. Test
  results are reported separately. No automatic deployment or ranking.
  These are reused geographic splits and cannot demonstrate generalization
  to new locations by themselves.

Rebuild with `python tools/build_fsp.py`. Run `python -m pytest tests/test_fsp.py`.
