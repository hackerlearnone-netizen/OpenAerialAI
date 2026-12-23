# Maps05–07 and Champions02–03 on Colab

[Completed results and decisions](ROUND_ATLAS_V17.md) | [Next experiments](ROUTER_V18.md)

[CPU preparation](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/atlas_prepare.ipynb) · [L4/A100 queue](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/atlas_queue.ipynb) · [Evaluation policy](NEXT_IMPROVEMENT_SETS.md)

Use the original private Drive. No public upload or registry promotion is part of
this experiment. Review the [Maps](MAPS.md), [Maps04](MAPS04.md),
[Champions](CHAMPIONS.md), [Sensors37–45](SENSORS37_45.md) and
[third-party](THIRD_PARTY_LICENSES.md) notices. Keep the source data, weights,
predictions and outputs private.

## Run

1. Set Colab to CPU. In the preparation notebook set SOURCE_AND_WEIGHT_REVIEW
   to True and APPROVED_ACTION to `prepare-atlas`. Run all. It verifies cached
   split manifests, training crops, data and parent weights, restores models on
   CPU and writes a new manifest. Wait for **Ready for Atlas** and Drive sync.
   Keep the original directories in place. No new dataset download is needed.
2. Open the GPU notebook on one L4 or A100. Set SOURCE_AND_WEIGHT_REVIEW to
   True, APPROVED_ACTION to `atlas`, and retain RUN_ID `atlas`. Copy the current
   consumption rate into UNITS_PER_HOUR and the balance into AVAILABLE_UNITS.
   Set APPROVED_UNITS to the allowance for this session, at least the hourly
   rate times MINUTES divided by 60 and no more than the balance. This is a
   per-session check, independent of the Smart and sensor ledgers. Allow 5–90
   minutes per session. The default 90 minutes includes setup and a save margin.
   The complete queue may span multiple sessions.
3. Run all. To pause, interrupt once and wait for the worker to save, Drive
   to synchronize and the runtime to disconnect. Reopen the same GPU notebook
   with the same ID, code, inputs and compatible PyTorch version. Update the
   rate when switching GPUs. Never run two writers on the same ID.
4. Check `MyDrive/OpenAerialAI/adaptation-v1/atlas-v1/runs/atlas/progress.json`
   for complete. Keep the whole folder. Only the final summary.json is needed
   for reviewing results. The private error.log captures worker failures.

## Required prior files

Under MyDrive/OpenAerialAI/adaptation-v1 retain the existing cache, hl-v1,
studies-v2, maps-v1/data, maps23-v1/data and runs/maps23, maps04-v1/data
and runs/maps04, champions-v1/data and runs/champions01. Keep the original
pretrained encoders. Champions01 stored the two new seeds 137 and 2026.
Smart02 seed 42 has no saved trained model for these tasks. No seed-42
continuation or three-seed claim is made here.

Under MyDrive/OpenAerialAI/sensors-next keep the complete Sensors28–36 and
37–45 runs, including change split tensors and the 42-siamese checkpoint.
CPU preparation lists missing parent paths before GPU time is spent.
A summary alone cannot reconstruct a missing checkpoint.

## Queue and interpretation

| Stage | Parent | Test |
|---|---|---|
| Maps05 | Maps23 drone | Four epochs using original frames and overlapping training crops, including reduced-detail crops. Compare the parent, the new full-frame detector and the new detector with four extra overlapping views and class-aware NMS. |
| Maps06 | Champions01 land large-full, 137 | Three epochs on LandCover.ai with class weighting and mixed detail. |
| Maps07 | Maps04 land | Three epochs with additional loss on boundaries, reporting per-class IoU including roads and buildings. |
| Champions02 | BigEarthNet v2 large-LoRA, 137 and 2026 | Three epochs per seed with positive-label reweighting. Compare macro AP, F1 at 0.5 and validation-calibrated F1. |
| Champions03 | Burn Prithvi 300M full, 137 and 2026 | Three epochs per seed with extra loss on boundaries. |
| Champions03 change | Sensors42 Siamese | Three epochs on paired Landsat imagery. Perturb the earlier view during training and select by change IoU. |

The two land segmentation panels use different image pipelines. Compare each
run against its own parent on the same inputs. The change study uses the
Sensors split and cannot be ranked against a different change dataset.
Select checkpoints and policies using validation only. Report original and
half-linear-detail tests separately. Simulated detail loss cannot establish
generalization to real low-resolution sensors. Review lower per-image pixel
or label accuracy, fewer matched objects, and class regressions. Detection
matches use confidence and IoU of 0.5. COCO mAP uses its own score sweep.
A validation winner can still regress. No automatic replacement occurs.

## Storage and recovery

Plan for roughly 30 GB of free Drive space including temporary checkpoints.
Actual storage depends on the backbones and optimizer state. Keep all 25 epoch
snapshots and eight best snapshots plus weights.json. The detector saves full
state. Other fits save every trainable parameter. Recreate the matching parent
with atlas.architecture before restoring those parameters, especially for LoRA.
Periodic resume.pt files retain optimizer state, RNG and the next batch.
A forced disconnect can lose changes since the last checkpoint. Loading,
incomplete validation, CPU checks and partial evaluations can repeat.
Completed results and checkpoint digests are checked on resume.

Rebuild both notebooks using `python tools/build_atlas.py`.
Run `python -m pytest tests/test_atlas.py`.
