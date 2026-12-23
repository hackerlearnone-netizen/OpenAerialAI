# Renew20-23 and Retrieval A/B

[Private dual-T4 notebook](../notebooks/kaggle_renew2023_queue.ipynb) | [Source](../experiments/renew2023.py) | [Evaluation policy](NEXT_IMPROVEMENT_SETS.md)

## Before starting

Wait for both Renew18-19 fits to finish. Use the version with a final
summary.json and weights.json. A successful Kaggle session can also mean
a clean pause. Keep the same private inputs on every resume. The following
ten Kaggle notebook outputs already include CPU preparation. No downloads
or repeat CPU jobs are required when those outputs are intact.

| Kaggle notebook suffix after openaerialai- | Required directory |
|---|---|
| renew-cpu | renew-data |
| renew711-cpu | renew711-data |
| renew1217-cpu | renew1217-data |
| vehicle-e2e-cpu | vehicle-e2e-data |
| vision59-cpu | vision59-data |
| renew36-t4-x2 | renew36/pyramid |
| vehicle-e2e-t4-x2 | vehicle-e2e/air |
| vision59-t4-x2 | vision59-kaggle/reid/gem and search/dual |
| renew1217-t4-x2 | renew1217/person12, tiny13 and truck14 |
| renew1819-t4-x2 | renew1819/person18 and tiny19 |

If a continuation produced the finished output, use it instead of its original
version. Duplicate input paths fail validation. Use only trusted private outputs.
Keep the [detector](RENEW1217.md), [retrieval](VISION59.md) and [HIT-UAV](RETRAIN.md)
credits and restrictions. VeRi stays in a separate private research experiment.
No retrieval weights enter tracking. Keep data, run logs, indexes, tracks,
predictions and all weights private. No publishing or automatic model promotion.

## Run and resume

1. Import the notebook into a private Kaggle session. Attach the ten outputs,
   disable internet, select two T4s, review source terms and set REVIEWED to True.
   Run all. MINUTES defaults to 90 per session. The two lanes advance independently.
2. Interrupt once and wait for both workers to finish saving, or let the timer
   pause them. Retain the complete /kaggle/working/renew2023 directory as private
   output. A hard stop can lose changes since the last persisted checkpoint.
3. For a new session, attach that one latest partial output as well as the original
   ten inputs and set RESUME_FROM_PRIVATE_OUTPUT to True. Keep the notebook,
   PyTorch and TorchVision versions fixed. The optimizer, permutation, model,
   RNG states and next batch are restored. Validation can repeat. Songdo and
   HIT inference resume by chunk and video inference by frame.
4. Check lane0.json and lane1.json for done equal to 3. Verify summary.json and
   weights.json are present. Preserve 11 epoch files and three best checkpoints.
   The other runs retain decisions, prediction caches and tracks. Parent weights
   remain in the original private inputs.

## Experiments

| Lane | Stage | Comparison |
|---|---|---|
| 0 | 20 | Compare tiny13, truck14, tiny19 and two truck-class substitutions on identical Songdo frames at three detail levels. Keep tiny13 as control. |
| 0 | 22 | Replay pNEUMA with pyramid and tiny19 at fixed 0.5 threshold, 0.45 appearance weight and four hits. Compare false alarms, misses, switches and matched counts per frame. |
| 0 | 23 | Freeze the validation-selected detector from 22. Compare motion only with three appearance weights on the same stored detections. |
| 1 | 21 | Adapt person18 for three epochs on RGB, grayscale and inverted grayscale KIOS images. Audit parking retention and compare car transfer with person12 and person18 on external HIT-UAV test frames. No thermal training or selection on HIT. |
| 1 | A | Continue the Vision59 GeM model on four-image VeRi groups for four epochs with hard negatives, reduced detail and label smoothing. Enforce disjoint vehicle IDs and cross-camera positives. |
| 1 | B | Continue the Vision59 dual encoder on AID for four epochs. Select direct ranking or top-three query expansion on validation. |

Use validation for selection. Read test metrics and retention separately from
selection utility. A/B report lost and gained Rank-1 queries, mAP and Rank-5.
AID is semantic scene search. VeRi measures street-camera retrieval. Neither
establishes aerial identity. Renew21 is a grayscale transfer study. Future
thermal adaptation still needs an independent eligible thermal source.
Repeated private test sets cannot establish public rank.

Rebuild with `python tools/build_renew2023.py`. Run `python -m pytest tests/test_renew2023.py`.

## Completed run

[Aggregate results](../results/renew20_23_summary.json) | [Next queue](RENEW2831.md)

Both lanes reached three completed tasks. The private manifest lists eleven
epoch checkpoints and three best checkpoints. The public summary replaces
hit and clean frame lists with counts and omits individual tracking frame
counts. All AP, rank, IDF1 and MOTA values below are percentages.

### Renew20

| Songdo test, 500 frames | Original AP50 | Half detail | Quarter detail |
|---|---:|---:|---:|
| Tiny13 | 77.45 | 50.04 | 12.86 |
| Truck14 | 76.99 | 51.51 | 14.01 |
| Tiny19 | 77.93 | 73.82 | 57.74 |
| Tiny13 with Truck14 | 77.50 | 50.89 | 12.97 |
| Tiny19 with Truck14 | 77.85 | 63.34 | 46.97 |

Validation retained Tiny13. Tiny19 led test mean AP50 at all three scales,
but triggered retention flags on original frames. Replacing its truck
predictions with Truck14 reduced quarter-detail truck AP from 46.62 to 3.54.
Keep both generations for comparison. Reduced detail is simulated.

### Renew21

On 579 HIT-UAV thermal test frames, car AP50 rose from 29.68 for Person18
to 35.29 for Transfer21. True positives rose from 595 to 736 and false
positives from 1,966 to 2,911. The candidate gained 40 hit frames, lost
15 and lost all four previously clean frames. Parking RGB AP50 moved from
64.43 to 64.53. Retain Transfer21 as a starting point for thermal training
and check false alarms explicitly.

### Renew22 and Renew23

| pNEUMA test | TP | FP | FN | Switches | IDF1 | MOTA |
|---|---:|---:|---:|---:|---:|---:|
| Pyramid | 4407 | 7404 | 6472 | 220 | 27.27 | -29.57 |
| Tiny19 | 5261 | 17930 | 5618 | 360 | 19.38 | -119.76 |

Both use appearance weight 0.45. Keep Pyramid. Tiny19 gained matches but
more than doubled false alarms. Appearance weight 0.70 reduced switches to
210 while IDF1 fell to 27.12. Validation retained 0.45. Prioritize detection
confidence calibration before changing association again.

### Retrieval

| Validation-selected variant evaluated on test | mAP before / after | Rank-1 before / after | Rank-5 before / after | Rank-1 gained / lost |
|---|---:|---:|---:|---:|
| A, VeRi direct, 200 queries | 16.07 / 16.83 | 22 / 21.5 | 44.5 / 45 | 12 / 13 |
| B, AID expanded, 1000 queries | 87.10 / 90.56 | 90.9 / 92.8 | 95.2 / 94.9 | 35 / 16 |

Keep both under review. AID measures scene retrieval. VeRi uses street
cameras. Neither establishes aerial identity tracking. Test panels have
been inspected repeatedly and do not support a public ranking.
