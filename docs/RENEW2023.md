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
