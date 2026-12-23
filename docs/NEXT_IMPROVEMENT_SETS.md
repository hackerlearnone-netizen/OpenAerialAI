# Improvement sets beyond Sensors55–62

Aim for first place on each relevant public benchmark and continue improving
after reaching it. Compare every eligible input with the incumbent, including
abstentions, missed frames and negative images. Report gains and losses separately
by class, site, sensor and resolution. Investigate regressions before replacement.
Keep the incumbent available. Require independent real low-resolution scenes
and new sites before claiming generalization. Keep models private pending
explicit owner approval.

[Renew18–19 and Sensors55–62 results](ROUND_1819_5562.md) · [Renew24–27](RENEW2427.md) · [Sensors63–70 and Router V17](SENSORS63_70.md)

## Public benchmarks

Start with [VisDrone DET](https://github.com/VisDrone/VisDrone2018-DET-toolkit)
under its official protocol. Songdo, KIOS and local drone subsets cannot establish
a VisDrone ranking. Review terms before use. Run the official evaluator on the
complete required split. Record the rules, leaderboard source and date.

Run `python tools/benchmark_goal.py candidate.json leader.json` with identical
task, dataset_version, split, labels, metric, evaluator, training_rules,
inference_rules and direction (higher or lower). Both files need normalized
score. The leader also needs source (HTTPS) and as_of (YYYY-MM-DD).
This compares supplied scores. Verify the source manually. Only a confirmed
official ranking establishes first place. No external submission is automatic.

## Renew18 and 19

Use the [private dual T4 queue](../notebooks/kaggle_renew1819_queue.ipynb).
Attach the CPU outputs containing renew-data and renew711-data, plus the
completed Renew12-17 output containing person12 and tiny13. Retain the
[source notices](RENEW1217.md). No new CPU downloads are needed. Review
terms, set REVIEWED, disable internet and run both lanes. Default window
is 90 minutes. Interrupt once, save the entire private renew1819 folder and
attach it alongside the original inputs with RESUME_FROM_PRIVATE_OUTPUT
enabled to resume. Interrupted evaluations can repeat. Each lane keeps
four epoch snapshots and the selected validation checkpoint.

Continue KIOS people from person12 and Songdo motorcycles from tiny13.
Draw 40% full-detail frames, 25% focused crops, 25% half-detail and 10%
quarter-detail in expectation. Evaluate the same prepared frames at original,
half and quarter linear detail, restoring grid dimensions after downsampling.
This simulates detail loss. It cannot capture all physical sensor effects.

Compare class AP50 and one-to-one matches at confidence and IoU 0.5. A hit
means at least one matched object for that class. A clean positive frame
requires every instance with no extra predictions for that class. Report
lost and gained frame counts separately, plus total true and false positives.
Any lost hit or clean frame, worse AP, fewer true positives, extra false
positives or missing support flags review. Prefer unflagged validation
epochs, then optimize the weakest AP change with a penalty for lost frames.
Test follows selection. No auto-promotion. Keep per-frame IDs private.

## Subsequent experiments in priority order

| Set | Current reference (%) | Required checks |
|---|---|---|
| Renew20 | Songdo truck AP50 81.62 | Compare class-specific merging with fixed experts on all four classes and scales. |
| Renew21 | HIT thermal car AP50 23.45 | Adapt on grayscale KIOS. Keep all 579 HIT frames external. |
| Renew22 | pNEUMA precision 37.31, recall 40.51 | Replay identical video with the tracker frozen. Count misses and duplicates. |
| Renew23 | End-to-end IDF1 27.27 | Freeze detections. Compare association by motion and appearance, switches and MOTA. |
| Retrieval A and B | Vehicle Re-ID mAP 16.07, visual search mAP 87.10 | Keep IDs separate across splits. Compare identical queries and report lost matches and latency. |
| Maps05 | Drone AP50 25.30, COCO mAP 12.76 | Keep Maps23 as control. Compare overlapping crops and full frames by object size. |
| Maps06 and 07 | LandCover.ai mIoU 32.26, roads 62.84, buildings 73.92, urban land 82.46 | Compare boundary loss and rare-class sampling separately. Report thin roads and small buildings. |
| Champions02 | BigEarthNet v2 macro AP 66.97, macro F1 57.65 | Validate thresholds separately from ranking AP. Check every label across three seeds. |
| Champions03 | Burn mIoU 89.08, change mIoU 82.19 | Test boundary sampling and alignment augmentation on separate datasets. |
| Fusion | Gated mIoU 88.36, optical 88.70 | Evaluate clear, obscured and missing inputs against single sensors. |
| Spatial | MS6 accuracy 88.78 | Compare band normalization on a geographic holdout. Audit other Smart02 panels before retraining. |

[Renew20-23 and Retrieval A/B](RENEW2023.md) share one private dual-T4 queue. [Maps05-07 and Champions02-03](ATLAS.md) share one private Colab queue. [Fusion and Spatial](FSP.md) run in a separate private Colab queue. Keep Kaggle and Colab budgets separate.
Choose on validation and preserve all checkpoints. Confirm on fresh data
before promotion. The repeated private tests are exploratory.

References include private Renew12–17, Vision3 and Vision5–9 summaries,
[Maps and routing](ROUTER8_RESULTS.md), [Smart02](COLAB_RESULTS_SMART02_2026-12-21.md)
and [Champions01](../results/champions01_summary.json).
