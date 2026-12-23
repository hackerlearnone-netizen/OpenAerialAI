# Atlas, Sensors63-70 and Renew24-27

[Comparison in Hebrew](WORLD_BENCHMARKS_HE.md) | [Next experiments](ROUTER_V18.md)

Percentages use each run's own control. Values in the accompanying JSON
are fractions or counts. These are repeated research tests. All candidates
remain private and under review.

## Atlas

[Aggregate export](../results/atlas_summary.json) | [Protocol](ATLAS.md)

| Maps05 test-dev | mAP | AP50 | Truck AP | False positives | Frames with fewer matches |
|---|---:|---:|---:|---:|---:|
| Maps23 replay | 12.75 | 25.30 | 14.21 | 18,007 | 0 |
| Full candidate | 12.39 | 24.48 | 14.02 | 23,909 | 325 |
| Full plus four windows | 14.24 | 27.56 | 16.11 | 44,737 | 24 |

Confidence and match IoU are 0.50 for counts. The combined variant
lost matches on ten validation frames and regressed on awning-tricycle.
Validation retained the control. At half detail mAP rose from 10.07 to
10.42 with combined views. Preserve the original detector. Investigate
duplicate detections before promotion. VisArena uses a separate ontology,
unmasked frames and its own evaluation pipeline.

| Model | Metric | Control | Candidate | Half detail control / candidate | Worse / better images |
|---|---|---:|---:|---:|---:|
| Maps06 | land mIoU | 31.19 | 34.98 | 30.03 / 34.20 | 1 / 5 of 15 |
| Maps07 | land mIoU | 82.46 | 81.87 | 75.02 / 79.57 | 712 / 636 of 1602 |
| Champions02 seed 137 | BigEarthNet macro AP | 66.99 | 68.08 | 63.22 / 66.61 | 663 / 721 of 4000 |
| Champions02 seed 2026 | BigEarthNet macro AP | 66.36 | 68.57 | 63.38 / 66.78 | 719 / 736 of 4000 |
| Champions03 seed 137 | burn mIoU | 88.87 | 89.59 | 87.41 / 89.61 | 33 / 86 of 120 |
| Champions03 seed 2026 | burn mIoU | 88.85 | 90.27 | 87.92 / 90.04 | 27 / 91 of 120 |
| Champions03 change | Landsat mIoU | 65.05 | 71.24 | 62.51 / 67.99 | 2 / 14 of 22 |

The land pipelines differ. Retain Maps04 at original resolution. For both
Champions tasks the two-seed mean improved (66.68 to 68.33 macro AP and
88.86 to 89.93 burn mIoU). The strongest single seed cannot establish a
world ranking. Positive change IoU moved from 69.00 to 73.18 on test,
despite no validation gain. Require independent events. Per-image counts
use the original Atlas audit and exclude ties.

## Sensors63-70

[Aggregate export](../results/sensors63_70_summary.json) | [Protocol](SENSORS63_70.md)

Stages 63-69 produced eight validation results. The JSON keys 63 through
69 contain validation scores only. V17 retained V16 for urban, world,
forest, spectra, hyper, change and flood. All 13 test panels tied and
zero evaluated rows gained or lost correct predictions. WorldCover locked
remained 51.57 mIoU, urban external 6.53 foreground mIoU, general change
30.09 and flood 6.58 positive IoU. V17 nominated a single global challenger
before performing checks. The summary cannot identify the exact vetoes.
V18 logs them and tests selective replacement within a family.

## Renew24-27

[Aggregate export](../results/renew24_27_summary.json) | [Protocol](RENEW2427.md)

| AP50 on same frames | Original | Half | Quarter |
|---|---:|---:|---:|
| KIOS Person18 | 64.43 | 58.12 | 45.69 |
| Renew24 and 25 on KIOS | 64.43 | 58.12 | 45.69 |
| Person26 | 66.98 | 62.51 | 49.39 |
| Songdo Tiny19 | 77.93 | 73.82 | 57.74 |
| Renew24 and 25 on Songdo | 77.55 | 73.82 | 57.74 |
| Tiny27 | 78.47 | 74.81 | 59.43 |

The two routing policies tied and did not improve on the newer parent.
Both continuations raised mean AP50 at each simulated detail level.
At native input, Person26 increased person TP from 1,489 to 1,719 but FP
from 917 to 958. Tiny27 gained four motorcycle hit frames and lost six.
Truck hit frames gained seven and lost four. Preserve both parents and
measure per-object retention before deployment. The VisArena run in
progress uses the original parents, so these results do not change its inputs.
