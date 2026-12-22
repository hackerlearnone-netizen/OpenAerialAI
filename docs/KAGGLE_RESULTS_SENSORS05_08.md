# Sensors05 through Sensors08 measured results

Both Kaggle queues finished. Sensors05 completed 11 + 10 jobs and Sensors06-08 completed 16 + 14. The [Sensors05 export](../results/sensors05_summary.json) and [Sensors06-08 export](../results/sensors68_summary.json) contain 197 and 423 indexed weight files respectively. All 51 selected-model hashes agree with the corresponding index entries. The local reports did not include the weight bytes. Keep the full private outputs. The follow-up CPU job verifies the parent files it uses.

Means below are over seeds 42, 137 and 2026. Variability between seeds on a common split does not quantify generalization to another site.

## Sensors05

| Family | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| LiDAR | PointNet, validation choice | 87.01% | 62.95% |
| LiDAR | Local CNN | 88.13% | 68.80% |
| LiDAR | Flat MLP | 85.48% | 57.49% |
| PAN | CNN | 68.71% | 68.25% |
| PAN | Residual CNN | 55.56% | 55.13% |
| PAN | Dilated CNN | 65.98% | 65.73% |
| PAN | ResNet18, validation choice | 50.68% | 49.21% |

PointNet averaged 98.17% validation macro F1 but recalled only 20.78% of ground points on MixedConifer. The local CNN retained epoch zero for every seed and recalled 30.48%. Its test advantage is retrospective. Keep it as a reference and evaluate larger neighborhoods with ground recall reported explicitly.

All PAN runs selected ResNet18 on WorldView-3, averaging 98.69% validation macro F1. On WorldView-4 its vegetation recall was 27.23%. Keep the [Sensors03 CNN](KAGGLE_RESULTS_SENSORS03.md) reference (72.81% accuracy, 72.34% macro F1) and measure adaptation on disjoint examples of both sensors. Do not describe a mixed-source split as unseen-sensor generalization.

## Sensors06

| Class | HIT-UAV Sensors04 AP50 | HIT-UAV Sensors06 AP50 | FLIR transfer AP50 |
|---|---:|---:|---:|
| Person | 87.99% | 90.21% | 4.07% |
| Car | 93.64% | 95.29% | 6.58% |
| Bicycle | 80.49% | 86.65% | 0.08% |
| OtherVehicle | 35.76% | 49.17% | Unscored |
| Mean | 74.47% | 80.33% | 3.58% |

The HIT-UAV gain was 5.86 percentage points. Training, resizing and sampling changed together. The FLIR test covered three shared classes across 2,854 frames. Audit labels, image range and box scaling before inferring the cause of the transfer gap. Assess gains on FLIR alongside retention on HIT-UAV.

## Sensors07 and Sensors08

| Evaluation | Best single mean accuracy | Router accuracy (sample SD in points) | Router macro F1 |
|---|---|---:|---:|
| Spatial SAR | ImageNet ResNet18 78.52% | 79.19% (1.00) | 74.93% |
| Unique Crop | Chronos Tiny 61.40% | 65.34% (0.67) | 62.23% |
| Balanced BreizhCrops pilot | Transformer 63.40% | 65.11% (0.11) | 64.45% |

All three SAR policies used ResNet18 and residual CNN on every image. The gain of 0.67 points came with two calls. Compare cheaper backbones and conditional execution. Sensors04 used a different split.

On Crop the combined gain was 3.94 points. On BreizhCrops it was 1.71 points. Chronos encoders were frozen. Investigate partial fine-tuning and access to additional bands. Preserve the unique Crop protocol, including the caveat that class 24 has just one unique test sequence. BreizhCrops was independently trained on a balanced 7,000-parcel subset. Neither is an official leaderboard claim.

See the original [Sensors05](SENSORS05.md) and [Sensors06-08](SENSORS68.md) methods and the [follow-up plan](SENSORS913.md). Repeated inspection of these tests makes subsequent comparisons exploratory.
