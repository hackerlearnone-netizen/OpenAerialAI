# Sensors10 through Sensors13 on two Kaggle T4s

The [machine-readable results](../results/sensors10_13_summary.json) cover 23 + 22 completed jobs across seeds 42, 137 and 2026. The private export contains a digest index for 414 epoch snapshots and 45 selected models. All 45 selected hashes match the reported runs. This checks consistency of the exported metadata. The weights themselves were unavailable for an independent byte check. Sensors09 was excluded.

## Test performance

All columns are percentages. Router SD is the sample standard deviation across seeds in percentage points. Each specialist entry is mean macro-F1.

| Study | Specialists | Router V3 accuracy | Router V3 macro-F1 | Router SD |
| --- | --- | ---: | ---: | ---: |
| 10 LiDAR | Point 59.14, multiscale 58.32, attention 65.92 | 85.24 | 51.27 | 6.30 |
| 11 PAN | Raw 91.83, contrast 86.57, dilated 87.99 | 94.08 | 93.72 | 0.06 |
| 12 EuroSAT-SAR | ResNet18 74.48, MobileNet 69.15, EfficientNet 73.68 | 80.12 | 75.81 | 0.73 |
| 13 crop NDVI | TCN 58.28, Chronos Tiny 59.21, Small 59.82 | 65.18 | 61.63 | 0.81 |
| 13 crop ten bands | TCN 78.44, Chronos Tiny 55.67, Small 57.66 | 78.54 | 78.44 | 1.06 |

## Decisions

- **LiDAR**. Validation macro-F1 near 99% failed to predict transfer to MixedConifer. Attention had 87.67% accuracy and only 26.96% ground recall, ranging from 15.48% to 44.86%. Keep the earlier local CNN reference at 68.80% macro-F1 and 30.48% ground recall. Reject V3 here and test separate sites for training, validation and evaluation.
- **PAN**. Routing gained 1.89 points over raw. Both WV3 and WV4 were seen during fitting. The unseen-sensor question remains open, and the split differs from Sensors05.
- **SAR**. Routing gained 1.33 points over ResNet18 and 0.88 over the earlier 74.93 reference. All three policies started with ResNet18 and made 1,288, 1,559 and 1,839 second calls per 5,400 examples. Verify transfer to water detection.
- **Crops**. The NDVI router remained below the earlier 62.23. All multispectral policies chose TCN alone. Use this simple model as the geographic baseline. The change in inputs, models and sampling prevents interpreting the gap as a causal gain from extra bands.

These are exploratory results on reused benchmarks. They support no external leaderboard ranking. See the [next protocol](SENSORS1417.md) and [original queue](SENSORS913.md).
