# Sensors04 measured Kaggle results

Both queues completed (13/13 and 11/11). All 24 SHA-256 entries in the exported weight index match the model records in the [aggregate results](../results/sensors04_summary.json). The local export contained the index and reports only. The [next CPU notebook](SENSORS68.md) checks the actual detector files against these hashes before transfer. Original model weights stay private.

The means and sample standard deviations below cover continuation seeds 42, 137 and 2026 on the same test splits. Sensors02 used one seed. Differences are in percentage points. Seed variation does not measure uncertainty on other sites.

| Task | Sensors02 | Sensors04 mean | SD in points | Change |
|---|---:|---:|---:|---:|
| SAR router accuracy | 84.42% | 86.71% | 0.17 | +2.28 |
| Thermal presence router macro AP | 81.15% | 83.47% | 1.50 | +2.33 |
| Crop router accuracy | 71.35% | 71.16% | 0.32 | -0.19 |
| Crop router accuracy on unseen sequences | 68.09% | 67.67% | | -0.42 |
| Thermal box AP50 | | 74.47% | 1.96 | New task |

## Decisions

- SAR residual CNN averaged 84.61% accuracy and the adapted Sentinel-1 MoCo model reached 84.67%, up from 63.93% for the frozen probe. Both contributed to every selected cascade. The 86.71% router result warrants geographic testing. The original split groups identical pixels but nearby sites may cross splits. Routing uses archived predictions and provides no latency estimate.
- Thermal presence reached 83.52% macro AP with the dilated CNN alone, slightly above the router. Keep it as the low-cost comparator. The difference is small relative to variation across seeds.
- Keep the [Sensors02](KAGGLE_RESULTS_SENSORS02.md) temporal router as the reference. The new policy used two or three calls per example without a clear benefit. There were only 14,047 examples with sequences absent from development among 16,800 test cases. Repetitions also exist within splits.
- All three thermal detectors selected the last scheduled epoch (five). Continue each independently, test a larger input and give training images with rare vehicles more exposure. Compare the mean of all runs and use validation for checkpoint selection.

## HIT-UAV test, 579 thermal images

| Category | Image presence AP, router | Box AP50, Faster R-CNN |
|---|---:|---:|
| Person | 97.08% | 87.99% |
| Car | 96.22% | 93.64% |
| Bicycle | 86.82% | 80.49% |
| OtherVehicle | 53.79% | 35.76% |

OtherVehicle box AP50 ranged from 29.63% to 42.30%. This category cannot establish truck-specific performance. Box AP50 uses IoU 0.50 and 101 recall thresholds. The [protocol](SENSORS34.md) omits DontCare boxes. Comparisons to Maps01 require different imagery, labels and IoU conventions. These results do not establish a public ranking.
