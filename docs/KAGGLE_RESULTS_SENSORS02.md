# Sensors02 measured Kaggle results

Both T4 workers completed 5/5 jobs. All ten fitted weight files and the frozen SAR backbone matched the SHA-256 index. The [public results](../results/sensors02_summary.json) include each expert, parent identity, chosen and last epochs, routing calls, thresholds and metrics. Private weights and predictions are excluded. See [Sensors01](KAGGLE_RESULTS_SENSORS01.md) and the [continuation protocol](SENSORS02.md).

| Task and metric | Sensors01 selected | Sensors02 selected single | Sensors02 router | Router change in percentage points |
|---|---:|---:|---:|---:|
| SAR accuracy | 79.91% | 84.42% residual CNN | 84.42% | +4.51 |
| Thermal macro AP | 63.94% | 81.15% dilated CNN | 81.15% | +17.21 |
| Crop accuracy | 66.84% | 69.54% Transformer | 71.35% | +4.51 |
| Crop unseen accuracy | 63.71% | 66.36% Transformer | 68.09% | +4.39 |

## SAR

On 2,703 images the router called the CNN and residual model for every image and the dilated model for 1,506. The residual CNN alone reached the same accuracy with slightly higher macro F1 (83.80% versus 83.72%). Prefer this single expert for an efficiency baseline. The frozen MoCo probe reached 63.93% accuracy. That experiment trained a linear head only. Sensors04 tests adaptation of the backbone.

## Thermal presence

| Label | Sensors01 AP | Sensors02 AP |
|---|---:|---:|
| Person | 95.83% | 96.97% |
| Car | 90.44% | 95.60% |
| Bicycle | 56.69% | 81.23% |
| OtherVehicle | 12.81% | 50.79% |

The router retained the dilated CNN alone on all 579 test frames. OtherVehicle remains the weakest class despite a gain of 37.98 points. More training and class weighting changed together. This run cannot attribute the improvement to either intervention alone. Image-level AP does not establish localization performance.

## Temporal land cover

Conv1D and Transformer ran on all 16,800 examples. Their average beat the selected single by 1.80 points. On 14,047 sequences with no exact match in development data the gain over the selected single was 1.73 points. This is an ensemble with two calls per example. Report that cost alongside accuracy.

## Limits

The three original CNN thermal fits, SAR residual and MoCo, and temporal GRU and Transformer reached the epoch cap. Several had already peaked before epoch 40. The results use a single seed, reused public splits and simulated routing. [Sensors04](SENSORS34.md) measures variation across three continuation seeds and adds thermal bounding boxes.
