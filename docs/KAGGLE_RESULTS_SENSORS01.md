# Sensors01 on Kaggle

The two workers completed 5/5 and 4/4 fits. All nine SHA-256 values matched the downloaded best checkpoints. The [public summary](../results/sensors01_summary.json) contains metrics, weight digests and input identifiers. Data and checkpoints remain private. See the [split definitions](SENSORS.md). Each fit used seed 42 for 12 epochs. Selection used minimum validation loss.

| SAR expert | Best epoch | Accuracy | Macro F1 |
|---|---:|---:|---:|
| CNN (selected) | 12 | 79.91% | 78.51% |
| Residual CNN | 11 | 79.73% | 78.79% |
| Dilated CNN | 12 | 79.62% | 79.17% |

CNN led by accuracy, while the dilated model had the best macro F1. The accuracy spread was under 0.30 percentage points on 2,703 images. This internal split does not establish performance in new geographic regions.

| Thermal expert | Best epoch | Macro AP | Person AP | Car AP | Bicycle AP | OtherVehicle AP |
|---|---:|---:|---:|---:|---:|---:|
| Dilated CNN (selected) | 12 | 63.94% | 95.83% | 90.44% | 56.69% | 12.81% |
| CNN | 10 | 63.20% | 95.35% | 91.20% | 53.84% | 12.41% |
| Residual CNN | 11 | 59.39% | 94.17% | 88.47% | 40.18% | 14.73% |

These are image-level presence scores on 579 thermal images. The model does not localize objects. Bicycle and OtherVehicle are the main weaknesses. Report per-class changes alongside macro AP when evaluating reweighting.

| Temporal expert | Best epoch | Accuracy | Macro F1 | Unseen sequence accuracy |
|---|---:|---:|---:|---:|
| Conv1D (selected) | 12 | 66.84% | 65.95% | 63.71% |
| Transformer | 12 | 63.47% | 61.58% | 59.41% |
| Bidirectional GRU | 12 | 57.01% | 55.58% | 53.30% |

Of the 16,800 Crop test sequences, 14,047 had no exact match in training or validation. Conv1D lost 3.13 percentage points on that subset and still led. The task classifies land cover from a time series at one location.

All three validation winners reached minimum validation loss at epoch 12. This motivates a longer run with early stopping. Improvement is uncertain. The same seed and known test splits make these exploratory results. [Sensors02](SENSORS02.md) uses the original fitted states as initial candidates.
