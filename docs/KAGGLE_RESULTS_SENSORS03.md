# Sensors03 on Kaggle

Both lanes finished (5/5 and 4/4). The [measured record](../results/sensors03_summary.json) includes all nine model hashes, prediction hashes, class counts, confusion matrices and simulated routing decisions. Each model used seed 42. Test accuracy and macro F1 were reproduced from the exported logits and locally reconstructed split labels. All nine weight and prediction digests matched the run. See the [split definitions and sources](SENSORS34.md).

| Family | Model | Test accuracy | Macro F1 |
|---|---|---:|---:|
| Hyperspectral | MLP | 92.85% | 90.84% |
| | Spectral | 86.68% | 81.53% |
| | Wide | 90.75% | 88.76% |
| | Router (MLP + Wide) | 93.10% | 91.02% |
| LiDAR | PointNet-style (router choice) | 86.98% | 62.79% |
| | Local CNN | 88.13% | 68.80% |
| | Flat MLP | 84.72% | 48.34% |
| PAN | CNN (router choice) | 72.81% | 72.34% |
| | Residual | 55.56% | 55.13% |
| | Dilated | 68.42% | 67.35% |

## What changes next

- On Pavia University the router made 1,131 extra calls for 8,473 pixels and gained 21 correct predictions over the MLP. Keep the MLP as a low-cost baseline. Nearby blocks can be correlated and the small gain needs independent replication.
- On MixedConifer, always predicting other scores 84.54% accuracy. The routed PointNet detected 1,196 of 5,820 ground points (20.55%). The local CNN found 1,774 (30.48%) with 424 false positives versus 278. Its test advantage is retrospective. The validation routing criterion missed this trade-off.
- On WorldView-4 the CNN found 53 of 119 water tiles (44.54%). It called 59 vegetation. Water was the largest training class. Class balance alone may hurt water recall under this sensor shift, so compare per-class recall and a pretrained transfer control.
- [Sensors05](SENSORS05.md) uses validation macro F1 and keeps the parent eligible. The same test sets informed this follow-up design. Treat comparisons as exploratory until evaluated on fresh sites and sensors.
