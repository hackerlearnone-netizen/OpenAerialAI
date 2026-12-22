# Sensors14 through Sensors17 measured results

The [aggregate export](../results/sensors14_17_summary.json) records 18 + 18 completed jobs on Kaggle T4 x2. The CPU manifest hash matches the training identity. All 36 selected model digests match the 360-entry weight index, which also lists 324 epoch snapshots. The local export lacked weight bytes. Keep both original private outputs.

## Router V4 on the test splits

Values are means of percentages across seeds 42, 137 and 2026. Coverage is the proportion receiving a prediction after shift and confidence filtering. The first two metrics include every test example. Scores after filtering describe the accepted subset only.

| Study | Accuracy | Macro F1 | Coverage | Accepted accuracy | Accepted macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 14 BreizhCrops FRH04 | 82.38 | 76.77 | 92.98 | 84.39 | 77.99 |
| 15 PAN unseen sensors | 79.94 | 73.02 | 67.98 | 91.88 | 87.75 |
| 16 LiDAR Washington | 49.73 | 48.72 | 59.50 | 57.14 | 55.60 |
| 17 SAR water chips | 93.01 | 89.26 | 90.86 | 95.26 | 91.60 |

## Decisions

- **14**. Across 23,656 parcels the TCN achieved 76.56 macro F1, GRU 76.18 and hybrid 76.38. The router chose TCN alone twice. Its 0.21 point average gain over TCN is smaller than the 0.81 point router sample SD. Keep TCN as a simple reference. Rotate the held-out region and report rare-class support separately.
- **15**. Raw CNN led with 73.02 macro F1 versus contrast 72.71 and dilated 69.86. All router policies used raw alone. Accuracy was 81.15 on GF1, 66.31 on IN and 86.99 on WV2. Urban recall was only 42.76 across the 560 test tiles. Mixed-sensor results from Sensors11 are a different protocol. Test intensity normalization and weighted learning with IN held aside.
- **16**. Multiscale led with 54.30 macro F1 and 61.92 ground recall. Point scored 51.26 macro F1 and attention 44.90. V4 switched experts across seeds and recovered only 43.45% of ground points on average. Even the best single accuracy (54.51%) was below always predicting other (58.37%). Ground prevalence changed from 18.66% in training to 41.63% in testing. Do not promote this router. Check density and local geometry before adding capacity.
- **17**. Among 4,743 chips, 995 contained at least 10% water. ImageNet ResNet18 scored 89.00 macro F1, tuned MoCo 88.37 and frozen MoCo 85.81. V4 led by 0.26 points with 80.74% water recall. Pakistan accuracy was 68.82% on 248 chips. Validate positive-class IoU on actual masks before claiming water mapping capability.

Three seeds share the same test inputs. The filter can improve accepted accuracy while rejecting useful cases. V4 calibration used samples that also participated in checkpoint selection. [Sensors18–22](SENSORS1822.md) separates these roles and reports coverage by true class. Follow-up studies reuse some inspected data and remain exploratory. No official ranking is implied.

See [the original protocol](SENSORS1417.md) and [the historical model catalog](../results/model_registry.json).
