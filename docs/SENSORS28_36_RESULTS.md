# Sensors28–36 • private Colab results

[Aggregate export](../results/sensors28_36_summary.json) · [Protocol](FRONTIER.md) · [Follow-up](SENSORS37_45.md)

The export covers 18 models, eight training tasks and six family selections. All six selected reports match the corresponding expert reports exactly. The export contains no weight bytes, training histories or validation rankings. It cannot verify checkpoint integrity. The registry's route_count counts tasks, not families. Percentages below refer to the specified metric.

| Study | Test comparison | Interpretation |
| --- | --- | --- |
| 28–29 | Foreground mIoU for RGB 3.58, thermal 5.25 and paired 8.50 | On matched TUFSeg windows the previous scores were 2.24, 3.83 and 6.16. Fusion improves by 2.34 points over its predecessor but several rare classes still have negligible overlap. Test a multiscale encoder and rare-class sampling separately. |
| 30 | WorldCover mIoU for RGB 31.04, RGB+NIR 38.53 and RGB+NIR+SWIR 41.76 | Additional bands helped in this run. The target is an existing map. |
| 31 | WorldCover mIoU for RGB 29.26, radar 30.59 and RGB+radar 35.58 | Compare within study. The two RGB controls differed despite identical support. Repeat with all nine channels on the same prepared samples. |
| 32 | Point macro F1 for RGB 50.47, ALS 64.19 and combined 63.13 | ALS led. Ground F1 was only 45.6 for ALS. Test gated fusion as a challenger. |
| 33 | Vertical span MAE 1.190 m versus 1.396 m for the training median | A 14.8% error reduction. This is return span estimation, not absolute terrain accuracy. |
| 34 | Cross-scene macro F1 for MLP 14.09 and wide MLP 9.62 | Both failed on trees and roofs. Replace relative channel position with measured wavelengths in a separate label space. |
| 35 | Change IoU for latest image 58.82, pair 50.79 and series 25.21 | The series lost 33.60 points to the latest frame. Inspect individual events and retain the latest-frame baseline. |

Router V11 chose fusion, RGB+NIR+SWIR, ALS, the only height model, MLP and the three-date series. Four of the five competitive choices led on test. The change choice illustrates validation shift. The new router must lock decisions before seeing test scores. No retrospective substitution is a measured router improvement.

These are single-run exploratory results. Reports use the same study definitions as the [source and attribution guide](FRONTIER.md). No release approval is implied.
