# Sensors46–54 · private Colab results

[Aggregate export](../results/sensors46_54_summary.json) · [Training protocol](SENSORS46_54.md) · [Next experiments](SENSORS55_62.md)

All nine stages are present. All ten reported choices match the frozen V15 registry. **Three of ten panels reached the 50% floor** with V15. Four panels had at least one individual expert at or above 50%. A panel measures the indicated full-coverage metric. These are correlated panels, not independent trials.

| Panel | Metric | V15 action | V15 % | Highest observed % | Shortfall to 50 in points |
| --- | --- | --- | ---: | --- | ---: |
| Urban repeated | Foreground mIoU | Mean | 9.71 | 47-rare 9.93 | 40.29 |
| Urban KA_01 | Foreground mIoU | Mean | 8.24 | 47-rare 8.93 | 41.76 |
| Urban MU_18 | Foreground mIoU | Mean | 9.90 | 47-rare 10.48 | 40.10 |
| WorldCover repeated | mIoU | 48-gate | 46.13 | 48-gate 46.13 | 3.87 |
| WorldCover second pair | mIoU | 48-gate | 49.19 | 48-gate 49.19 | 0.81 |
| WorldCover N48E016 and N50E014 | mIoU | 48-gate | 51.28 | 39-all 53.82 | 0 |
| Forest LOW | Macro F1 | 49-local | 64.17 | Mean 64.25 | 0 |
| Brussels | Macro F1 | 41-nm | 58.46 | 50-jitter 59.47 | 0 |
| Washington DC | Macro F1 | Mean | 29.74 | 50-control 40.40 | 20.26 |
| Landsat | Change IoU | 43-transformer | 30.09 | 42-siamese 69.23 | 19.91 |

## Decisions for the next round

- **Urban.** The rare-class model led on all three panels. Even that model scored zero IoU for two supported foreground classes on the repeated flights. The 50% goal here needs substantial gains. Test a transformer encoder, targeted crops and multi-scale training.
- **WorldCover.** Gating won two panels and trailed nine-channel fusion by 2.54 points on new geography. Expand training geography and keep another four tiles held out. These scores measure agreement with a map.
- **Forest.** Adding neighborhood statistics improved ground F1 to 47.4%, still below the floor. The pooled F1 gain from ensembling over the previous 32-als was about 0.05 points. Test direct point neighborhoods.
- **Spectra.** The five-material wavelength and four-class relative-band tasks have different labels and cannot share a leaderboard. On Washington DC, the transfer recipe lost to its control by 18.57 points. Retain that control.
- **Change.** On the second event fold the transformer reached 19.74% and the Siamese model 0.15%. On final test their ordering reversed. Changed pixels account for 5,339 of 111,133 validation pixels (4.80%) and 134,775 of 253,878 test pixels (53.09%). This distribution shift is one plausible contributor. The test gap of 39.15 points is a routing failure. Keep the Siamese expert and evaluate per event on a separate flood collection.
- **Routing.** On the seven common panels, V15 improved over V13 on five and tied on two. V15 led its candidate set on two of ten panels. A retrospective winner gives a diagnostic comparison only. The next report must show a fixed expert, V15 and V16 on the same inputs, with regressions reported even above 50%.

The summary contains no model parameters and does not certify the original checkpoints. No production promotion or public release is authorized.
