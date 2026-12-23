# Sensors37–45 • Colab results

[Aggregate export](../results/sensors37_45_summary.json) · [Protocol](SENSORS37_45.md) · [Next experiment](SENSORS46_54.md)

All nine stages are present. The selected names in all seven benchmark reports agree with the V13 registry. Each row compares full coverage scores in percent. The seven reports cover five families. They are correlated, so a win count is descriptive.

| Evaluation | V13 choice | Selected | Best observed |
| --- | --- | ---: | --- |
| TUFSeg repeated flights, foreground mIoU | 38-balanced | 6.17 | 37-unet 6.46 |
| TUFSeg KA_01, foreground mIoU | 38-balanced | 5.45 | 38-balanced 5.45 |
| WorldCover repeated region, mIoU | 39-all | 41.39 | 39-optical 42.18 |
| WorldCover two added regions, pooled mIoU | 39-all | 46.96 | 39-all 46.96 |
| Forest LOW, macro F1 | 40-gated | 63.30 | 40-als 63.48 |
| Brussels APEX, macro F1 | 41-nm | 58.46 | 41-nm 58.46 |
| Landsat change, foreground IoU | 43-transformer | 30.09 | 42-siamese 69.23 |

V13 picked the top candidate on three of seven panels. For change, the validation IoU of the transformer was 5.64%, versus 5.14% for the latest image and 4.97% for the Siamese network. All three scored zero on Big Sur. The worst-event term therefore could not distinguish them. On test the latest frame scored 65.75% pooled but zero on Santa Lucia. The Siamese model reached 70.20% on Camp Fire and 40.97% on Santa Lucia. Its pooled advantage over the actual V13 choice was 39.15 percentage points. This motivates event-blocked evaluation. A retrospective winner is not the deployed score.

On KA_01 rare-window sampling beat the plain U-Net by 2.24 points. Both lagged the earlier 8.50% on the repeated flights. The earlier ALS score of 64.19% also remains unbeaten. The radar channels helped on the two newly evaluated WorldCover tiles but lost on the repeated tile. The Brussels result reproduces the CPU pilot on the same samples. Band-index interpolation reached 29.75%. Confidence filtering reduced the wavelength score to 55.58% at 61.78% coverage. Keep full coverage as the primary metric.

No inference about global ranking, production performance or licensing follows. The aggregate file does not include model parameters or prove checkpoint integrity.
