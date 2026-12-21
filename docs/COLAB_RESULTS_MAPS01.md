# Maps01 measured results

The private Colab summary records all three stages on NVIDIA L4. The [aggregate results](../results/maps01_summary.json) retain the validation histories, confusion matrices, test metrics and training checkpoint hashes. See [Maps01](MAPS.md) for data terms and preprocessing. The exported summary is the source of these numbers. The original images, detections and model files stay private.

| Task | Test images | Selected epoch | Validation | Test | Main weakness |
|---|---:|---:|---:|---:|---|
| LandCover.ai | 1,602 | 12/12 | 81.08% mIoU | 80.70% mIoU | Roads 59.11% IoU |
| VisDrone test-dev | 1,610 | 6/6 | 14.33% mAP | 11.32% mAP | Trucks 10.79% AP |
| Burn Scars | 120 | 11/18 | 81.82% mIoU | 83.90% mIoU | Burned 71.57% IoU |

## Interpretation

- LandCover.ai pixel accuracy reached 94.62%. The five IoUs were background 91.38%, building 71.91%, woodland 89.25%, water 91.87% and road 59.11%. The model assigned 571,765 true road pixels to background and 265,336 to woodland. Road continuity deserves separate review. The five-class 320-pixel protocol differs from the earlier 224-pixel pilot.
- Detection reached 22.77% AP50, 10.21% AP75 and 19.99% recall at 100 detections. Cars reached 34.56% AP, buses 24.98%, trucks 10.79%, pedestrians 7.74% and bicycles 2.17%. AP summarizes precision and recall across thresholds. It cannot predict the chance of locating a particular truck in a forest. This local COCO-style evaluation uses annotated ignore masks and cannot establish a VisDrone leaderboard ranking.
- Burn Scars reached 96.55% pixel accuracy, aided by 96.23% IoU on unburned pixels. The confusion matrix covers 5,934,801 labeled pixels after excluding ignore regions. Use burned IoU alongside mean IoU.
- Both land and drone peaked at the final scheduled epoch. [Maps02 and Maps03](MAPS23.md) test further training, targeted native crops and stronger road supervision. Reusing these test splits after inspecting the results makes the follow-up exploratory. Confirm improvements on new scenes before making deployment claims.
