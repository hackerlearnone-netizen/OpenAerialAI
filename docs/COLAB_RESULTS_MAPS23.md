# Maps23 measured results

The [aggregate report](../results/maps23_summary.json) comes from the completed private L4 run. It includes checkpoint hashes, validation histories, test metrics and changes from [Maps01](COLAB_RESULTS_MAPS01.md). Images, predictions, batch probes and weights remain private. The report records the final attempt for each stage, so its timings do not measure total cost.

| Held-out metric | Maps01 | Maps23 | Change in percentage points |
|---|---:|---:|---:|
| VisDrone mAP | 11.32% | 12.76% | +1.44 |
| AP50 | 22.77% | 25.30% | +2.53 |
| AP75 | 10.21% | 11.72% | +1.51 |
| Recall at 100 | 19.99% | 21.96% | +1.97 |
| Truck AP | 10.79% | 14.25% | +3.46 |
| Bus AP | 24.98% | 28.83% | +3.84 |
| Bicycle AP | 2.17% | 1.92% | -0.25 |
| LandCover.ai mean IoU | 80.70% | 81.89% | +1.18 |
| Road IoU | 59.11% | 61.45% | +2.34 |
| Burn Scars mean IoU | 83.90% | 83.90% | 0.00 |

Changes use unrounded values. All three stages used the [Maps23 protocol](MAPS23.md).

## Decisions

- The detector peaked at epoch 3 of 4 with 16.55% validation mAP. On 1,610 test-dev frames nine of ten categories improved. Bicycles regressed. Truck AP remains low. Native training crops and additional updates changed together, so their effects cannot be separated. The local evaluation uses ignore masks and cannot establish a leaderboard rank or performance in forests.
- Land mapping peaked at epoch 6 of 6 with 82.36% validation mIoU. All five test classes improved on 1,602 images. Road pixels confused with background still numbered 621,798. Continue from epoch six and monitor all classes alongside road IoU.
- All six new burn epochs scored below the imported validation mIoU of 81.82%. Epoch zero was retained, reproducing the baseline on 120 test images. Keep that checkpoint and omit further burn training in Maps04.

The [Maps04 study](MAPS04.md) uses smaller learning rates and more frequent exposure to selected training examples. The follow-up is exploratory because test results informed the design. Confirm gains on fresh scenes before deployment.
