# Vision4b and Sensors09 measured results

## Vision4b

[Aggregate results and digest index](../results/vision4_summary.json) · [Original protocol](VISION4.md)

Both T4 lanes finished, 5 + 4 jobs. The corrected preparation removed one duplicate scene, leaving 1,259 training images and 420 images per evaluation split. There were 362 training, 179 validation and 272 test vehicle tracks eligible for retrieval. Each specialist ran one seed. The reported selections follow validation scores.

| Family and specialist | mAP | Rank 1 | Rank 5 |
| --- | ---: | ---: | ---: |
| Scene average, selected | 93.11% | 95.71% | 98.57% |
| Scene GeM | 92.93% | 96.67% | 97.62% |
| Scene dual | 92.79% | 95.71% | 98.57% |
| Vehicle dual, selected | 51.90% | 70.59% | 86.76% |
| Vehicle average | 50.30% | 68.75% | 86.76% |
| Vehicle GeM | 51.07% | 69.12% | 88.60% |

The search task has 210 queries and 210 gallery images. Matching the UC Merced class does not establish location identity. Vehicle dual returned the correct track first in 192 of 272 queries against 816 gallery crops. GeM included a correct result among five in 241 cases. The protocol used labeled vehicle crops from the same video. Results are pooled across vehicle types. No truck-specific or cross-camera accuracy was measured.

| Tracking | IDF1 | ID precision | ID recall |
| --- | ---: | ---: | ---: |
| Motion, selected | 64.50% | 62.81% | 66.30% |
| Hybrid | 64.20% | 62.51% | 65.98% |
| Appearance | 26.72% | 26.02% | 27.47% |

Motion and hybrid tied on validation IDF1 at 40.46%. Motion came first in queue order. The 0.31 point test difference does not establish superiority. Use motion as the economical baseline. Nine test clips contained 14,865 labeled observations and 15,691 archived detector boxes. Measure gaps and identity switches and repeat from original frames. The two appearance-based methods also used different encoders.

## Sensors09 thermal only

[Aggregate results and digest index](../results/sensors09_summary.json) · [Training protocol](SENSORS913.md)

The isolated thermal queue completed 2 + 1 fits with seeds 42, 137 and 2026. Each continued the matching Sensors06 detector for three epochs using HIT-UAV and FLIR training frames. The test metrics are means across the three mixed detectors.

| Test AP50 | Sensors06 | Sensors09 | Person | Car | Bicycle | Other vehicle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HIT-UAV | 80.33% | 81.13% | 89.91% | 95.43% | 86.46% | 52.70% |
| FLIR | 3.58% | 53.63% | 61.21% | 73.80% | 25.87% | unscored |

HIT-UAV improved by 0.79 points using unrounded scores. FLIR improved by about 50.05 points after target-domain training. This is evidence of successful adaptation. The FLIR test was previously inspected and its domain was represented in training. Router V3 retained one parent for HIT-UAV and reached 80.47% there. It used the mixed detectors for FLIR. Evaluate all three mixed checkpoints on LLVIP before considering wider deployment.

**Attribution and scope.** [Roboflow 100](https://universe.roboflow.com/roboflow-100/flir-camera-objects) credits [Ruud Krinkels, Thermal Imaging](https://universe.roboflow.com/thermal-imaging-0hwfw/flir-data-set). Both list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [pinned mirror](https://huggingface.co/datasets/Francesco/flir-camera-objects/tree/84d6a2506ce7524e3315d8e399e21642b187101d) was converted to resized grayscale, deduplicated and relabeled with rescaled boxes. This records the declared dataset license. Authority over all original frames has not been independently established. See [Creative Commons guidance on collections](https://creativecommons.org/faq/). No images or checkpoints are distributed here.

Both CPU manifest digests match the training records. The indexes list 63 and 12 weight files respectively. All three thermal best hashes match the corresponding score records. The local exports contain metadata only, so file contents could not be independently verified. Keep the complete Kaggle outputs. See [Vision5 through Vision9](VISION59.md) for the follow-up.
