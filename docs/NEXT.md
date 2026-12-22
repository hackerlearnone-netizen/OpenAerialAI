# Private next experiments

## Kaggle

[CPU preparation](../notebooks/kaggle_visionnext_prepare.ipynb) and [two T4s](../notebooks/kaggle_visionnext_queue.ipynb). Keep all notebooks, inputs, copies, policies and outputs private. Review the conditions of VisDrone, COCO and UAVDT before setting REVIEWED. Do not use restricted inputs for a commercial release.

1. Attach [Vision131617 CPU](https://www.kaggle.com/code/yehudarubin/openaerialai-vision131617-cpu), [Vision1012 resume 2](https://www.kaggle.com/code/yehudarubin/openaerialai-vision1012-t4-x2-resume-2) and [Vision131617 training](https://www.kaggle.com/code/yehudarubin/openaerialai-vision131617-t4-x2). The CPU job verifies three specific checkpoints against the completed run indexes. Save all of visionnext-data including ready.json.
2. Attach that CPU output to the private queue. Choose T4 x2 and run all. The 90-minute default is per invocation. One worker scores the previous Faster R-CNN, evaluates it on the nine UAVDT clips in whole and tiled views (19) and merges three detectors with classwise NMS (14). The other mines up to a quarter of VisDrone training crops ranked by false positives and repeats these crops during two more training epochs (15). Both lanes perform validation-only per-class calibration (18) before reporting test metrics. The calibration grid limits validation recall loss to five points per class and avoids increasing false positives versus 0.30. Classes with fewer than 20 validation boxes retain 0.30. Comparisons are exploratory on reused splits.
3. Interrupt once and wait. Save the entire private output before leaving. In a new session attach the original inputs plus the partial output for that stage and set RESUME_FROM_PRIVATE_OUTPUT. Use the same notebook pair and software versions. Training resumes at the saved batch, inference resumes per completed block. Validation, mining scores and calibration may repeat. Keep visionnext-kaggle including both epochs, best checkpoint, policies and weight hashes. Only summary.json is needed for metrics review.

## Colab

[CPU preparation](../notebooks/sensorsnext_prepare.ipynb) and [L4 or A100](../notebooks/sensorsnext_queue.ipynb). Mount Drive and use the same ordered TASKS list in both notebooks. Review all source terms before setting REVIEWED. The default [25, 26] excludes datasets with noncommercial or unknown terms for paired thermal and SAR. For all five private pilots set [23, 24, 25, 26, 27] after confirming rights for your use. Subsets are allowed. Do not run multiple Colab queues against this ledger simultaneously.

| Task | Source and evaluation |
| --- | --- |
| 23 | [HRSID mirror](https://huggingface.co/datasets/dronefreak/HRSID), SAR ship detection, private until permissions confirmed. Split by scene prefix and score AP50. Uses annotated tiles only. |
| 24 | [LLVIP](https://github.com/bupt-ai-cz/LLVIP), infrared pedestrian AP50 on a street-scene pilot. [Noncommercial terms](https://github.com/bupt-ai-cz/LLVIP/blob/main/Term%20of%20Use%20and%20License.md). |
| 25 | [Indian Pines](https://huggingface.co/datasets/danaroth/indian_pines), 200-band pixel classification with spatial blocks from one scene. Check original rights separately from mirror metadata. Inspect class counts before interpreting macro F1. |
| 26 | [USGS 3DEP](https://www.usgs.gov/3d-elevation-program) ground versus other center point classification from 96 local XYZ points across three sites. |
| 27 | LLVIP early fusion of aligned RGB and infrared, same rows as 24. Same noncommercial restrictions. The split is by image and may contain related scenes. |

These are compact baselines initialized from scratch. No production or release eligibility is implied. CPU staging caches downloads on Drive and resumes per completed dataset. Incomplete transfers may restart. The LLVIP archive is large. The GPU queue requires CU_PER_HOUR from the actual Colab Resources panel. The shared 60 CU reservation ledger covers estimated GPU time across task lists and includes a safety margin. It cannot read actual billing, enforce a provider-side cap or account for idle allocation before execution. Use one queue at a time. Interrupt once and wait for Drive flush and disconnection. Restart with the same list and software versions. All epochs, best weights and a partial progress report are retained in MyDrive/OpenAerialAI/sensors-next/<task-list>/runs. An abrupt termination can lose work after the latest checkpoint and leaves its reservation charged.

## Private Registry V3 and Router V10

Use the [Router V9 environment and request layout](ROUTER_V9.md). Provide complete trusted GPU output directories, not downloaded metrics alone. The Kaggle and Colab runs do not require this local integration step.

```sh
python tools/model_registry_v3.py VISION1012 VISION131617 VISIONNEXT --bundle BUNDLE --vision3 VISION3 --land MAPS23_LAND_BEST --sensors SENSOR_RUNS
python tools/router_v10.py request.json --bank BASE_DIRECTORY --out artifacts/v10-output
```

Optional flags register the matching local specialist inputs. Sensor trials remain indexed for review and are not promoted automatically. V10 uses the highest validation calibrated micro F1 among the three recipes. It switches to windows above 768 pixels on the long side. This size rule is a heuristic. Class cutoffs transfer from VisDrone validation, so inspect external performance separately. Production approval is absent.

## Alternative data for a separate retraining run

[Songdo Vision](https://huggingface.co/datasets/rfonod/songdo-vision) offers vehicle annotations under CC BY 4.0. [HIT-UAV](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset) offers thermal aerial images under CC BY 4.0 per the authors' repository. Neither is a drop-in replacement for all labels and paired modalities. Verify the exact version, attribution and upstream rights before training a separate release candidate from cleared initialization. Changing a license field cannot remove earlier dependencies. No model publication or external delivery is authorized by this guide.