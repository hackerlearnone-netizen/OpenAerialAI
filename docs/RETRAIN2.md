# Independent retraining • private pilot 2

Six models start from random initialization. No data, weights, predictions or checkpoints from [pilot 1](RETRAIN.md) are required. Keep notebooks, datasets, outputs and all weights private. No automatic promotion, release or publishing step is included. Only share aggregate summary.json for review.

## Kaggle • start here

[Prepare on CPU](../notebooks/kaggle_renew2_prepare.ipynb) · [Train on T4 x2](../notebooks/kaggle_renew2_queue.ipynb)

1. Import the CPU notebook privately with Internet enabled and no attached inputs. Review the sources below, set `REVIEWED = True` and run all. Downloads total about 13.24 GB. Allow extra space for processed tensors. Preparation verifies downloads, writes split hashes and removes the source archives after each dataset completes. Save the full private output containing `renew2-data/ready.json`.
2. Attach that saved output to the private GPU notebook. Select T4 x2, set `REVIEWED = True` after review and run all. Internet can be disabled. GPU 0 runs RGB followed by fusion. GPU 1 runs SAR followed by thermal. The default windows are 180 minutes on CPU and 90 minutes on GPU.
3. Interrupt once and wait for the workers to stop. Save the whole private output before closing. In the same workspace rerun unchanged. In a new session attach the previous partial output for the same stage, retain the original inputs and set `RESUME_FROM_PRIVATE_OUTPUT = True`. Use only your own trusted outputs and the same notebook and software versions. Keep the full `renew2-kaggle` directory including summary.json, weights.json and 44 snapshots on completion.

## Colab • independent and optional

[Prepare on CPU](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/renew2_prepare.ipynb) · [Train on L4 or A100](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/renew2_queue.ipynb)

1. Use private Drive storage. Review the sources and set `REVIEWED = True` in each notebook. Keep the same ordered `TASKS = ["air", "sim"]` in both. To limit the experiment to real aerial imagery, select `["air"]` in both before starting. Run CPU first. Downloads total about 8 GB with both tasks. Allow extra space for tensors and checkpoints.
2. After CPU preparation finishes, enter the current Resources rate in `CU_PER_HOUR` on GPU and run all. The queue trains one expert at a time with a default 90-minute window. It shares the estimated 60 CU budget in `MyDrive/OpenAerialAI/sensors-next/budget.json` with earlier runs. Existing reservations count. Run only one Colab writer on this ledger. Kaggle is independent. Provider billing can differ from the estimate.
3. Interrupt once and wait for saving, Drive sync and GPU disconnect. Rerun with the same settings to continue, updating the rate if switching GPU. Keep the full `MyDrive/OpenAerialAI/sensors-next/renew2-v1/air-sim/runs` directory including summary.json, weights.json and 22 snapshots for both tasks. The directory key follows the selected task list.

Both queues retain ten epoch checkpoints and a validation winner for each model. Training resume includes optimizer, batch position, permutation and RNG state. Time limits are cooperative. Incomplete CPU processing and interrupted evaluations may repeat. Sudden termination can lose work since the last checkpoint and leave a Colab reservation outstanding.

## Sources and changes

All four linked Zenodo records list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve author credits, source and license links and the modification descriptions below. See [the source manifest](../experiments/renew2/data.py) for pinned files and expected checksums. These research runs do not establish downstream rights or approve release.

### High-resolution segmentation and sensor fusion

Elena Vollmer, Susannah König, Vanessa Horstmann, Leon Klug, James Kahn, Rebekka Volk and Marinus Vogl, [TUFSeg](https://zenodo.org/records/10814413).

Use six native 512 × 512 windows per registered 3750 × 3000 RGB and thermal frame. Train on MU_01, MU_15 and MU_42, validate on MU_02 and MU_43, test on KA_02 and MU_16. This yields 1,224 training windows, 744 validation windows and 744 test windows. Compare RGB, thermal and all four channels on identical windows with unused channels zeroed. Report per-label support, IoU and mean IoU over labels 1–9 with nonempty union. Keep numeric mask codes. The experiment covers urban segmentation. It does not measure pedestrian detection or generalization to arbitrary sensor pairs.

### SAR vessel detection

Andrea Mazzeo, Angela Carmen Cristofano, Paolo Vavasori, Gian Marco Scarpa, Davide Bonaldo, Giuliano Vernengo and Maria Daniela Graziano, [UEIKAP SAR](https://zenodo.org/records/18391027). Developed in the UEIKAP project, Italian MUR PRIN 2022.

Use Sentinel-1 rendered chips resized to 512 × 512. Convert class 0 polygons to axis-aligned hull boxes and exclude class 1 wakes. The label audit matched the 578 class 1 annotations to wakes and found 760 hull polygons. The original training and test groups shared 34 acquisition timestamps. Regroup by timestamp with seed 37 and split approximately 60/20/20 by group. Report AP50 only for this custom chip split. Full-scene false alarms and raw radar processing remain untested.

### Aerial tracking and vehicle retrieval

Sohyeong Kim, Georg Anagnostopoulos, Emmanouil Barmpounakis and Nikolas Geroliminis, [pNEUMA Vision](https://zenodo.org/records/7426506).

Use D1 frames 1–300, 1051–1170 and 1701–1860 for training, validation and test respectively. Exclude identities seen in earlier splits. Center 96 × 96 crops on annotated positions and resize to 64 × 64. Compare motion-only association against motion plus learned appearance using IDF1 and identity switches at supplied positions. Measure retrieval from the first observation to gallery frames at least ten frames later. This single-clip pilot assumes known vehicle centers. It cannot measure missed detections or cross-camera aerial tracking.

### Synthetic cross-camera vehicle retrieval

Zengzhi Zhang, Qi Cao, Yue Deng, Mengyao Zhang, Changjian Wu, Gang Ren and Xinyu Shi, [SimVeRi](https://zenodo.org/records/19207203).

Hold out 75 training identities for validation, resize to 64 × 64 and use the test query/gallery partition with same-camera candidates excluded. Report rank-1 and mAP over eligible queries alongside eligible and total counts for both retrieval pilots. Synthetic ground-camera results are separate from aerial results.
