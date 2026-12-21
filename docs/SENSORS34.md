# Sensors03 and Sensors04 on Kaggle

These are independent experiments. Each uses both T4s. Run the GPU queues one at a time on a single T4 x2 allocation. The CPU preparations can run independently. Keep notebooks, data, checkpoints and outputs private. Review the source terms before use. The repository contains code and metrics only.

| Run | First run on CPU with Internet | Then run on GPU T4 x2 |
|---|---|---|
| Sensors03 | [CPU notebook](../notebooks/kaggle_sensors03_prepare.ipynb), no inputs | [Training notebook](../notebooks/kaggle_sensors03_queue.ipynb), attach Sensors03 CPU output |
| Sensors04 | [CPU notebook](../notebooks/kaggle_sensors04_prepare.ipynb), attach original Sensors01 CPU output and Sensors02 GPU output | [Training notebook](../notebooks/kaggle_sensors04_queue.ipynb), attach Sensors04 CPU output |

## Start, pause and resume

1. Import the CPU notebook, select CPU and turn on Internet. Set `REVIEWED=True`. Run all. Wait for the ready message, then save a private version including all output files. The CPU stage can be rerun from the beginning. Its final marker is `sensors03-data/ready.json` or `sensors04-data/ready.json`.
2. Import the training notebook as a separate private notebook. Attach the matching CPU output once. Choose GPU T4 x2. Set `REVIEWED=True`, `MINUTES=90` and `RESUME_FROM_PRIVATE_OUTPUT=False`. The range is 5–360 minutes per session. This is a training time allowance, not an estimate of total duration. Setup, checkpointing and final aggregation can add time. The GPU stage needs no data downloads.
3. To pause during training, interrupt once and wait for both workers to finish saving. Each worker saves optimizer state, sample order, current offset, model, best parameters and random states on controlled interruption and approximately every three minutes between updates. Validation or inference may repeat. A forced shutdown may lose unsaved progress.
4. In a live session rerun with the same settings. Before leaving, **save the actual working files as private output**. Starting a new execution from scratch cannot recover unsaved files. In a new session attach the CPU output and latest trusted training output for that same run, set `RESUME_FROM_PRIVATE_OUTPUT=True` and use the same notebook code and Torch version. The prior output is copied to writable storage. Never attach multiple copies of the same input.
5. Look under `/kaggle/working/sensors03-kaggle` or `sensors04-kaggle`. Check both `lane0.json` and `lane1.json` for completion and wait for `summary.json` and `weights.json`. Retain all directories. Each seed/task/model directory contains the full validation-best state dict in `best.safetensors`, configuration and history in `fit.json`, metrics in `result.json` and either logits or detections. Completed fits discard the temporary optimizer checkpoint. Intermediate epochs are not archived separately.

## Sensors03

Nine fresh 20-epoch fits, seed 42. Normalization uses training samples only. Every family reports accuracy and macro F1. Pay particular attention to macro F1 for imbalanced classes.

| Family | Development and test split | Three models |
|---|---|---|
| Hyperspectral | Pavia University, 103 ROSIS bands, nine classes. 12×12 spatial blocks assigned to train/validation/test, 29,626 / 4,677 / 8,473 labeled pixels. Adjacent blocks can be correlated. | MLP and two 1D spectral CNNs |
| LiDAR | Predict whether the center point has LAS ground code 2. Inputs are relative XYZ offsets for 32 nearest points in the horizontal plane. Megaplot west/east split, 65,271 / 16,319. Test on 37,657 MixedConifer points. Neighborhoods stay within each split. Other codes include unclassified points. | PointNet-style pooling, ordered local CNN, flattened MLP |
| Panchromatic | Single-label water, urban and vegetation tiles. WorldView-3 train/validation 331 / 74, WorldView-4 test 342. Native 1024×1024 PAN reduced to 224×224. Excludes mixed labels and repeated decoded inputs. | CNN, residual CNN, dilated CNN |

The CPU fetches [Pavia University](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) through [HybridSN](https://github.com/gokriznastic/HybridSN/tree/8e9fd37cdcbff5f9717433cddb83f5215f9ec54e/data), [lidR sample clouds](https://github.com/r-lidar/lidR/tree/f40d4688ec926588e58f21db55d081525174159c/inst/extdata) and two checked byte ranges of [PanBench](https://huggingface.co/datasets/XavierJiezou/pansharpening-datasets) by Wang et al. The download requires HTTP range support. About 760 MB total before package installation. These small pilots do not establish general sensor coverage.

## Sensors04

The CPU needs the original `sensors-v1/data` and `sensors02-kaggle` trees. It verifies those inputs against the published digests, stages the tensors, weights and predictions, and downloads [HIT-UAV](https://zenodo.org/records/7633134) by Suo et al. via the [Sensors01 mirror](SENSORS.md) and the [torchvision COCO detector weights](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth). Keep the original outputs. Sensors03 is not required.

Each of three seeds (42, 137 and 2026) runs eight fits for a total of 24. For seven continuations the initial validation loss is eligible to win (epoch 0). These measure variation in continued training from common Sensors02 checkpoints. The optimizer starts fresh for each fit.

- SAR continues the residual CNN for 15 epochs and fine-tunes the [Sentinel-1 MoCo backbone](https://huggingface.co/torchgeo/resnet50_sentinel1_all_moco) and fitted head for 12 epochs with batch-normalization statistics fixed.
- Thermal presence continues three CNNs with class weighting for 15 epochs. Crop continues GRU and Transformer for 15 epochs. Other original experts contribute their fixed Sensors02 predictions to the simulated router.
- Thermal detection trains Faster R-CNN for five epochs with a new four-class head, small anchors and frozen early layers. Use `detections.json` rows as [zero-based image index, one-based category, confidence, x1, y1, x2, y2] in original pixels. Class order is Person, Car, Bicycle, OtherVehicle. DontCare annotations are omitted. The metric is mean interpolated AP at IoU 0.50 over represented classes, with 101 recall thresholds. This differs from image-level presence AP and COCO AP averaged over IoUs.

## Routing and interpretation

For classification, candidate order follows validation loss on the search half. The router searches up to three experts, relative weights 1, 2 or 4 and confidence thresholds 0.80, 0.95 or 1.01. It retains a cascade only when the other half improves over the single baseline. Validation was also used in training. The held-out test data is used for reporting only. Results include per-seed policies, call counts and scores, means, sample deviations where applicable and changes from the [Sensors02 router](KAGGLE_RESULTS_SENSORS02.md). Scores are fractions. Routing uses saved predictions and does not measure live latency.

Regenerate all four notebooks with `python tools/build_kaggle_sensors34.py`.
