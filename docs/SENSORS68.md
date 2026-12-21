# Sensors06 through Sensors08 on two Kaggle T4s

One private CPU preparation and one two-worker GPU queue cover all three tracks. The queue uses [Sensors04](KAGGLE_RESULTS_SENSORS04.md) and runs independently of Sensors05 and Maps. Use private notebook outputs and review the original dataset, mirror and model terms before setting REVIEWED. Do not redistribute the bank or predictions.

## Run

1. Import the [CPU notebook](https://raw.githubusercontent.com/hackerlearnone-netizen/OpenAerialAI/main/notebooks/kaggle_sensors06_08_prepare.ipynb) into Kaggle. Select CPU and enable Internet. Attach the **two full original private outputs** containing sensors04-data/ready.json and sensors04-kaggle/weights.json. The weight index alone is insufficient. The three seed directories must contain detection/frcnn/best.safetensors. Attach each output once.
2. Set REVIEWED = True. Keep RESUME_FROM_PRIVATE_OUTPUT = False on first launch. Run all. The CPU verifies the original files, stages the thermal tensors and model parents, fetches pinned inputs, loads both Chronos encoders and builds the benchmark splits. Wait for the ready message and sensors68-data/ready.json. Save the entire private output. No GPU is needed here.
3. Import the [GPU queue](https://raw.githubusercontent.com/hackerlearnone-netizen/OpenAerialAI/main/notebooks/kaggle_sensors06_08_queue.ipynb). Select T4 x2 and attach **only the completed Sensors06-08 CPU output** on first launch. The training code uses local weights. Use the Kaggle Python image with PyTorch, torchvision, safetensors, scikit-learn and Transformers. CPU preparation also uses rasterio, Pillow and PyArrow. Set REVIEWED = True and run all.
4. MINUTES defaults to 180 on CPU and 90 on GPU. Set 5 to 360 per session. The limit is soft. Press Stop once and wait for saving. Rerun in place to continue. A CPU retry can reuse completed datasets. Downloads and the current dataset may repeat. GPU workers preserve model, optimizer, order, offset, selected parameters and random states on controlled pauses and roughly every three minutes during updates. Feature extraction or evaluation can repeat. Completed FLIR blocks are reused.
5. Before leaving, save the actual working files as a private output. For a new session attach the normal inputs for that stage plus the latest trusted partial output from **that same stage**, then set RESUME_FROM_PRIVATE_OUTPUT = True. Use the same notebook revision and training package versions. A forced shutdown can lose unsaved progress. A new execution without the saved output cannot recover an old session.
6. Keep both private outputs. In sensors68-kaggle, check both lane files and wait for summary.json and weights.json. Keep every seed directory. Each fit archives all completed epochs, best.safetensors, configuration, history and predictions. Chronos snapshots contain the trained classifier. The frozen encoders and preprocessing data remain in sensors68-data. Keep Sensors04 unchanged. Only the final summary.json is needed for analysis.

## Protocol

Two independent queues use one T4 each. Each proceeds from thermal detection to spatial SAR to temporal classification without a synchronization barrier. All ten configurations run with seeds 42, 137 and 2026 for 30 fits. Classification selects on validation accuracy, then tests each expert and simulates a cascade chosen on validation. Results report means and sample deviations. Repeated seeds use the same examples.

### Sensors06 | thermal localization

Continue each [HIT-UAV](SENSORS34.md) Faster R-CNN from the matching seed with a fresh optimizer. Use a 512 by 640 transform, five extra epochs and one extra copy of each training image containing OtherVehicle. Re-evaluate the imported detector at the new size on validation and retain epoch zero on ties or regressions. The change from Sensors04 combines resizing, sampling and optimization.

Evaluate on HIT-UAV and the [FLIR camera objects test mirror](https://huggingface.co/datasets/Francesco/flir-camera-objects) without fitting to FLIR. All 2,854 external images are converted to grayscale and resized to 640 by 512 with matching box scaling. Map person, car and bicycle to the HIT-UAV labels. Exclude dog and OtherVehicle from the external average. Report AP50 per class and mean over represented classes. This cross-camera stress test is separate from the four-class aerial score.

### Sensors07 | geographic SAR

Apply the published [TorchGeo EuroSAT spatial manifests](https://huggingface.co/datasets/torchgeo/eurosat) to [EuroSAT-SAR](https://huggingface.co/datasets/wangyi111/EuroSAT-SAR) by matching all 27,000 filenames. The original lists contain 16,200 training and 5,400 each validation and test images. Verify disjoint IDs and remove repeated decoded inputs in train, validation, test priority order. This external split reuses the same corpus. Geographic assignments are inherited by ID and pretraining overlap is unknown.

Start fresh because the old supervised split crosses geographic boundaries. Compare the residual CNN, [Sentinel-1 MoCo ResNet50](https://huggingface.co/torchgeo/resnet50_sentinel1_all_moco) and [ImageNet ResNet18](https://download.pytorch.org/models/resnet18-f37072fd.pth) with a two-channel stem. Adapt both pretrained networks with fixed batch statistics. Each gets ten epochs. Compare methods on this split, separately from Sensors04.

### Sensors08 | time series

Train a fresh Transformer and two classification heads on frozen [Chronos T5 Tiny](https://huggingface.co/amazon/chronos-t5-tiny) and [Small](https://huggingface.co/amazon/chronos-t5-small) embeddings for 16 epochs per task. Use training-only normalization, mean scaling and [Chronos tokenization](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos.py) followed by mean and end-token features. The heads are trained independently for each dataset.

- [Crop](https://www.timeseriesclassification.com/description.php?Dataset=Crop) keeps the original train/test boundary. Split development by sequence hash, then keep the first occurrence of each exact input across train, validation and test in that order. This yields 5,903 / 617 / 12,892 examples. All 24 classes remain, but class 24 has only one unique test sequence. Inspect support and macro F1. This score cannot be compared directly with the full Sensors04 test.
- The [processed BreizhCrops mirror](https://huggingface.co/datasets/sokhymera/breizhcrops) provides 25 red and near-infrared observations per parcel. Compute NDVI and interpolate to 46 steps. Sample 1,000 parcels for each of seven sufficiently represented labels (0, 1, 2, 3, 5, 7, 8), with a fixed seed and 700 / 150 / 150 per class before duplicate checks. The measured local counts are 4,900 / 1,050 / 1,050. This is a balanced external pilot with independent training, not the official regional split or a zero-shot transfer test.

Source hashes are in experiments/sensors68/data.py and the notebook payload. Rebuild with python tools/build_kaggle_sensors68.py.
