# Sensors09 through Sensors13 and Router V3

See the [Sensors05-08 results](KAGGLE_RESULTS_SENSORS05_08.md), [source terms](THIRD_PARTY_LICENSES.md) and [execution scope](EXECUTION_APPROVAL.md). Keep all inputs and checkpoints private. Review permission for model training separately from evaluation. FLIR training rights have not been verified. INCLUDE_FLIR defaults to False, which skips Sensors09. Enable it only when authorized for that use.

## Kaggle instructions

1. Import [CPU preparation](https://raw.githubusercontent.com/hackerlearnone-netizen/OpenAerialAI/main/notebooks/kaggle_sensors09_13_prepare.ipynb) privately. Select CPU with Internet. Attach exactly one full private output of each of the three prior notebooks below. The summary files alone are insufficient.

| Prior notebook | Directory | Inputs |
|---|---|---|
| Sensors03 CPU | sensors03-data | WorldView tensors and split manifest |
| Sensors06-08 CPU | sensors68-data | SAR, Crop, encoders and optional thermal tensors |
| Sensors06-08 dual T4 | sensors68-kaggle | Weight index and per-seed training weights |

2. Set REVIEWED = True after review. For all 48 fits set INCLUDE_FLIR = True if permitted. Otherwise the queue contains 45 fits. Leave RESUME_FROM_PRIVATE_OUTPUT = False on first launch. Run all. The CPU installs laspy and lazrs, checks parent files and downloads new inputs. Wait for sensors913-data/ready.json. For thermal, inspect diagnostics.json and six private training previews. Numbers 1 through 4 mean Person, Car, Bicycle and OtherVehicle. Save the whole private CPU output.
3. Import the [dual T4 queue](https://raw.githubusercontent.com/hackerlearnone-netizen/OpenAerialAI/main/notebooks/kaggle_sensors09_13_queue.ipynb). Attach only the new CPU output on first use. Select T4 x2, review storage and GPU quota, set REVIEWED = True and run all. Two independent workers progress through ordered queues. Router V3 runs when both lanes finish. Allow several GB for full snapshots.
4. MINUTES defaults to 180 on CPU and 90 on GPU, adjustable from 5 to 360 per session. These are soft limits. Stop once and wait for saving. Rerun in place to continue. Save the actual working files privately before leaving. For another session attach that stage's usual inputs plus its latest trusted partial output and set RESUME_FROM_PRIVATE_OUTPUT = True. Keep the same notebook revision, thermal choice, data and training package versions.
5. CPU retries reuse completed datasets. Downloads or the active conversion can repeat. GPU training checkpoints trainable parameters, optimizer, RNGs, permutation, offset and selected parameters during controlled pauses and about every three minutes between updates. A forced shutdown can lose unsaved progress. Validation or inference may repeat. Completed FLIR inference blocks are cached.
6. Keep both sensors913-data and sensors913-kaggle. Every fit archives full state dictionaries for each completed epoch, best.safetensors, fit.json, predictions and result.json. The temporary optimizer checkpoint is discarded once the fit is finalized. Wait for both lane files, weights.json and summary.json. The top-level summary is sufficient for analysis.

## Studies

Seeds 42, 137 and 2026 start independent fits with fresh AdamW state. Imported checkpoints remain eligible at epoch zero. Repeated inspection of existing test splits makes follow-up comparisons exploratory.

| Study | Protocol |
|---|---|
| 09 thermal | Continue each Sensors06 detector for three epochs on HIT-UAV plus up to 1,500 FLIR train frames. Use up to 300 additional FLIR validation frames. Exclude exact decoded matches to previous inputs. Select by mean of the two validation AP50 scores. Report each test separately. Only HIT-UAV scores OtherVehicle. |
| 10 LiDAR | Each point uses 96 neighbors within its split, XYZ offsets, normalized radius and height above the local minimum. Compare point pooling, three-scale pooling and attention for 12 epochs with class weighting. Check ground recall on MixedConifer. |
| 11 PAN | Stratify each WorldView source and class about 60/20/20. Train fresh raw, contrast-normalized and dilated CNNs for 12 epochs. Assess WV3 and WV4 separately. Both sensors contribute labeled training examples. |
| 12 SAR | Continue Sensors07 ResNet18 and fine-tune MobileNetV3 Small and EfficientNet-B0 with two-channel stems on the geographic split for six epochs with fixed batch statistics. |
| 13 temporal | Retain unique Crop and the same 7,000 BreizhCrops parcels. Use ten bands at 25 time steps on BreizhCrops. Compare a dilated temporal CNN (12 epochs) to Chronos T5 Tiny and Small (six epochs). Tune the final encoder block and norm, band weights and classifier. Reuse Crop heads from Sensors08 and train fresh multispectral heads. |

## Router V3

Classification needs a known family and source tag. It does not infer sensor identity from pixels. Each seed has its own policy. Measure the median of three synchronized forwards per example after warm-up on up to 16 validation inputs. Search permutations of up to three experts on half the validation data for each source. Average class probabilities and consult another expert only while confidence remains below the threshold.

The objective is macro F1 minus 0.005 times estimated runtime relative to the slowest single model. The other validation half must confirm an advantage over the best single candidate. Validation also selects checkpoints. Report the policy, calls, accuracy, macro F1 and estimated milliseconds per source. Timing is simulated from saved outputs and measured forward costs. Live end-to-end latency remains untested.

Detection selects the imported or mixed checkpoint separately per source using validation AP50, retaining the parent on ties. Saved Sensors06 test metrics are reused for a retained detector. There is no box-level confidence cascade.

## Provenance

See [Sensors03](SENSORS34.md) and [Sensors06-08](SENSORS68.md) for inherited sources and terms. The [FLIR mirror revision](https://huggingface.co/datasets/Francesco/flir-camera-objects/tree/84d6a2506ce7524e3315d8e399e21642b187101d) is pinned for train and validation. Review the [provider terms](https://www.flir.com/oem/adas/adas-dataset-agree/). Availability does not establish redistribution rights.

Additional torchvision ImageNet weights come from [MobileNetV3 Small](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) and [EfficientNet-B0](https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth). Preparation checks the published filename hash prefixes and records complete private SHA-256 digests. Review model and dataset terms separately from code licensing.

Rebuild with python tools/build_kaggle_sensors913.py.
