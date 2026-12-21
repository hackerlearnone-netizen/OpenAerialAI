# Sensors pilot

## Colab

1. Review the sources and dataset terms below. Open [sensors_prepare on CPU](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors_prepare.ipynb). Allow 3 GB of free Drive space. Set `APPROVED_ACTION` to `prepare-sensors`, enable `SOURCE_AND_WEIGHT_REVIEW` and run all. Wait for **Ready for Sensors** and Drive sync. No other notebook is required. The CPU downloads about 1.74 GB to temporary storage, checks pinned SHA-256 values and saves split tensors to Drive. Rerunning reuses verified complete families. Interrupted preparation restarts the incomplete family.
2. Open [sensors_queue](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors_queue.ipynb) on a single L4, A100 or G4. Set `APPROVED_ACTION` to `sensors`, enable review and keep `RUN_ID=sensors01`. Enter the live `UNITS_PER_HOUR`, `AVAILABLE_UNITS` and `APPROVED_UNITS` covering the selected minutes at that rate. Choose 5–90 minutes including setup. Run all. The queue runs the nine fits in order until completion or the time limit. It reserves up to two minutes for stopping and requests disconnection. Check active sessions afterward. The allowance is per session, independent of Smart's ledger. All sessions consume the same Colab balance.
3. Press **Stop once** during training and wait for the save and Drive sync. Reopen the same version on any supported GPU with the same ID, Drive and PyTorch version. Update the live rate. Only use one writer per ID and resume trusted checkpoints. The queue skips finished fits and restores model, optimizer, sample order, RNG and the next update. Validation or testing can repeat. Forced loss can discard work since the previous checkpoint (about 180 seconds between saves). Changing GPU may change numerical results. Changed data or code requires a matching preparation and a fresh run ID.

## What the nine fits measure

| Order | Data and task | Train / validation / test | Models | Test metrics |
|---|---|---|---|---|
| 1 | [EuroSAT-SAR](https://huggingface.co/datasets/wangyi111/EuroSAT-SAR), two Sentinel-1 channels, 64×64, ten land-cover classes | 21,649 / 2,648 / 2,703 | CNN, residual CNN, dilated CNN | Accuracy, macro F1 |
| 2 | [HIT-UAV v1.2.1](https://zenodo.org/records/7633134), grayscale thermal frames resized to 320×256 | 2,029 / 290 / 579 | CNN, residual CNN, dilated CNN | Image-level macro AP and AP per class |
| 3 | [Crop](https://www.timeseriesclassification.com/description.php?Dataset=Crop), one 46-observation FORMOSAT-2 sequence per location, 24 land-cover categories | 6,517 / 683 / 16,800 | 1D CNN, bidirectional GRU, Transformer | Accuracy, macro F1, accuracy on unseen sequences |

Counts above were checked during local CPU preparation. Each expert starts from scratch with seed 42, AdamW, 12 epochs and normalization fitted on training samples. The best epoch and the family winner use minimum validation loss. Test metrics are for reporting only. These are independent baseline models. They are not yet connected to an inference router.

- SAR uses SHA-256 groups of decoded pixels for a reproducible approximate 80/10/10 split. Nearby patches may cross splits. This is an internal benchmark without geographic holdout. Cite Wang et al., Feature Guided Masked Autoencoder for Self-supervised Learning in Remote Sensing.
- Thermal uses the original normal_json partitions from Suo et al., [HIT-UAV](https://doi.org/10.1038/s41597-023-02066-6), via a [pinned mirror](https://huggingface.co/datasets/huseyincavus/nighteye-hit-uav). Presence targets are Person, Car, Bicycle and OtherVehicle, in that order. DontCare is ignored. The pilot produces no bounding boxes. Nearby video frames can be correlated.
- Crop groups identical sequences when dividing the original training split. The official test split contains exact matches to development inputs. `unseen_accuracy` excludes all such matches and `unseen_n` gives its denominator. The model classifies a location over time. It does not produce a change map between images. Use the class descriptions in Crop.txt in the [source archive](https://www.timeseriesclassification.com/aeon-toolkit/Crop.zip).

## Output

Under `MyDrive/OpenAerialAI/adaptation-v1/sensors-v1/`, the CPU writes `data/ready.json`. The queue writes `runs/sensors01/progress.json`, `sessions.json`, a `summary.json` after each family and `error.log` on child failure. Each expert directory contains `best.safetensors`, `fit.json` with preprocessing, label order, epoch history and checksum, and `result.json`. To recreate a network, call `sensors.models.model(task, kind, len(labels))`, load the saved state dict, apply the saved channel means and standard deviations, and run in evaluation mode. Use sigmoid for thermal and softmax for the other two families.

Regenerate both notebooks with `python tools/build_sensors.py`.

## Alternative Kaggle workflow

Run this instead of the Colab Sensors job. It can run alongside Maps on Colab. Never publish the data or private checkpoints without checking the terms.

1. Import [Kaggle CPU](../notebooks/kaggle_sensors_prepare.ipynb) into a private notebook, enable Internet for downloads, choose CPU and set `REVIEWED=True`. Run and save a version with outputs. Verify that `sensors-v1/data/ready.json` and the split tensors are present.
2. Import [Kaggle dual T4](../notebooks/kaggle_sensors_queue.ipynb) into another private notebook. Attach the CPU notebook output as input. Select T4 x2, set `REVIEWED=True` and choose `MINUTES` (90 by default). The two workers divide nine independent fits between them. Each sees one GPU. Their outputs go under `/kaggle/working/sensors-kaggle/0` and `1`. The merged `summary.json` selects by validation loss after both finish.
3. For a controlled pause, interrupt once and wait for both workers. Save the working output privately before the session ends. Rerunning in the same live session reuses the working files. In a new session attach both the CPU output and the latest trusted training output, then set `RESUME_FROM_PRIVATE_OUTPUT=True`. The notebook copies that training output into the writable directory. A forced shutdown without saved outputs can lose progress. Colab and Kaggle have separate run directories and cannot automatically resume one another.

Regenerate these notebooks with `python tools/build_kaggle_sensors.py`.
