# OpenAerialAI Open Weights v1

[Download the complete ZIP](https://github.com/hackerlearnone-netizen/OpenAerialAI/releases/download/open-weights-v1/openaerialai-open-weights-v1.zip) · [SHA-256](https://github.com/hackerlearnone-netizen/OpenAerialAI/releases/download/open-weights-v1/openaerialai-open-weights-v1.zip.sha256) · [All 42 models](manifest.json) · [Credits](NOTICE)

42 selected classifiers trained from scratch or continued from other models in this release. They have 42 distinct parameter hashes and share several architectures and training histories. Each works independently on CPU. No account, remote inference service or pretrained backbone is required. Use the named ZIP above. GitHub's automatic source archives omit weights and the flattened inference layout.

## Quick start

Verify the ZIP against its companion SHA-256 file with `sha256sum -c openaerialai-open-weights-v1.zip.sha256` or compare `Get-FileHash .\openaerialai-open-weights-v1.zip` in PowerShell. Extract it, enter the extracted directory and use a clean Python environment. Tested with Python 3.13, PyTorch 2.11 CPU, safetensors 0.7 and NumPy 2.4.

```sh
python -m pip install -r requirements.txt
python inference.py --check
python inference.py
```

The check verifies each weight digest, loads all tensors strictly and compares a forward pass to recorded synthetic scores. The last command lists model IDs. Run the example below in the extracted directory. It processes one synthetic input per family to demonstrate the interface.

```python
import torch
from inference import CATALOG, load_model, predict

for key in ["sensors02/sar/residual", "sensors02/thermal/dilated",
            "sensors68/42/crop/transformer"]:
    info = CATALOG[key]
    net = load_model(key)
    batch = torch.zeros(1, *info["shape"])
    scores = predict(key, batch, net)
    print(key, dict(zip(info["labels"], scores[0].tolist())))
```

Replace the synthetic batch with real observations using the conventions below. For a local numeric NumPy array saved with `numpy.save`, run `python inference.py --model sensors02/sar/residual --input radar.npy`. The CLI prints one label-to-score mapping per sample. Load only trusted files.

## Model card

| Family | Files | Raw tensor including batch | Interpretation |
|---|---:|---|---|
| EuroSAT-SAR | 12 | N × 2 × 64 × 64 | Sentinel-1 VV then VH in original EuroSAT-SAR GeoTIFF order and dB scale. Softmax over ten land-cover classes. |
| HIT-UAV | 15 | N × 1 × 256 × 320 | Grayscale intensity 0–255. Four independent sigmoid scores for presence of Person, Car, Bicycle and OtherVehicle. |
| Crop | 15 | N × 1 × 46 | One chronological sequence of 46 Crop NDVI values per sample in the archive's numeric scale. Softmax over 24 original class IDs. |

The loader converts numeric arrays to float32 and applies the selected training mean and standard deviation once. Supply raw values without the class column. For thermal images, use Pillow's `image.convert("L").resize((320, 256), Image.Resampling.BILINEAR)` and add batch and channel axes. For radar, preserve both bands without per-image stretching. For Crop, see the [archive label descriptions](https://zenodo.org/records/11186344). Choose the largest softmax score for single-label tasks. Choose separate thermal decision thresholds on representative validation data. These scores do not locate objects, estimate counts or identify individuals.

### Training, evaluation and limitations

Each manifest entry records the family, input layout, labels, train-only normalization, seed, selected epoch, parent, activation, file hash, size, published test metrics and synthetic check output. The named model examples illustrate interfaces. Performance varies by split and seed.

| IDs | Scope and protocol |
|---|---|
| sensors01 (9) | Initial seed 42. SAR 21,649/2,648/2,703 group split. Thermal 2,029/290/579 original partition. Crop 6,517/683/16,800 with repeated inputs possible across the archive's train and test files. |
| sensors02 (9) | Continued the nine initial classifiers on the same data. Residual SAR reached 84.42% accuracy, dilated thermal 81.15% macro AP and Crop Conv1D 69.52% accuracy. |
| sensors04 (18) | Three seeds sharing Sensors02 parents. Residual SAR, three thermal networks and two Crop sequence models per seed. |
| sensors68 (6) | Sensors07 residual SAR with geographic holdout and Sensors08 Transformer with deduplicated Crop, three seeds each. Fresh fits. The directory name identifies the shared training queue. |

[Run reports and test metrics](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/open-weights-v1/docs/MODEL_REGISTRY.md) · [Data review](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/open-weights-v1/docs/WEIGHT_RELEASE.md)

Use for research, reproducibility and evaluation on comparable inputs. Geographic shift, thermal contrast, altitude, seasonal variation and duplicated sequences can affect performance. Repeated examination of test splits makes results exploratory. Validate independently before operational use. No safety-critical performance or generalization to unseen sensors is claimed.

### Licensing and citation

OpenAerialAI releases its original weight files and inference code under [Apache-2.0](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/open-weights-v1/LICENSE). Retain LICENSE and NOTICE when redistributing. See the bundled licenses directory for the source data terms. Installation dependencies are obtained separately. No third-party samples are distributed.

Suggested citation: Yehuda Rubin, OpenAerialAI Open Weights v1, 2026, https://github.com/hackerlearnone-netizen/OpenAerialAI/releases/tag/open-weights-v1. Include the model ID and digest for reproducibility.
