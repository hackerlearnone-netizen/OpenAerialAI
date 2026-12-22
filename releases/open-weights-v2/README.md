# OpenAerialAI Open Weights v2

[Download ZIP](https://github.com/hackerlearnone-netizen/OpenAerialAI/releases/download/open-weights-v2/openaerialai-open-weights-v2.zip) · [SHA-256](https://github.com/hackerlearnone-netizen/OpenAerialAI/releases/download/open-weights-v2/openaerialai-open-weights-v2.zip.sha256) · [Model manifest](manifest.json) · [Attribution](NOTICE)

The named release ZIP contains **100 distinct safetensors files**. It retains the 42 v1 files byte for byte. There are 87 complete classifiers and 13 heads. Several checkpoints share architectures, parent weights and splits. The GitHub source snapshots omit weights.

## Start on CPU

Check the ZIP against its companion digest with `sha256sum -c openaerialai-open-weights-v2.zip.sha256` or PowerShell `Get-FileHash .\openaerialai-open-weights-v2.zip`. Extract the ZIP and enter the extracted directory. Use a clean Python 3.13 environment. Tested on CPU with PyTorch 2.11, torchvision 0.26, Transformers 5.6.1, safetensors 0.7 and NumPy 2.4.

```sh
python -m pip install -r requirements.txt
python inference.py --check
python inference.py
```

The check verifies every digest, state dictionary and synthetic output. With no base cache it checks 87 classifiers and 13 heads using synthetic embeddings. The last command lists model IDs. No network access is needed after installation for the 87 complete models.

The 13 heads require three frozen encoders for raw inputs. After reviewing [their terms](NOTICE), run the following once with Internet access.

```sh
python inference.py --fetch-bases --check
```

This fetches only the pinned TorchGeo MoCo and Amazon Chronos T5 Tiny and Small files from Hugging Face, verifies SHA-256 and stores them in `bases/`. Set `OPENAERIALAI_BASES` to an existing directory to use an offline copy. Use the filenames, URLs and digests in [BASES](inference.py). The second check covers all 100 end to end. A digest mismatch stops loading. Use only trusted source code and artifacts.

## Run predictions

```python
import torch
from inference import CATALOG, load_model, predict

for key in ["sensors02/sar/residual", "sensors02/thermal/dilated",
            "sensors68/42/crop/transformer", "sensors14_17/42/multi/gru",
            "sensors14_17/42/lidar/multiscale"]:
    info = CATALOG[key]
    net = load_model(key)
    batch = torch.zeros(1, *info["shape"])
    scores = predict(key, batch, net)
    print(key, dict(zip(info["labels"], scores[0].tolist())))
```

Replace the synthetic batch with observations in training units. The loader converts to float32 and applies train-only per-channel normalization once. For a batched numeric NumPy array saved with `numpy.save`, run `python inference.py --model sensors02/sar/residual --input radar.npy`. The CLI prints a JSON list. For a head with a compatible precomputed embedding, call `load_model(key, head_only=True)(embedding).softmax(1)`. Use the exact embedding transformations in inference.py. `predict` expects raw inputs.

## Model card

| Training source | Complete | Heads | Input including batch and interpretation |
|---|---:|---:|---|
| EuroSAT-SAR | 18 | 1 | N × 2 × 64 × 64 Sentinel-1 VV, VH in original GeoTIFF order and dB. Ten land-cover classes. |
| HIT-UAV | 15 | 0 | N × 1 × 256 × 320 grayscale, 0–255. Four independent image-level sigmoid scores for Person, Car, Bicycle and OtherVehicle. |
| Crop | 24 | 6 | N × 1 × 46 chronological NDVI in the [archive scale](https://zenodo.org/records/11186344). Original IDs 1–24. Exclude the label column. |
| BreizhCrops | 21 | 6 | Seven original IDs 0, 1, 2, 3, 5, 7, 8. Two input formats below. |
| USGS 3DEP | 9 | 0 | N × 5 × 96 local point features. Other versus ground (LAS code 2). |

Use argmax over softmax for single-label tasks. For thermal images use Pillow `image.convert("L").resize((320, 256), Image.Resampling.BILINEAR)` and add batch and channel axes. Select separate thresholds on representative validation data. These presence models do not output locations or counts.

**BreizhCrops.** Use processed L2A values at days 1, 16, …, 361. For `multi`, pass N × 10 × 25 in B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12 order. For `breizh`, compute (B8 − B4) / max(B8 + B4, 1e-6) at each date and interpolate N × 1 × 25 to N × 1 × 46 using PyTorch linear interpolation with align_corners=True.

**LiDAR.** For each query, take 96 nearest points by horizontal distance within the same dense EPT node, including the query. Training excluded LAS codes 0, 7 and 18. Order by increasing distance. Use offsets from the query along X, Y and Z in original projected units, horizontal radius divided by scale, and height above the lowest neighbor divided by scale. Scale is max(last radius, 0.01). See the [training implementation](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/open-weights-v2/experiments/sensors1417/data.py).

### Interpreting the evidence

[Manifest](manifest.json) entries include seed, selected epoch, source, parent when a v2 model was used, base family, input shape, labels, normalization, hash, license, historical test metrics and synthetic check scores. Scores are fractions. Results are exploratory. Checkpoint selection and study design reused some partitions. No new training or benchmark measurements were performed for this release.

- Sensors01, 02 and 04 use grouped SAR splits and common thermal and Crop partitions. Sensors02 continues Sensors01 except the frozen MoCo probe. Sensors04 continues selected Sensors02 models across three seeds. Crop has repeated sequences across the original partitions.
- Sensors07 and 08 share the `sensors68` prefix. Radar uses geographic holdout. Crop and BreizhCrops remove repeated sequences. Tiny and Small heads use frozen Chronos embeddings.
- Sensors13 under `sensors10_13` uses deduplicated Crop and ten-band BreizhCrops. Chronos variants include adapted encoder tensors. Crop heads started from the corresponding Sensors08 heads.
- Sensors14 and 16 under `sensors14_17` test transfer to FRH04 and Washington. Regional results differ substantially. The [LiDAR study](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/open-weights-v2/docs/KAGGLE_RESULTS_SENSORS14_17.md) found weak transfer and a strong class imbalance. Treat these networks as research baselines. Validate independently before deployment.

### Terms

The six adapted MoCo networks are distributed under CC BY 4.0. The remaining 94 files and inference code are offered under Apache-2.0. Retain LICENSE, NOTICE, applicable credits and modification notices. The optional downloaded bases keep their own terms. [NOTICE](NOTICE) describes original authors, modifications, dataset licenses and links. Installation dependencies are separate. No imagery, point clouds, sequences, optimizer states or individual predictions from the evaluation sets are shipped.

Suggested citation: Yehuda Rubin, OpenAerialAI Open Weights v2, 2026, https://github.com/hackerlearnone-netizen/OpenAerialAI/releases/tag/open-weights-v2. Include the model ID and SHA-256.
