# Private experiments • Renew3–6, Vehicle E2E V2 and Sensors28–36

Run Kaggle and Colab independently. All inputs, weights, predictions, indexes and outputs stay private. Review the terms of each source before setting `REVIEWED = True` in each notebook. No model publication, deployment or registry promotion is included.

## Kaggle

1. Import [CPU audit](../notebooks/kaggle_renew36_prepare.ipynb) into a private CPU notebook. Attach the existing **three private CPU outputs** from [Renew](https://www.kaggle.com/code/yehudarubin/openaerialai-renew-cpu), [Renew2](https://www.kaggle.com/code/yehudarubin/openaerialai-renew2-cpu) and [Vehicle E2E](https://www.kaggle.com/code/yehudarubin/openaerialai-vehicle-e2e-cpu). No external download is needed. Save the entire output including `renew36-data/ready.json`.
2. Import [T4 x2 queue](../notebooks/kaggle_renew36_queue.ipynb). Retain all three CPU inputs and attach the new audit output, [Renew training](https://www.kaggle.com/code/yehudarubin/openaerialai-renew-t4-x2) and [Vehicle E2E training](https://www.kaggle.com/code/yehudarubin/openaerialai-vehicle-e2e-t4-x2). Six inputs in total. Use full private exports, including original folder names. The Renew2 GPU output is unnecessary.
3. Run all. Windows default to 180 minutes CPU and 90 minutes GPU. To pause, interrupt once and wait for saving. Preserve the full private output. Rerun unchanged in the same workspace. In a new session attach the original inputs plus the latest partial output for that stage and set `RESUME_FROM_PRIVATE_OUTPUT = True`. Keep source and framework versions fixed. The active CPU verification step may repeat.
4. Keep the entire `renew36` folder. Review `renew3.json`, `summary.json`, `weights.json` and `transfer/selection.json` when available. The four detectors each retain ten epochs and the validation winner. Never attach untrusted training states.

### Why repeat detection?

The two earlier Songdo validation curves were flat at zero AP50 for 12 epochs. Both winners were epoch 1. All 4,696 predictions in the previous motion export had zero area. Center matching could still credit those points. The original 19,817 validation boxes pass an AP50 identity check. At the old scale 88.07% had a short side below eight pixels. These observations identify a failure mode without isolating a single cause.

| Stage | Experiment |
| --- | --- |
| Renew3 | Verify inputs and annotation bounds. Compare selected and last checkpoints on the first 32 validation frames, reporting degenerate boxes and class-agnostic recall at IoU 0.5. |
| Renew4 | Use the prepared 960 × 544 Songdo frames without the old 640-pixel cap. Alternate full frames and random half-size crops during training. These crops cannot recover native detail already discarded in preparation. |
| Renew5 | Three FCOS variants share the crop recipe and positive Softplus box distances. Compare the original feature strides, a stride-four branch and a four-level feature pyramid. |
| Renew6 | Train a separate feature-pyramid FCOS on the same UEIKAP split as Renew2. Compare AP50 to 65.42% on 141 chips. |
| Vehicle E2E V2 | Use only positive validation AP50 candidates. Reject nonfinite and zero-area boxes before tracking. Select the detector and threshold on pNEUMA validation, then compare both association policies on the same test detections. If no detector qualifies, record a blocked evaluation. |

GPU 0 runs the native and pyramid variants. GPU 1 runs the dense and radar variants. They use separate processes and save independently. Full-frame evaluation follows both lanes. See [Renew](RETRAIN.md), [Renew2](RETRAIN2.md) and [Vehicle E2E](VEHICLE_E2E.md) for credits and evaluation boundaries. Reused tests are exploratory.

## Colab

1. Use [CPU preparation](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors28_36_prepare.ipynb) and private Drive. The default list is `[28,29,30,31,32,33,34,35,36]`. A subset is allowed. Keep 36 last if included. Each ordered list has a separate private directory. The full run downloads roughly 13.5 GB of archives plus ESA raster windows. Allow working space for converted arrays, caches and snapshots. Preparation reuses completed groups. Partial conversions can repeat.
2. Open the [L4 or A100 queue](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors28_36_queue.ipynb) with the identical list. Set `CU_PER_HOUR` from Resources. The default 90 minutes is per session. The shared 60 CU ledger at `MyDrive/OpenAerialAI/sensors-next/budget.json` includes previous reservations. Only run one Colab queue on the ledger. The cap is an estimate. Billing may differ.
3. Interrupt once and allow checkpointing and Drive sync before disconnection. Rerun with the same list and software versions to continue. Update the rate if changing GPUs. Keep everything in `MyDrive/OpenAerialAI/sensors-next/sensors2836-v1/<ordered-list>/runs`. The full list trains 18 models and retains 380 epoch and selection snapshots. Training resumes with optimizer state. Interrupted evaluation can repeat.
4. Review `summary.json` and the private `router-v11.json`. Task 36 ranks compatible specialists by validation score within each family and checks inference on held-out samples. It reports the chosen expert's saved test metrics. It uses declared prepared inputs. It does not georegister arbitrary user images or replace V10 in production.

| Task | Inputs and target | Evaluation |
| --- | --- | --- |
| 28–29 | Matched RGB, thermal and fused TUFSeg segmentation. Training-only inverse square-root class weights, capped at 32, and Dice loss. | Foreground mIoU, per-label support and IoU. Same flights and windows as [Renew2](RETRAIN2.md). |
| 30–31 | ESA 2021 RGB, RGB+NIR, RGB+NIR+SWIR, radar and RGB+radar. Reproject onto the RGB grid. SWIR samples retain their original 20 m information. | Mean IoU on held-out geography against WorldCover. This measures map agreement. |
| 32 | Compare RGB, airborne laser geometry and their combination on ground versus other returns. | Macro F1 across two point categories. MID trains, HIGH validates and LOW tests. |
| 33 | Export a sparse one-metre DSM using maximum elevation in each occupied cell. Predict vertical return span from RGB statistics for cells with at least three points. | MAE in metres versus training median. Return span is a proxy for relief, not surveyed tree height or a terrain model. |
| 34 | Houston trains, Pavia University validates and Washington DC tests. Compare two MLPs on roads, grass, trees and roofs. Resample 144, 103 and 191 channels to 64 relative positions and standardize each spectrum. | Four-class macro F1. Relative band index does not establish wavelength equivalence. |
| 35 | Eight Landsat events. Compare latest RGB, the last two dates and first plus last two dates. Split by event. Ignore clouds and invalid pixels. | Change IoU. Following the authors' array-based evaluation, use corresponding pixel indices. Mask geotransforms differ from the images, so no absolute geolocation claim is made. |

For local inference put `src` and `experiments` on PYTHONPATH. Example for a prepared four-channel urban batch with all channels available:

```sh
python tools/router_v11.py RUNS urban DATA/urban-test.safetensors --channels 0 1 2 3 --out PRIVATE/predictions.safetensors
```

Use the channel indices in [RECIPES](../experiments/frontier/sensors.py). Keep the original tensor layout even when channels are unavailable. Families are urban, world, forest, height, hyper and change. A missing compatible model raises an error.

## Attribution and limits

Retain all [earlier credits](RETRAIN2.md) and source links. The additional Zenodo records identify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source metadata alone does not clear downstream distribution. Recheck upstream terms before any release.

- © ESA WorldCover project 2021. Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. See [annual composites and citation instructions](https://esa-worldcover.org/en/data-access) and [Zanaga et al., WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221).
- Alex Šrollerů et al., [Krkonoše treeline observations](https://zenodo.org/records/15591546). Derived point geometry, orthophoto colors and height grids.
- Qingfeng Hu et al., [processed cross-scene hyperspectral imagery](https://zenodo.org/records/21501098). Derived resampled spectra and shared labels.
- Stephen Smith, Cormac Purcell and Zdenka Kuncic, [Landsat 8 Natural Disaster Events](https://zenodo.org/records/16916355) and [reference evaluation](https://github.com/ssmi9157/ChangeDetectionPANN). Derived temporal RGB patches and change masks.

Build with `python tools/build_frontier.py`. The notebooks embed code only. No private checkpoints belong in Git.
