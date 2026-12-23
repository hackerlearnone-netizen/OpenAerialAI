# Sensors37–45 and Router V13

[Previous results](SENSORS28_36_RESULTS.md) · [CPU preparation](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors37_45_prepare.ipynb) · [GPU queue](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors37_45_queue.ipynb)

## Running in Colab

1. Keep the full private Sensors28–36 preparation in `MyDrive/OpenAerialAI/sensors-next/sensors2836-v1/28-29-30-31-32-33-34-35-36/data`. Its manifest and urban, world, forest and change splits are checked by SHA-256 and read in place. If missing, restore the original CPU output or repeat the [earlier CPU preparation](FRONTIER.md). No earlier weights are required. All eleven candidates start fresh.
2. Review the source terms below and set `REVIEWED = True` in each notebook. Run the CPU notebook first with the default ordered list. Allow room for additional TUFSeg archives, converted windows, spectra and checkpoints. Wait for the ready message. CPU preparation reuses finished groups. Interrupted conversions can restart.
3. In the GPU notebook select L4 or A100 and enter the current Resources rate in `CU_PER_HOUR`. Run all. The queue advances in order until completion or the session limit (90 minutes by default). The estimated 60 CU ledger in `sensors-next/budget.json` is shared with earlier runs. Use one queue at a time. Actual billing can differ.
4. Interrupt once and wait for checkpointing and Drive sync. To resume, rerun the same GPU notebook with the same task list, inputs, source and PyTorch version. Update the rate when switching GPUs. A lost runtime may repeat work since the last successful save. Evaluation resumes between completed model reports.
5. Keep all of `sensors-next/sensors3745-v1/37-38-39-40-41-42-43-44-45/runs` private. Training retains epoch weights, validation winners and active resume state including optimizer and batch order. A full run produces 196 epoch snapshots and 11 best snapshots. Check `progress.json`, `weights.json`, `router-v13.json`, `benchmark.json` and final `summary.json`. Only share reviewed aggregates. No publication or production promotion is authorized.

## Protocol

| ID | Comparison | Primary score |
| --- | --- | --- |
| 37 | Four-channel RGB and thermal U-Net with skip connections | Foreground mIoU |
| 38 | Same setup with additional rare-class window sampling in half the training batches on average | Foreground mIoU and per-class IoU |
| 39 | Six optical channels including NIR and SWIR versus those six plus three radar features | WorldCover mIoU |
| 40 | Laser geometry alone versus learned RGB gating on geometry | Ground versus other point macro F1 |
| 41 | Relative band index versus measured wavelength interpolation on the same five material groups | Cross-city macro F1 |
| 42 | Latest Landsat RGB baseline versus a shared encoder on the last two dates | Change IoU |
| 43 | First and last two dates with positional embeddings and temporal attention | Change IoU |
| 44 | Freeze V13 for five families and smoke-test validation inference | Validation only |
| 45 | Score every candidate with the chosen route marked before testing | Full score, per-domain scores, accepted score and coverage |

All training uses seed 42. Urban models train for eight epochs each and other candidates for twenty. Epoch selection uses pooled validation score. Training-stage result files contain validation metrics only. V13 ranks compatible models by 50% pooled validation score, 25% mean domain score and 25% worst domain score. With one validation domain this reduces to pooled score. Missing channels exclude incompatible experts. Use `sensors3745.route(runs_path, group, x, available)` with the original prepared layout and channel indices from [SPECS](../experiments/sensors3745/models.py). Family and available channel IDs must be supplied. No compatible model raises an error. Predictions below the binned validation confidence 15th percentile are marked 255. Coverage can shift on new data. Compare full scores first.

## Interpretation and attribution

- [TUFSeg](https://zenodo.org/records/10814413) adds flight KA_01. [ESA WorldCover](https://esa-worldcover.org/en/data-access) adds tiles N47E008 and N51E007. These are additional held-out areas within the same sources. Map agreement is a proxy. Retain the [original credits and preprocessing notes](FRONTIER.md) and [urban source credits](RETRAIN2.md).
- [Krkonoše laser scanning](https://zenodo.org/records/15591546) and [Landsat disaster events](https://zenodo.org/records/16916355) reuse prior test splits. Those results and repeated urban and world tests remain exploratory. Change masks use array alignment only.
- GENLIB uses [Munich HyMap, Wieke Heldens and Marianne Jilge](https://zenodo.org/records/11193356) and [Brussels APEX, Frederik Priem](https://zenodo.org/records/11181008). Convert band centers from micrometers to nanometers. Standardize each spectrum after interpolation to 64 samples. Within each city remove exact duplicate spectra and retain Ceramic, Metal, Mineral, Plastic and Vegetation from GENLIB_LCH_BuC_MG. Munich contributes 7,853 training and 1,960 stratified validation samples. Brussels contributes 1,269 test samples. The split within Munich may include spatially correlated observations. City and sensor change together. Scores cannot be compared directly to the four classes of Sensors34.

Rebuild both embedded code bundles with `python tools/build_sensors3745.py`. Keep raw data, training states and weights outside Git.

## Local CPU pilot before the Colab run

The spectral-only pilot ran 41, 44 and 45 with the real data above. V13 selected the wavelength model on Munich validation (86.39% macro F1 versus 85.59% by index). Only four validation examples were Mineral. On Brussels, wavelength alignment reached 58.46% versus 29.75% by index. At the validation-derived threshold of 0.83 the selected model kept 61.78% of samples and scored 55.58% macro F1 on those, including zero Mineral F1. Treat abstention as experimental and report the full score first. The Colab repetition uses this same test set. No additional independent confirmation is implied.
