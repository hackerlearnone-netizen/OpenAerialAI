# Sensors55–62 · Router V16 · private Colab run

[Previous results](SENSORS46_54_RESULTS.md) · [CPU preparation](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors55_62_prepare.ipynb) · [GPU queue](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors55_62_queue.ipynb)

## Run and resume

1. Keep all three earlier full runs under `MyDrive/OpenAerialAI/sensors-next`. The directories are `sensors2836-v1`, `sensors3745-v1` and `sensors4654-v1`, including data, manifests, private best weights, fit records and the V15 registry. The summary on its own cannot supply these. Use only trusted private outputs.
2. Review the source terms below, set `REVIEWED = True` in each notebook and keep the default task list. Run the CPU notebook first. It verifies the inherited data and selected checkpoints, downloads the pretrained encoders, one extra urban flight, flood scenes and ESA windows, and reuses the earlier ALS archive if still present. Allow space for about 4.5 GB of new archives and pretrained models plus converted data, any missing ALS archive and several GB of snapshots. Wait for Ready. Finished preparation groups are reused. An interrupted conversion can repeat.
3. Run all in the GPU notebook on one L4 or A100. Enter the current hourly rate from Resources in `CU_PER_HOUR`. The default is 90 minutes per session, not an estimate for the whole run. The shared 60 CU ledger in `sensors-next/budget.json` includes previous usage and reservations. Run one writer at a time. Billing can differ.
4. Interrupt once, wait for saving and Drive synchronization, then rerun the same GPU notebook with the same code, task order, PyTorch version and inputs. Update the rate if changing GPU. Portable checkpoints contain the optimizer, RNG, epoch and next batch. A hard disconnect may lose work since the latest save. Interrupted validation, policy fitting or a benchmark panel can repeat. Completed expert weights are verified before reuse.
5. Retain the entire private `sensors5562-v1/55-56-57-58-59-60-61-62` folder. Nine fits retain 113 epoch snapshots and nine best snapshots. See `runs/weights.json`, `progress.json`, `router-v16.json`, `benchmark.json`, `targets.json` and final `summary.json`. Only a reviewed summary is needed for analysis. Do not publish weights or raw inputs.

## Evaluation

The [project objective](NEXT_IMPROVEMENT_SETS.md) is to lead each comparable public benchmark and keep improving while preserving coverage. V16 uses private panels. World rank remains unknown. Compare V15 and V16 on identical inputs for each of 13 panels. Report overall, domain and supported class changes separately in percentage points. Negative changes require review. Missing classes stay unassessed. Aggregate confusion matrices cannot establish retention on individual images.

Use the final targets.json, benchmark.json and summary.json. The unchanged training archive can still print a historical 50% diagnostic and store it in intermediate caches. It has no role in the final assessment. Existing CPU preparations, training identities and saved weights remain compatible.

## Experiments

| ID | Question and protocol |
| --- | --- |
| 55 | Compare a frozen Swin-T RGB encoder with an added thermal branch and multiscale decoder against a TorchVision FCN-ResNet50 RGB model with a new 10-class head. Five epochs each on matched windows. Different modalities and pretraining prevent isolation of the architecture effect. |
| 56 | Continue 55-swin. Fine-tune the last retained transformer stage, oversample rare windows, crop around labeled foreground pixels and train at 320, 416 and 512 pixels. Evaluate at the original resolution. |
| 57 | Continue 39-all with additional WorldCover training tiles N47E019, N52E004 and N50E020. Compare with the frozen 48-gate and original nine-channel model. |
| 58 | PointNet-style shared MLP with max and mean pooling over 32 centered XYZ returns selected by horizontal distance. Compare with 32-als and 49-local on LOW. |
| 59 | Train separate 1D convolutional models using spectral values and first differences. Munich to Brussels uses measured wavelengths. Houston, Pavia and Washington DC use relative channels. Preserve the two label spaces. |
| 60 | Train a two-date early-fusion U-Net control on Landsat. Separately continue 42-siamese with Landsat plus usable windows from seven candidate STTORM training scenes from Greece and Spain. Use the original Landsat validation for epoch selection. This tests a combined recipe with additional supervision. |
| 61 | Calibrate per-sample routing on validation only. For change, use valid windows from five candidate Italian training scenes for calibration. Lock the policy and checkpoint hashes before testing. |
| 62 | Score all candidates, the validation-selected fixed single expert, the original V15 choices and V16 on identical samples. Ten prior panels are repeated. New panels are TUFSeg MU_09, four pooled WorldCover tiles (N41E012, N52E021, N53E009, N48E007) and the official STTORM test events (Brazil, Germany, Laos and Niger). Report domains separately. |

V16 takes a declared family, prepared tensors and available column indices. It does not identify raw sensors. It splits each family at the validation median of thermal contrast, mean NIR, local point radius, spectral variation or temporal RGB difference. In each bin it selects one to three compatible experts by validation performance, shrinking toward overall performance and penalizing additional experts. Fewer than eight samples triggers a global fallback. An ensemble averages class probabilities. See [routing logic](../experiments/sensors5562/router.py) and [expert menus](../experiments/sensors5562/models.py). The standalone entry point is `sensors5562.route(bank, out, group, x, available, device)` with the original prepared column layout. The benchmark runs all candidates for comparisons. A routed prediction uses at most three.

## Sources and limits

Retain [earlier data credits](FRONTIER.md), [spectral credits](SENSORS37_45.md) and [previous processing details](SENSORS46_54.md). The new flight uses the [TUFSeg archive](https://zenodo.org/records/10814413). Geographic extension uses [ESA WorldCover](https://esa-worldcover.org/en/data-access). The point model uses [Krkonoše laser data](https://zenodo.org/records/15591546). These are additional samples or derived features from existing sources.

Jonáš Herec, Jan Sedmidubsky and Radoslav Pitonak, [STTORM-CD-Floods v2](https://zenodo.org/records/14891438), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Contains Modified Copernicus Sentinel data [2024]/Sentinel Hub. We use first, penultimate and last RGB composites, ignore pixels marked cloudy in any selected date, pad with ignored labels and tile into 128 × 128 windows. Scenes with no jointly clear pixels (including spain_extremadura/1) are logged and excluded. The notebook reports retained events per split and stops if any split is empty. When resuming the original CPU notebook after a cloud error, use the updated CPU and GPU pair with the same Drive folder. The CPU verifies and reuses the four completed non-flood groups. Sentinel-2 RGB composites differ from the earlier Landsat inputs. The new flood test is geographically held out. V16 has seen other flood events during adaptation and calibration. V15 has not.

The [Swin-T](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.swin_t.html) ImageNet weights and [FCN-ResNet50](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.fcn_resnet50.html) COCO/VOC weights come from TorchVision. Verify third-party terms independently before considering redistribution. These are locally adapted public model baselines, not a published leaderboard comparison.

Rebuild with `python tools/build_sensors5562.py`. Test with `python -m pytest tests/test_sensors5562.py`.
