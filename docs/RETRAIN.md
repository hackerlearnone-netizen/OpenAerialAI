# Independent retraining • private pilot 1

This run starts five models from random initialization. It never downloads a pretrained model. It uses the architecture code from earlier experiments and creates separate datasets, training states and weight indexes. No legacy checkpoint, pseudo-label, calibration policy or prediction is an input. A resume must use the same private run and source version. Release status remains **private pending review and owner approval**.

## Kaggle • Songdo Vision

[CPU preparation](../notebooks/kaggle_renew_prepare.ipynb) · [dual T4 queue](../notebooks/kaggle_renew_queue.ipynb)

1. Create a private CPU notebook, enable Internet, review the sources, set `REVIEWED = True` and run all. No prior inputs are needed. Download is about 16.1 GB. The 12.9 GB training archive is removed once its training and validation tensors are saved. Keep at least 18 GB of free working space and save the entire private output containing `renew-data/ready.json`.
2. Attach that single saved CPU output to the private queue. Select T4 x2, review settings and set `REVIEWED = True`. Internet can stay off. Each lane runs 12 epochs on the same Songdo subset. One trains FCOS, the other adds Transformer context. Compare validation AP50 before reviewing test scores. Default windows are 180 minutes CPU and 90 minutes GPU.
3. Interrupt once. Wait for saving to finish before leaving. Save the entire private output including any partial downloads or resume state. A new session requires the original inputs plus the preceding partial output for the same stage and `RESUME_FROM_PRIVATE_OUTPUT = True`. In the same workspace rerun unchanged. Use the same software versions. Keep all of `renew-kaggle` including summary.json, weights.json, both lane markers, 24 epoch snapshots and two best snapshots.

## Colab • thermal, land cover and RGB

[CPU preparation](../notebooks/renew_prepare.ipynb) · [L4 or A100 queue](../notebooks/renew_queue.ipynb)

1. Use a private CPU runtime with Drive. The default ordered list is `["hit", "worldcover", "parking"]`. Set `REVIEWED = True` after reading the sources. Run all. No Kaggle artifacts are required. Plan for roughly 12.4 GB of Zenodo downloads plus cloud raster reads and at least 15 GB of free Drive space. Archive verification uses the version record checksums over HTTPS and logs SHA-256 receipts. Interrupted files can resume when the server supports ranges. Incomplete split processing may repeat.
2. Use the same task list in the GPU notebook. Set `CU_PER_HOUR` from the current Resources panel, review, set `REVIEWED = True` and run all. The default window is 90 minutes. This queue shares the earlier estimated 60 CU ledger under `MyDrive/OpenAerialAI/sensors-next/budget.json`. Prior reservations count. Never run two Colab writers on that ledger. Kaggle can run concurrently. Idle time, actual tariffs, setup and disconnect delays can differ from estimates. There is no provider-enforced spending cap.
3. Interrupt once and allow time for saving and Drive sync. Rerun unchanged to continue. Keep all files in `MyDrive/OpenAerialAI/sensors-next/renew-v1/<task-list>/runs`. Each of the three experts retains 12 epochs and its validation winner. The default run produces 39 snapshots. Validation and test evaluation may repeat. Abrupt shutdown can lose progress since the last training checkpoint and keep an outstanding budget reservation. The queue requests disconnection on exit.

Both platforms use private checkpoints with optimizer, epoch, batch offset, permutation and RNG state. Windows are cooperative and may require multiple invocations. Never attach untrusted training outputs. Only aggregate summary.json is needed for reviewing metrics.

## Data card and attribution

| Expert | Source | Transformation and test scope |
|---|---|---|
| songdo and songdo-context | Robert Fonod, Haechan Cho, Hwasoo Yeo and Nikolas Geroliminis, [Songdo Vision v2](https://doi.org/10.5281/zenodo.21728430), [data card and citation](https://huggingface.co/datasets/rfonod/songdo-vision), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Car including vans, bus, truck and motorcycle. YOLO boxes converted to pixel coordinates. Split sorted training filenames 85/15, sample up to 1,500/300 full frames and 500 official test frames, resize to 960×544. Video frames may be correlated. |
| hit | Suo et al., [HIT-UAV v1.2.1](https://doi.org/10.5281/zenodo.7633134), [author repository](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset) | Zenodo identifies CC0 while the authors' repository specifies CC BY 4.0. Retain attribution and review this discrepancy before distribution. Use the three official splits, 640×512 single channel, horizontal boxes for person, car, bicycle and other vehicle. Mask DontCare areas. |
| worldcover | [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221), [product terms and annual composites](https://esa-worldcover.org/en/data-access), CC BY 4.0 | © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. Classify 11 land-cover classes on 256×256 windows of aligned Sentinel-2 RGBNIR composites. Four training tiles, one validation and one test tile in different locations. This measures agreement with an existing map. |
| parking | Alexandros Vasileiadis, Antonis Savva and Christos Kyrkou, KIOS, [Aerial Dataset for Car and Person Detection](https://doi.org/10.5281/zenodo.21216709), CC BY 4.0 | Convert Pascal boxes to 960×544. Train on 40 m walking clips, validate on 60 m walking clips and test on the 60 m crowd sequence. Sample up to 750/160/240 frames. Same parking area throughout. |

These are private experiments with source licenses allowing commercial uses. The run does not certify downstream rights. Retain citations, links, version information and modification notices. Check privacy, contractual conditions, rights of third parties and any applicable export obligations separately.

## Coverage boundaries

The new detector label spaces differ from VisDrone. The pilot does not replace UAVDT tracking, identity matching, aligned visible/thermal fusion or SAR ship detection. WorldCover measures land cover at about 10 m and cannot substitute for fine road or building masks. Source approvals remain separate from accuracy thresholds. No automatic registry promotion, public model upload or Hugging Face release is implemented.

Build with `python tools/build_kaggle_renew.py` and `python tools/build_colab_renew.py`. Test with `python -m pytest tests/test_renew.py` using the project environment and experiments and src on PYTHONPATH.