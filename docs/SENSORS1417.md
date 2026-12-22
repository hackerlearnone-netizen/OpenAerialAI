# Sensors14 to Sensors17 and Router V4

[Previous results](KAGGLE_RESULTS_SENSORS10_13.md) · [CPU notebook](../notebooks/kaggle_sensors14_17_prepare.ipynb) · [Two-T4 notebook](../notebooks/kaggle_sensors14_17_queue.ipynb)

## Private Kaggle run

1. Import **prepare** with CPU and Internet. Attach the exact earlier private CPU output containing `sensors913-data/ready.json` and training output containing `sensors913-kaggle/weights.json` and all nine PAN best checkpoints. The public summary alone cannot initialize training. Review permissions below, set `REVIEWED = True` and run all. Allow space for the temporary 5.49 GB PanBench ZIP, downloaded tiles and prepared tensors. The default CPU budget is 180 minutes.
2. Save the entire private output. Check for `sensors1417-data/ready.json` before allocating GPUs. The prepared folder includes all inputs and initial weights for the next step.
3. Import **queue** with T4 x2. Attach only the matching new CPU output for a fresh run. Internet can be off. Set `REVIEWED = True` after review and run all. The default is 90 minutes per invocation. Each device runs its own 18 jobs automatically. The seeds are 42, 137 and 2026. The limit is cooperative and may be exceeded during I/O, checkpointing or final reporting. It does not terminate the Kaggle session.
4. To pause, interrupt **once** and wait for workers to finish saving. Rerun in the same workspace or save the complete private files before ending the session. For a new session attach the paused output **in addition** to the required inputs for that step, set `RESUME_FROM_PRIVATE_OUTPUT = True` and use the same notebook version. CPU restarts unfinished dataset processing, reusing finished datasets and cached LAZ and flood downloads. Large temporary archives may download again. GPU restores the current permutation, batch position, optimizer, model, best state and RNG. A hard stop can lose updates since the last periodic checkpoint (about 180 seconds) and any unsaved session files.
5. Save all of `sensors1417-kaggle` privately, including each epoch, selected weights, normalization, validation and test predictions, router decisions, hashes and both lane files. Expect 324 epoch snapshots plus 36 best models. Completion requires both lanes and `summary.json` and `weights.json`. End the session manually. Share only reviewed aggregate results.

## Protocol and source review

| Study | Evaluation | Specialists |
| --- | --- | --- |
| 14 | [BreizhCrops](https://github.com/dl4sits/BreizhCrops) via [processed mirror](https://huggingface.co/datasets/sokhymera/breizhcrops/tree/499dcbac64d7b96f6db89ae6804952f363b835d1). FRH01 + FRH02 train, FRH03 validation, FRH04 test. Seven classes capped at 4,000 parcels per class per region. Ten bands by 25 dates. | TCN, bidirectional GRU, convolution plus bidirectional GRU. 12 epochs each. |
| 15 | [PanBench](https://huggingface.co/datasets/XavierJiezou/pansharpening-datasets/tree/de64fdad7fa8aa4606ad50795d628fa1cd6b5d0c). Preserve WV3/WV4 training and validation. Evaluate single-label GF1, IN and WV2 only. Class mix varies by sensor and WV2 lacks single-label water. | Continue raw, contrast and dilated CNNs for six epochs with the parent eligible at epoch zero. |
| 16 | [USGS 3DEP](https://registry.opendata.aws/usgs-lidar/). California Alameda train, Oregon HarneySilver validation, Washington CentralWildfire test. Up to 100,000 query points per site using 96 neighbors from the same dense EPT node. Class 2 versus other returns excluding codes 0, 7 and 18. Code 1 can include unlabeled ground. | Point, multiscale and attention networks for 12 epochs. |
| 17 | [Sen1Floods11 v1.1](https://github.com/cloudtostreet/Sen1Floods11). Use hand-labeled train, valid and test lists with 252, 89 and 90 scenes. Nonoverlapping 64-pixel chips require at least 80% labeled area. Positive means at least 10% water among labeled pixels. | ImageNet ResNet18, frozen [TorchGeo Sentinel-1 MoCo ResNet50](https://huggingface.co/torchgeo/resnet50_sentinel1_all_moco) with linear head and fine-tuned MoCo. Six epochs each with fixed batch statistics. |

Only PAN inherits previous task weights. Other tasks change geography or target and start fresh or from the stated generic checkpoints. The flood task measures chip classification, with no pixel-level segmentation claim. These are derived research protocols. Avoid official leaderboard comparisons. Verify source licenses, mirror and imagery rights, attribution and model conditions for private Kaggle processing before enabling either notebook. Redistribution permission remains unverified. The CPU stage checks pinned archives, split lists and model hashes. Individual USGS and flood files have recorded first-download digests, without independent upstream pins.

## Router V4

Each seed uses a pooled validation policy so novel sources require no labeled test data. Two thirds of validation feed V3-style search and confirmation. The remaining third sets a lower confidence threshold at the 7.5th percentile and an upper shift threshold at the 97.5th percentile. Shift is the largest absolute training-standardized change in per-channel mean, standard deviation, minimum or maximum. Either flag triggers abstention. The calibration fold still participates in model checkpoint selection. Coverage and reliability on a new source are empirical.

Read full-test macro-F1 alongside coverage, retained accuracy, per-class recall and source breakdowns. Retained metrics are null if everything is rejected. Macro-F1 uses all task labels even for partial subsets. Inspect ground and water recall, including excluded samples, before promoting any router. Offline replay estimates expert compute from validation timings. All experts still run for the experiment.

Rebuild both notebooks with `python tools/build_kaggle_sensors1417.py`.
