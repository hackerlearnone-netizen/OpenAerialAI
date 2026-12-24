# Sensors18 through Sensors22 with Router V5

[Previous results](KAGGLE_RESULTS_SENSORS14_17.md) · [CPU preparation](../notebooks/kaggle_sensors18_22_prepare.ipynb) · [Dual T4 training](../notebooks/kaggle_sensors18_22_queue.ipynb) · [Model registry](MODEL_REGISTRY.md)

## Kaggle run

1. Import **prepare** into a private CPU notebook. Enable Internet and attach the complete original Sensors14–17 CPU output containing `sensors1417-data/ready.json`, PAN and LiDAR tensors and the available cached flood rasters. The public summary alone is insufficient. The previous training output is unnecessary. Review source permissions, provider quota and settings, then set `REVIEWED = True` and run all. Default budget is 180 minutes. Save the entire private output containing `sensors1822-data/ready.json`.
2. Import **queue** into a private T4 x2 notebook. Attach only that matching new CPU output for the first run. Internet can be off. Review settings, set `REVIEWED = True` and run all. Workers run independently in study order, with 23 and 22 jobs. The default 90 minutes is per invocation. Plan for more than one session if needed. The time limits are cooperative and exclude no work, but I/O, final scoring and verification can run past them. End idle sessions manually.
3. To pause, interrupt the cell once and wait for saving to finish. Rerun in place or save the complete private output before leaving. In a new session attach the paused output **in addition** to the inputs for that step. Set `RESUME_FROM_PRIVATE_OUTPUT = True` with the same notebook version and compatible Torch environment. Only restore your own outputs. CPU resumes at completed dataset boundaries with reusable cached downloads. GPU saves model state, optimizer, best parameters, random states, example order and batch offset at cooperative pause and about every three minutes during training. A hard shutdown can lose unsaved work. Scoring can restart.
4. Keep `sensors1822-kaggle` privately. Both lane files should show completion. Check for `weights.json`, `summary.json` and `registry.json`. Expect 450 epoch snapshots plus 45 selected checkpoints. Keep all normalizations, expert logits and router decisions. Only share reviewed aggregate reports.

## Five studies

All experts train from scratch with seeds 42, 137 and 2026 for ten epochs. Splits, classes, geometry or objectives have changed. Reusing individual fitted parents could contaminate the new comparisons. Normalization and inverse square-root class weights capped at 20 are estimated from training examples only.

| Study | Data and evaluation | Three experts |
| --- | --- | --- |
| 18 | [BreizhCrops processed mirror](https://huggingface.co/datasets/sokhymera/breizhcrops/tree/499dcbac64d7b96f6db89ae6804952f363b835d1). FRH01 + FRH03 train, FRH04 validation, FRH02 test. Ten bands and 25 dates. Up to 6,000 parcels per class per region. | TCN, GRU, hybrid |
| 19 | [PanBench](https://huggingface.co/datasets/XavierJiezou/pansharpening-datasets/tree/de64fdad7fa8aa4606ad50795d628fa1cd6b5d0c). Inherit WV3/WV4 train and validation, split GF1 and WV2 into training and validation, reserve all 94 IN tiles for test. Clip and scale each tile between percentiles 2 and 98. | CNN, dilated, residual |
| 20 | [USGS 3DEP](https://registry.opendata.aws/usgs-lidar/) on the same California, Oregon and Washington sites. Normalize radius and height by neighbor 48. Include local slope, relative elevation and above-query indicators. Record radius, height span and ground prevalence by site. | Neighborhood statistics, multiscale, attention |
| 21 | [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) hand-labeled scenes. Map water extent from Sentinel-1 VV/VH. Average clipped radar in 2 by 2 blocks, use nearest labels and mask blocks with any invalid input. Evaluate water IoU at 256 by 256. | Local CNN, dilated context CNN, compact U-Net |
| 22 | [Salinas via HybridSN](https://github.com/gokriznastic/HybridSN/tree/8e9fd37cdcbff5f9717433cddb83f5215f9ec54e/data). Train and test on spatially disjoint 5 by 5 blocks within one new 204-band scene, 16 labeled classes. | MLP, spectral convolution, wide MLP |

Sensors18 reports nine-class macro F1 plus the mean F1 for the seven common labels. Test support for IDs 4 and 6 is only 6 and 18. Treat those scores as exploratory. Sensors19 reuses previously inspected imagery and IN has few water samples. Sensors20 retains uncertainty in class 1 ground labels. Sensors21 measures water extent rather than flood causation. Sensors22 is an independent dataset benchmark within a single scene. Adjacent blocks can be correlated. No official leaderboard comparison follows from these protocols.

Review the original sources, licenses, mirror terms and rights for private Kaggle processing and trained artifacts. Prior manifest and input files are checked against their recorded digests. New Salinas files are checked against revision-specific Git blob IDs. Redistribution permissions remain unverified.

For Sensors22, remove every occurrence of a 204-band spectrum present in multiple splits after assigning the spatial blocks. Keep within-split repeats. The pinned run excluded 1,000 training, 698 validation and 573 test pixels. The remaining splits contain 31,250, 10,486 and 10,122 pixels respectively, each covering all 16 classes. The manifest records these exclusions under `tasks.hyper.diagnostics.excluded_cross_split`.

## Router V5

Validation examples are shuffled deterministically and partitioned by example or SAR scene. Half select epoch checkpoints, one quarter selects an equal-weight subset of one to three experts and one quarter calibrates temperature, predicted-class confidence cutoffs and a shift threshold. The subset objective is macro F1 or water IoU minus 0.002 per additional expert. All experts run in the benchmark. Saved policies can run the selected subset alone.

Calibration uses a pooled fallback for sources with fewer than 32 calibration observations. Classes with fewer than 20 predicted observations share a confidence threshold. Dense selection and calibration use up to 65,536 valid pixels per fold. Pixels from a scene are correlated. An example beyond the calibration 97.5th percentile of standardized descriptor distance is rejected, as are predictions below the calibrated tenth confidence percentile. No minimum coverage is guaranteed.

Read full test scores alongside retained scores, coverage per true class, source reports, shift flags and ten-bin calibration error before and after scaling. Null retained metrics mean no accepted examples. For SAR, map the flattened router probabilities and decisions back using the saved valid-pixel mask. Independent replication remains necessary.

Rebuild with `python tools/build_kaggle_sensors1822.py`. Run focused tests with `python -m pytest tests/test_sensors1822.py`.
