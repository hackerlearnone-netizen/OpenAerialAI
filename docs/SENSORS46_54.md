# Sensors46–54 and Router V15 • private Colab queue

[Previous results](SENSORS37_45_RESULTS.md) · [CPU notebook](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors46_54_prepare.ipynb) · [L4 or A100 notebook](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors46_54_queue.ipynb)

1. Use the same Drive as the two previous full runs. Keep the complete data and runs (including 29/fusion and 32/als) under `MyDrive/OpenAerialAI/sensors-next/sensors2836-v1/28-29-30-31-32-33-34-35-36` and the data and runs under `sensors3745-v1/37-38-39-40-41-42-43-44-45` in that same parent. A summary alone cannot resume training. Only use your own trusted files.
2. Review the credits and terms below. Set `REVIEWED = True` in each notebook. Run all on CPU first. Wait for Ready. The CPU checks the older inputs and winner digests, retrieves an ImageNet encoder, reconstructs laser neighborhoods and prepares additional evaluation areas. Completed preparation groups are reused. An unfinished group can repeat.
3. Select L4 or A100, enter the current Resources rate for `CU_PER_HOUR` and run all. Keep the full ordered list. The 90-minute default applies per GPU session. The shared estimated 60 CU ledger in `sensors-next/budget.json` includes previous usage. Billing can differ. Use one writer per ledger. Kaggle is independent.
4. To pause interrupt once and allow saving and Drive synchronization. Restart with matching source, data, task order and PyTorch version. Update the rate when switching GPU. Batch position, optimizer and RNG state resume from the latest saved checkpoint. Abrupt disconnects can lose recent work. Interrupted scoring can repeat.
5. Keep all of `sensors4654-v1/46-47-48-49-50-51-52-53-54` private. Inspect `runs/progress.json`, `weights.json`, `router-v15.json`, `benchmark.json` and the final `summary.json`. Full runs retain 154 epoch files plus 16 selection snapshots, including the fold models. Keep the prior checkpoints too. No upload or automatic deployment of models is included.

| Stage | Experiment |
| --- | --- |
| 46 | Frozen ImageNet ResNet18 RGB features at two scales, trainable thermal branch and segmentation head. |
| 47 | Continue 46 with rare-window sampling and stronger Dice loss. The two changes are evaluated together. |
| 48 | Train a spatial gate over frozen 39-optical and 39-all logits using all nine prepared channels. |
| 49 | Append horizontal radius, mean vertical offset and vertical variation for the nearest 8 and 48 returns to the eight previous forest inputs. |
| 50 | Continue 41-nm with noise and band masking. Separately compare four-class models trained on Houston, selected on Pavia University and tested on Washington DC. This adds those sensor streams to the queue using the existing Sensors34 arrays. No wavelength equivalence or new five-class sensor is claimed. |
| 51 | Continue 42-siamese with a residual decoder using full-resolution image differences. |
| 52 | Split the four training events into two disjoint pairs. Train four architectures from scratch on each pair, select epochs with the original validation split and score the opposite pair. No full-data weights enter these folds. |
| 53 | Compare each model and a fixed uniform probability mean of up to three experts (see BLEND in models.py). Weight mean domain performance 50%, weakest domain 25%, pooled performance 25%. For change, average this statistic across the ordinary validation report and both held-out folds. Freeze the choices and hashes. |
| 54 | Compare the frozen decisions with each candidate on all pixels or samples. New geography includes MU_18 and WorldCover N48E016 and N50E014. Other tests, including KA_01 and Brussels, are repeated. These are exploratory benchmarks. |

V15 expects the declared family, prepared channel order and available indices. Unavailable channels exclude incompatible candidates. Ties use the candidate order. The ensemble costs more inference time. Within a single-domain validation set the domain weighting cannot estimate between-site variance. The folds use a smaller training set and shorter schedule than the final models. They measure transfer across known events. No test score selects a candidate.

Retain the [earlier data and processing credits](FRONTIER.md), [TUFSeg credits](RETRAIN2.md), [spectral library credits](SENSORS37_45.md) and [source record for MU_18](https://zenodo.org/records/10814413). Additional inputs include [ESA WorldCover composites](https://esa-worldcover.org/en/data-access), [Krkonoše measurements](https://zenodo.org/records/15591546) and [TorchVision ResNet18 ImageNet weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html). Review pretrained weight and training-data terms separately before considering any release. Rebuild with `python tools/build_sensors4654.py`.
