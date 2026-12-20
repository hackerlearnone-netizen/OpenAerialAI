# Parallel L4 studies after Tracks A and B

Use the private Drive that holds the [original A/B results](COLAB_RESULTS_TRACKS_AB_2026-12-20.md).
The root is `MyDrive/OpenAerialAI/adaptation-v1`. Keep `cache/` and `tracks-v1/`
intact. Use fresh runtimes and run the settings cell before the execution cell.
Review the source, model terms and budget before setting `SOURCE_AND_WEIGHT_REVIEW=True`.
Keep all datasets, checkpoints and Drive access private.

## 1. Prepare once on CPU

Open [study_prepare](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/study_prepare.ipynb).
Use `SCOPE="three+public"` and `APPROVED_ACTION="prepare-three+public"` to stage everything.
For the three studies alone, leave `SCOPE="three"` and type `prepare-three`.
The CPU job verifies the A/B inputs, stages up to 2.85 GB of larger weights
and checks gradients before marking the weights ready. Public data adds about
650 MB of cached tensors. Allow extra Drive space for results.
Wait for completion and Drive sync. If several A or B runs match, set
`A_RUN` and `B_RUN` to the original folder names in preparation and fusion.
To stage just the benchmark later, use `public` and `prepare-public`.

## 2. Launch independently

| Colab notebook | APPROVED_ACTION | Default cap | Main question |
|---|---|---:|---|
| [Stability](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/study_stability.ipynb) | `stability` | 95 min | Does rank 16 consistently win? |
| [Fusion](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/study_fusion.ipynb) | `fusion` | 85 min | Does S2 correct more errors than it introduces? |
| [Screen](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/study_screen.ipynb) | `screen` | 95 min | Which larger spectral encoder warrants more training? |

Use one L4 per notebook. Sequential execution also works if quota is limited.
Set `UNITS_PER_HOUR` to the displayed rate, `AVAILABLE_UNITS` to the balance
and `APPROVED_UNITS` to the allowance for this job, at least rate × minutes / 60.
Check that the combined allowances fit the balance. The three defaults total
275 GPU minutes. These are time limits including setup. Billing can extend
through startup and shutdown. Check active sessions after automatic disconnect.

Shared inputs are read-only during training. Keep the same `RUN_ID` across
different jobs if desired. Never run the same job and ID twice concurrently.
Look under `studies-v2/<job>/<RUN_ID>/` for `progress.json` and the completed
`summary.json`. A retry with the same source, runtime, inputs and ID can reuse
completed fits. Interrupted fits restart. Share the summaries for analysis.

### How to interpret the studies

* Stability uses five new seeds per configuration. Compare ranks 8, 16 and 32
  at 0.0005, then two other learning rates and rotations/reflections for rank 16.
  Report mean, standard deviation and the five-model ensemble separately.
* Fusion pairs three original DINOv2 rank-16 seeds with the same TerraMind Tiny
  S2 adapter. Compare probability mixtures, conditional inference, learned
  heads and joint tuning against the corresponding RGB run. Mixture weights
  and routing thresholds come from the policy split. Inspect paired errors,
  NLL and inference cost. The spectral checkpoint is shared across all seeds.
* Screen gives [TerraMind Base](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base)
  and [Prithvi EO 2.0 300M](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M)
  six epochs each with LoRA. Rank by validation NLL and review memory and latency.
  Repeat promising candidates across seeds on L4 before considering a B200.

## 3. Run the optional public benchmark

Use [study_benchmark](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/study_benchmark.ipynb)
once per task on L4, with a 100-minute default cap per task. Outputs use
`studies-v2/benchmark/<task>-<RUN_ID>/`. Both tasks start from the original
pretrained encoders. Previous EuroSAT adapters could have seen public test images.

| TASK | APPROVED_ACTION | Train / validation / test | Supervised comparison |
|---|---|---|---|
| [ucmerced](https://github.com/torchgeo/torchgeo/blob/main/torchgeo/datasets/ucmerced.py) | `benchmark-ucmerced` | 1260 / 420 / 420 | 21 classes, 224 px. Frozen DINOv2, MobileNetV3 and TerraMind Tiny with trained heads, plus DINOv2 LoRA rank 16 |
| [eurosat](https://github.com/torchgeo/torchgeo/blob/main/torchgeo/datasets/eurosat.py) | `benchmark-eurosat` | 16200 / 5400 / 5400 | 10 classes, standard RGB split, frozen DINOv2 versus LoRA rank 16 |

These are supervised scene classification tasks. Each configuration uses three
seeds, 12 epochs and validation NLL for checkpoint selection. Report all seeds,
mean accuracy, standard deviation, macro F1, per-class F1 and confusion matrices.
The aerial family is experimental. No object detection or segmentation is evaluated.

## Where the project stands

The best of 24 internal trials scored 848/900 on a geographic EuroSAT subset
after training on 2,500 examples. Rank-16 accuracy ranged from 91.6% to 94.2%.
The same winner's 77.5% UC Merced transfer result used only forest and river
as ground truth, with ten possible outputs. Both test sets have informed development.
The new public splits support reproducible comparisons, but reuse collections
already explored. Keep the geographic stress test alongside them.

[Neumann et al., Table 4](https://arxiv.org/pdf/1911.06721) reported 99.20% on
EuroSAT and 99.61% on UC Merced. Compare directly only after matching inputs,
training sizes, splits and evaluation rules. These figures cannot establish our
rank. For a stronger independent check, lock the recipe before trying an unseen
collection such as RESISC-45.

Regenerate with `python tools/build_studies.py` and run `python -m pytest tests/test_studies.py`
with the project installed or `src` on the Python path.
