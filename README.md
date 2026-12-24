# OpenAerialAI

[Auto02, generalization tests, private packaging and Kaggle Sensors76–78](docs/NEXT_RELEASE_HE.md) · [Measured Auto01 public-split results](docs/AUTO_PUBLIC_HE.md). No leaderboard submission or public model release.

[Benchmark submission preparation](docs/BENCHMARK_SUBMISSIONS_HE.md) · Offline templates and validation for TorchGeo and GEO-Bench-2. Full-system eligibility is unconfirmed.

[Stable admission and release policy](docs/STABLE_HE.md) · [RESISC45 and multispectral research queues](docs/FOLLOWUP01_HE.md). No family has cleared release review. Every release requires testing the exact distribution on the applicable public benchmarks under their original rules.

[Run the full frozen Auto01 on public test splits](docs/AUTO_PUBLIC_HE.md) · Separate results for each benchmark, no expert training or leaderboard submission.

[Auto01 end-to-end evaluation](docs/AUTO01_HE.md) compares single experts, fixed family routing and automatic inference on the same mixed inputs. Private research candidate, mixed-input results pending; public-split results are reported separately above.

[Flagship RGB01 results and RGB02 Colab](docs/FLAGSHIP_RGB02_HE.md) · [EuroSAT RGB comparison](results/flagship_rgb_comparison.csv) — 98.09% on 5,400 test images, eighth in a local comparison with 103 published models.

Founded and led by **Yehuda Rubin (יהודה רובין)** ([public attribution](AUTHORS.md)).

**[מצב הפרויקט והוראות הרצה בעברית](docs/STATUS_HE.md)** · [Benchmark comparisons](docs/WORLD_BENCHMARKS_HE.md) · [MoE V31–36 results](docs/ROUND_MOE3136_HE.md) · [Kaggle V37–42 and detectors](docs/MOE_V37_42.md) · [Flagship Colab](docs/FLAGSHIP_RUN_HE.md)

## Multi-family routing

[Router V6](docs/ROUTER_V6.md) runs compatible specialists on prepared inputs. [Router V7](docs/ROUTER_V7.md) learns when to consult a second representation for BreizhCrops. On 23,088 filtered FRH04 parcels, V6 adaptive ten-band inference led with 77.80% macro F1 versus 77.07% for V7 and 75.58% for fixed averaging. [V6 results](results/router_v6_pilot.json) · [V7 results](results/router_v7_pilot.json). Model files and the learned routing policy remain private.

## OpenAerialAI Open Weights v2 (preview)

Weights remain private pending [review and explicit owner approval](docs/DATA_GOVERNANCE.md#publication) · [CPU instructions](releases/open-weights-v2/README.md) · [100 file manifest](releases/open-weights-v2/manifest.json) · [Credits and terms](releases/open-weights-v2/NOTICE)

The v2 ZIP includes all 42 v1 files plus 58 additions across radar, crop time series, multispectral data and LiDAR. There are 87 complete models and 13 heads for separately downloadable encoders. Six adapted MoCo networks use CC BY 4.0. The other 94 files use Apache-2.0.

## OpenAerialAI Open Weights v1

[Download 42 classifiers](https://github.com/yehuda-rubin/OpenAerialAI/releases/tag/open-weights-v1) · [CPU quick start and model card](releases/open-weights-v1/README.md) · [Model manifest](releases/open-weights-v1/manifest.json) · [Attribution](releases/open-weights-v1/NOTICE)

The named ZIP includes 12 radar land-cover models, 15 thermal presence models and 15 Crop time-series models. Original v1 weights and inference code are licensed under Apache-2.0. Use the release asset for inference. Source archives contain the packaging code and metadata.

## Sensor benchmarks

[Vision4b and Sensors09 measured results](docs/KAGGLE_RESULTS_VISION4_SENSORS09.md) cover retrieval, vehicle tracking and thermal transfer. The [Vision5–9 Kaggle guide](docs/VISION59.md) describes AID search, cross-camera VeRi retrieval, interrupted tracks, LLVIP evaluation and the full-frame pilot.

[Sensors14–17 results](docs/KAGGLE_RESULTS_SENSORS14_17.md) cover geographic transfer, unfamiliar sensors and Router V4 coverage. [Sensors18–22](docs/SENSORS1822.md) adds nine-class crop studies, PAN adaptation, LiDAR diagnostics, radar water masks, Salinas and Router V5. See the [model registry](docs/MODEL_REGISTRY.md) for historical references and private checkpoint loading.

[Vision4 on Kaggle](docs/VISION4.md) evaluates visual search, vehicle tracking and within-video vehicle re-identification. The private CPU and dual-T4 notebooks include three experts per family, saved retrieval indexes and resumable training.

[Vision3 on Kaggle](docs/VISION3.md) prepares native small-object detection crops, two-date building masks and paired radar and optical flood scenes on CPU. Two resumable T4 workers train nine models and retain every epoch.

[Sensors10–13 results](docs/KAGGLE_RESULTS_SENSORS10_13.md) cover 45 completed trials. The [Sensors14–17 Kaggle guide](docs/SENSORS1417.md) describes CPU preparation, two independent T4 queues, checkpoint recovery and Router V4 abstention on unfamiliar inputs.

## Project provenance, licensing and contribution records

- [Authorship](AUTHORS.md) · [Changelog](CHANGELOG.md) · [Contribution guidance](CONTRIBUTING.md)
- [Project history](docs/PROJECT_HISTORY.md) · [IP record](docs/INTELLECTUAL_PROPERTY.md) · [Model provenance](docs/MODEL_PROVENANCE.md)
- [Third-party license review](docs/THIRD_PARTY_LICENSES.md) · [Canonical license references](licenses/README.md) · [Evidence manifests](manifests/README.md)
- [Private IP preservation checklist](docs/PRE_SERVICE_IP_CHECKLIST.md) · [Background IP schedule template](docs/BACKGROUND_IP_SCHEDULE_TEMPLATE.md)

Documentation snapshot only; no new experiment, weight distribution or license grant. Original code remains under [Apache-2.0](LICENSE); third-party terms are separate.

## Sensors05 through Sensors08 results and Router V3

Read the [measured results](docs/KAGGLE_RESULTS_SENSORS05_08.md) and the
[Sensors09 through Sensors13 guide](docs/SENSORS913.md) before importing
[CPU preparation](notebooks/kaggle_sensors09_13_prepare.ipynb) and the
[dual-T4 queue](notebooks/kaggle_sensors09_13_queue.ipynb). Mixed FLIR training
requires separate review and is off by default.

## Sensors04 results and Sensors06 through Sensors08

Read the [Sensors04 report](docs/KAGGLE_RESULTS_SENSORS04.md) and
[external evaluation guide](docs/SENSORS68.md). Attach both private Sensors04
outputs to [CPU preparation](notebooks/kaggle_sensors06_08_prepare.ipynb), then
attach the prepared bank to the [dual-T4 queue](notebooks/kaggle_sensors06_08_queue.ipynb).

## Maps23 results and Maps04

The [Maps23 report](docs/COLAB_RESULTS_MAPS23.md) compares detection and
segmentation with Maps01. [Maps04](docs/MAPS04.md) continues the detector
and land model using the existing Drive cache. Run [CPU preparation](https://colab.research.google.com/github/yehuda-rubin/OpenAerialAI/blob/main/notebooks/maps04_prepare.ipynb)
before the [L4 or A100 queue](https://colab.research.google.com/github/yehuda-rubin/OpenAerialAI/blob/main/notebooks/maps04_queue.ipynb).

## Maps01 results and Maps02 through Maps03

Read the [Maps01 measurements](docs/COLAB_RESULTS_MAPS01.md) and the
[continuation guide](docs/MAPS23.md). Run [CPU preparation](https://colab.research.google.com/github/yehuda-rubin/OpenAerialAI/blob/main/notebooks/maps23_prepare.ipynb)
before the [L4 or A100 queue](https://colab.research.google.com/github/yehuda-rubin/OpenAerialAI/blob/main/notebooks/maps23_queue.ipynb).

## Sensors03 results and Sensors05

The [Sensors03 report](docs/KAGGLE_RESULTS_SENSORS03.md) covers all nine measured
fits. [Sensors05](docs/SENSORS05.md) reuses the two private Sensors03 outputs for
LiDAR and panchromatic continuation on two T4s. [Import the Kaggle notebook](notebooks/kaggle_sensors05.ipynb).

## Sensors02 results and the next Kaggle runs

The [measured Sensors02 report](docs/KAGGLE_RESULTS_SENSORS02.md) compares
continued fits and simulated routing. Start [Sensors03 or Sensors04](docs/SENSORS34.md)
independently. Each has a CPU preparation notebook and a resumable dual-T4 queue.

## Sensors01 measured results and Sensors02

All nine [Sensors01 fits](docs/KAGGLE_RESULTS_SENSORS01.md) finished on Kaggle.
The [Sensors02 notebook](notebooks/kaggle_sensors02.ipynb) continues the saved
weights on two T4s and compares validation-selected routing with individual
experts. See the [input and resume guide](docs/SENSORS02.md).

## Router V2 and Champions

After Smart02, [prepare on CPU](notebooks/champions_prepare.ipynb) and run
[Router V2 followed by Champions](notebooks/champions_queue.ipynb) on one L4,
A100 or G4. The queue retains the best training weights for each new seed.
See the [run guide](docs/CHAMPIONS.md).

## Sensors · SAR, thermal and satellite time series

[Prepare data on CPU](notebooks/sensors_prepare.ipynb), then run the
[resumable L4/A100/G4 queue](notebooks/sensors_queue.ipynb). Three small
specialists per family train from scratch in sequence. See the
[run guide, data sources and limitations](docs/SENSORS.md).

For Kaggle, use [Sensors CPU](notebooks/kaggle_sensors_prepare.ipynb) and
[Sensors T4 x2](notebooks/kaggle_sensors_queue.ipynb) with private outputs.

## Maps · segmentation and object detection

[CPU preparation](notebooks/maps_prepare.ipynb) and the independent
[L4/A100/G4 queue](notebooks/maps_queue.ipynb) train on LandCover.ai and
VisDrone-DET, then reuse H–L Burn Scars when available. See the
[run guide, evaluation protocol and inference example](docs/MAPS.md).
Colab results are pending.

## Open-weight benchmark queue (`smart02` measured)

See the [measured `smart02` results](docs/COLAB_RESULTS_SMART02_2026-12-21.md),
[full CSV](results/smart02_2026-12-21.csv) and [router bundle](results/smart02_2026-12-21_bundle.json)
(`complete: true`, `60` panel dirs, **`30.854 / 80 CU`**;
`ucmerced` **`0.9929`**, `ms13` `terra_base-lora` **`0.9911`**, `aid` router **`0.9890`**,
`eurosat` router **`0.9865`**, `ms6` `prithvi_300-full` **`0.9837`**,
`resisc45` router **`0.9649`**, `burn` `prithvi_300-full` **`0.8951` mIoU**, `benv2` `large-lora` **`0.6755` mAP**).
Read the [protocol, prerequisites and model registry](docs/ARENA.md).
Run [CPU preparation](notebooks/arena_prepare.ipynb) once, then the
[L4, A100 or G4 queue](notebooks/arena_queue.ipynb). The default `smart` profile
automatically promotes candidates within an estimated 80 CU budget.
Choose `screen` separately for the wider fixed benchmark.
Public dataset splits and local adaptations are identified separately.

## H through L · one L4 or A100, 90 minutes per session (measured)

See the [measured `hl01` results](docs/COLAB_RESULTS_HL_2026-12-21.md) and
[summary JSON](results/hl_2026-12-21_summary.json) (`H` `TerraMind Base aug2` **`0.9919 ± 0.0007`**, peak **`0.9924`**;
`I` `base-partial` `0.9508` / `large-lora` `0.9487`;
`J` conditional 3-expert **`0.9648`** at `6.23 s/1k`;
`K-aid` zero-shot router `0.8967` / linear probe **`0.9620`**;
`K-benv2` `0.5690` macro AP / `0.6552` micro F1;
`L-land` `0.2064` mIoU; `L-burn` **`0.8426` mIoU / `0.9098` Dice**).
After [D–G results](docs/COLAB_RESULTS_DG_2026-12-20.md), use
[CPU preparation](notebooks/hl_prepare.ipynb) and the [serial queue](notebooks/hl_queue.ipynb).
Read the [run guide](docs/HL.md) for the data, models, budget and resume procedure.
The segmentation pilots predict land cover and burned areas. They do not detect individual vehicles.

## D through G on one L4 (measured)

See the [measured `dg01` results](docs/COLAB_RESULTS_DG_2026-12-20.md) and
[summary JSON](results/dg_2026-12-20_summary.json) (`D` `TerraMind Base partial` `0.9591` test / `0.9700` fresh;
`E` `conditional` `0.9636` / `pair` `0.9631` test & `0.9720` fresh;
`F-eurosat` `dino-lora16` `0.9805`; `F-ms` `terra-base-lora8` **`0.9898`**;
`F-ucmerced` `dino-lora16` **`0.9833`**; `G-resisc45` `dino-lora16` **`0.9353`**).
Run [CPU preparation](notebooks/dg_prepare.ipynb) once and launch the
[automatic L4 queue](notebooks/dg_queue.ipynb). See the [run guide and resume instructions](docs/DG.md).

## Three parallel L4 studies and public benchmarks

After [the measured A/B runs](docs/COLAB_RESULTS_TRACKS_AB_2026-12-20.md),
follow the [new run guide](docs/STUDIES_V2.md). Run [CPU preparation](notebooks/study_prepare.ipynb)
once, then launch [stability](notebooks/study_stability.ipynb),
[RGB + Sentinel-2 fusion](notebooks/study_fusion.ipynb) and
[larger encoders](notebooks/study_screen.ipynb) independently.
The optional [public benchmark](notebooks/study_benchmark.ipynb) starts the
high-resolution aerial RGB family on all 21 UC Merced classes. No B200 is needed.

## Previous A/B setup

Follow the [run guide](docs/TRACKS.md). Start with [CPU preparation](notebooks/track_prepare.ipynb)
in AB mode. Then run [A · RGB](notebooks/track_A.ipynb) and
[B · multispectral](notebooks/track_B.ipynb) on independent L4 sessions or sequentially.
The original Track C notebooks are deferred.

Research-stage, open-source-oriented software for environmental Earth observation. The initial scope is **coarse, non-identifying environmental analysis** of documented, authorized satellite-derived reflectance summaries (vegetation, soil, water and land cover). It is not a trained general-purpose image interpretation model, and it is not intended for surveillance, individual localization, targeting, or operational decision-making.

## Initial RGB expert adaptation

Start with [CPU preparation](notebooks/adapt_01_prepare_cpu.ipynb), then
[GPU training](notebooks/adapt_02_train_gpu.ipynb) on L4. Read the
[schedule and checkpoint guide](docs/ADAPTATION.md) first. The registry
supports up to three experts per family.

## Status — v0.15 & Land Cover Suite 1 measured

Open the [self-contained Colab notebook](notebooks/colab_landcover.ipynb)
after reading the [run guide](docs/LANDCOVER_SUITE.md).

> **Measured Colab results (2026-12-19 – 2026-12-20):**
> - **v0.11.0 (initial runs):** [docs/COLAB_RESULTS_2026-12-19.md](docs/COLAB_RESULTS_2026-12-19.md) and [results/colab_2026-12-19_summary.json](results/colab_2026-12-19_summary.json) (scratch CNN, DINOv2, TerraMind, MobileNetV3, fixed dual/triple `0.928` Macro F1, uncalibrated router `0.862`).
> - **v0.14.0 (confirmatory, calibration/routing & EuroSATSpatial):** [docs/COLAB_RESULTS_V014_2026-12-19.md](docs/COLAB_RESULTS_V014_2026-12-19.md) and [results/colab_2026-12-19_v014_summary.json](results/colab_2026-12-19_v014_summary.json) (`calibrated_triple` `0.941` Macro F1 on `EuroSATSpatial`, `calibrated_top2` ties `fixed_triple` at `0.916` with 33% fewer calls).
> - **v0.15.0 (paired `16×16` vs `64×64` efficiency & calibration):** [docs/COLAB_RESULTS_V015_2026-12-19.md](docs/COLAB_RESULTS_V015_2026-12-19.md) and [results/colab_2026-12-19_v015_summary.json](results/colab_2026-12-19_v015_summary.json) (`primary_point_targets_met: true`; `64×64` `terramind+mobilenet` **`0.9796`** Acc/F1, `64×64` `terramind` **`0.9759`** fastest single expert).
> - **Land Cover Suite 1 (10-class RGB, cascade, UC Merced, 13-band spectral):** [docs/COLAB_RESULTS_LANDCOVER_2026-12-20.md](docs/COLAB_RESULTS_LANDCOVER_2026-12-20.md) and [results/landcover_2026-12-20_summary.json](results/landcover_2026-12-20_summary.json) (`triple` `0.860`, `dino` `0.829` & best UC Merced transfer `0.630`/`F1=0.768`, `cascade` `targets_met: true`, 13-band `+22.0 pp` over visible `p=3.67e-35`).
> - **RGB Adaptation v1 (`frozen`/`lora`/`partial`/`full` + DINOv2 cascade):** [docs/COLAB_RESULTS_ADAPTATION_2026-12-20.md](docs/COLAB_RESULTS_ADAPTATION_2026-12-20.md) and [results/adaptation_2026-12-20_summary.json](results/adaptation_2026-12-20_summary.json) (`dino partial` **`0.8978`**, `dino lora` **`0.8889`**, `terra lora` `+15.44 pp`; DINOv2→TerraMind cascade **`0.9044` Acc / `0.9031` F1** forwarding only **`8.9%`**, `29.41%` faster than pair).
> - **Tracks A & B (RGB robustness/sweep & native 13-band spectral):** [docs/COLAB_RESULTS_TRACKS_AB_2026-12-20.md](docs/COLAB_RESULTS_TRACKS_AB_2026-12-20.md) and [results/tracks_AB_2026-12-20_summary.json](results/tracks_AB_2026-12-20_summary.json) (`dino-r16-s20261223` peak **`0.9422` test / `0.960` fresh / `0.775` UC Merced**; `TerraMind-tiny S2L1C lora` **`0.8989`** vs `Prithvi-tiny lora` `0.8000`).
> - **STUDIES_V2 (`screen`, `fusion`, `stability`):** [docs/COLAB_RESULTS_STUDIES_V2_2026-12-20.md](docs/COLAB_RESULTS_STUDIES_V2_2026-12-20.md) and [results/studies_v2_2026-12-20_summary.json](results/studies_v2_2026-12-20_summary.json) (**`TerraMind-1.0-base` `0.9489` test / `0.965` fresh in 6 ep / `26s`** — crushed `Prithvi-300M` `0.8700`; `dino r=16` beat `r=8` across all 3 splits including `+4.8 pp` on UC Merced).

The [v0.15 handoff](docs/EFFICIENCY_V015.md) and [dedicated notebook](notebooks/colab_efficiency_v015.ipynb)
cover temperature scaling, head training budgets, paired 16×16 and 64×64 inputs,
and measured inference efficiency. See the v0.15 report above.

- [x] Initial GPU pilots, three frozen experts, ensembles and learned routing
- [x] Confirmatory holdout, calibrated routing and geographic evaluation
- [x] v0.15 benchmark and conclusions (balance change observed, invoice unknown)
- [x] Ten-class RGB, confidence cascade and spectral comparison
- [x] Independent external evaluation (UC Merced Forest/River)

## Historical v0.14 Colab suite

The [unified notebook](notebooks/colab_all_experiments.ipynb) sequences
the seven distinct research stages with one setup and a final aggregate
comparison. It requires actual owner approval of the suite, each specific
stage, setup, verified same-suite artifact reuse, source/model rights,
dependency review and reviewed Colab units. See [the fixed plan](docs/COLAB_SUITE.md) and
[static review](docs/STATIC_REVIEW.md). All approvals are blank by default;
after approval the unified notebook installs the reviewed candidate dependencies,
downloads the exact verified public files and runs the suite. No automatic retry/resume.
TerraTorch 1.2.5 now pins TorchGeo 0.8.1 and timm 1.0.15; see the recorded L4 environment above. The standalone local-input notebooks remain unchanged in behavior.

## Confirmatory evaluation (measured in v0.14)

The [measured December 19 results](docs/COLAB_RESULTS_2026-12-19.md)
are preserved. The optional [confirmatory evaluation](docs/CONFIRMATORY_EVALUATION.md)
uses a new fixed sample-disjoint 900-example coarse natural-cover holdout,
unchanged heads and fixed mixtures, plus a paired comparison of the triple
against DINOv2. It requires separate explicit approval and accepts no
arbitrary imagery. The prior 180-example test is exploratory.

## Calibration and learned routing (measured in v0.14)

The [calibration/router study](docs/CALIBRATION_ROUTER.md) adds
separately approved temperature scaling and two small correctness-
supervised gates (top-1 and top-2). It compares them against the fixed
triple on a new 900-example sample-disjoint test, excluding the original
splits and the reserved v0.12 holdout. All backbones/heads remain frozen
and the fixed coarse natural-cover scope is unchanged.

## Geographic evaluation (measured in v0.14)

The [published EuroSATSpatial study](docs/SPATIAL_EVALUATION.md)
uses the reviewed longitude-based train/validation/test membership
lists from TorchGeo. New heads and calibration/gates are trained
without the spatial test region, then compared on 540 balanced
coarse natural-cover samples. No old random heads, extra imagery
archive or inferred coordinates.

## First training

The [first training proposal](docs/FIRST_TRAINING.md) is a deliberately small **CPU-only smoke test**: train a classifier on fixed artificial aggregate reflectance examples, evaluate held-out synthetic examples, and return a JSON checkpoint and metrics. No external datasets, raw imagery, GPU, or pretrained weights are used. Passing the smoke test would demonstrate only that the pipeline operates, not real-world remote-sensing accuracy.

For the first CPU-only experiment, prefer a standard Colab or Kaggle CPU runtime or a local machine. See the [portable provider guide](docs/COMPUTE_PROVIDERS.md) and the [Colab notebook](notebooks/colab_first_training.ipynb) / [Kaggle notebook](notebooks/kaggle_first_training.ipynb). All use the same synthetic training routine and can save the same JSON report without a Modal account.

No execution is automatic. The pinned optional Modal SDK is loaded by the launcher only after explicit approval checks. The training job is attached, ephemeral and limited to one container. The proposal reserves $0.25 of the $30 monthly project limit; real billing is not guaranteed by local estimates.

**Do not run anything unless the project owner has approved that specific action.** Review [execution control](docs/EXECUTION_APPROVAL.md). Commands and resource settings for later authorized use are in [the proposal](docs/FIRST_TRAINING.md).

## Real-imagery GPU pilot — separately approval-gated

The [GPU proposal](docs/ENVIRONMENT_GPU_PILOT.md) and
[Colab GPU notebook](notebooks/colab_environment_gpu.ipynb) prepare a small
real-imagery experiment on the specified author-published EuroSAT RGB
archive. It is restricted to three natural cover categories, a coarse
representation, and one L4/A100 runtime. No archive is downloaded by the
code, and there is no arbitrary-image input, object detection, or
pretrained-weight download. Source rights, Colab budget and this exact
run must be approved separately.

## Low-budget transfer comparison — separately approval-gated

The [model-selection research and transfer proposal](docs/ENVIRONMENT_TRANSFER_PILOT.md)
and [Colab transfer notebook](notebooks/colab_environment_transfer.ipynb)
add an alternative to the tiny CNN: frozen DINOv2-Small features and a
1,155-parameter linear head trained on exactly the same fixed coarse
natural-cover dataset. Model weights are manually supplied, SHA-256 checked
and locally loaded; only the head is optimized and saved. No weights or
images are included or automatically downloaded. This needs its own explicit run approval.

## Second frozen-backbone candidate

The [comparison proposal](docs/ENVIRONMENT_MODEL_COMPARISON.md) and
[TerraMind notebook](notebooks/colab_environment_terramind.ipynb) prepare
an independent experiment on exactly the same fixed coarse data with
TerraMind-1.0-tiny, a 579-parameter head and a separate 300-second soft time
allowance. The optional report comparator reads completed aggregate metrics
only. Each run needs its own explicit approval.
The comparison proposal also documents the multi-expert research question.

## Fixed ensemble evaluation

The [ensemble proposal](docs/ENVIRONMENT_ENSEMBLE.md) and
[Colab notebook](notebooks/colab_environment_ensemble.ipynb) compare a
preregistered 50/50 soft vote against each completed 0.14.0 expert, on the
same ordered coarse test split with 0 new trainable parameters. The two
experts are loaded and evaluated sequentially. Only aggregate results are
saved. No new training, router or arbitrary-image inference is included.
Both independent pilots and the separate ensemble evaluation require
explicit approval.

## Additional low-budget CNN candidate

The [research proposal](docs/ENVIRONMENT_ADDITIONAL_EXPERTS.md) selects
MobileNetV3-Small as the inexpensive CNN comparison and documents why
EfficientNet-B0 and ConvNeXt-Tiny are deferred. The
[MobileNet notebook](notebooks/colab_environment_mobilenet.ipynb) trains
only its frozen-feature head. The separate
[five-way evaluation notebook](notebooks/colab_environment_threeway.ipynb)
compares the three experts, fixed dual and fixed triple soft votes on
one verified coarse test split. No learned router, new ensemble training,
arbitrary imagery or automatic jobs are included.

## Learned conditional expert research

The [router proposal](docs/ENVIRONMENT_LEARNED_ROUTER.md) and
[Colab notebook](notebooks/colab_environment_router.ipynb) add a
21-parameter nonspatial scene-level gate for the existing fixed
natural-cover study. It fits on validation only and executes exactly
one frozen expert per test sample. The standalone pilot compares
aggregate metrics with the verified completed five-way reference;
it is not a token-level MoE, a general aerial model or a deployable
service. The three expert runs, five-way evaluation and router each
require separate approval. No measured result exists.

## Repository

```text
src/openaerialai/     # registry, budget, spectral reference, synthetic training, launcher
notebooks/           # inert Colab and Kaggle notebooks (approval empty)
configs/             # draft future experiment (execution disabled)
data/                # source registry, not the underlying imagery
docs/                # research, limitations, proposals and approval procedure
tests/               # offline test source, no CI workflows
```

Python 3.11+ is sufficient; the offline package has no runtime dependencies. Modal is an optional dependency pinned to version 1.7.0. The separate TerraMind pilot needs a reviewed environment with optional TerraTorch 1.2.5; MobileNetV3 uses optional timm 1.0.15. No credentials, scheduled jobs, CI workflows, or deployment scripts are included.

## Rights and provenance

See the [weight release review](docs/WEIGHT_RELEASE.md) for decisions by dataset and model family, the [checkpoint table](results/weight_release_review.csv) for individual SHA-256 references, and the [Smart02 table](results/smart02_release_review.csv) for Colab benchmark rows. The v1 manifest identifies the current public release. The v2 manifest describes the planned release.

Our [dataset licensing policy](docs/DATA_GOVERNANCE.md#dataset-licensing-policy) reviews each source and release for the intended use. We check individual files only when a specific licensing concern calls for it.

Original code is Apache-2.0; external datasets and model weights retain their respective terms. A declaration in the registry is not permission to train, redistribute, or retrieve material. A reviewed source must be version-pinned with an attribution notice and explicit rights assessment. See [research](docs/RESEARCH.md), [data governance](docs/DATA_GOVERNANCE.md), and [model card](docs/MODEL_CARD.md).
