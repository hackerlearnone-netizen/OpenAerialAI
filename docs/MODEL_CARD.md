# OpenAerialAI research model card | v0.15.0 (historical core and subsequent reports)

**Documentation update 2026-12-22:** The sections below preserve the original v0.15 research scope and evidence. Later reported extensions are indexed in [PROJECT_HISTORY.md](PROJECT_HISTORY.md) and the [results directory](../results/). Results are reported, not independently reproduced in this review. Planning-only sections describe their historical state and do not override later dated measurements. No trained weights or imagery are published in the repository; see [MODEL_PROVENANCE.md](MODEL_PROVENANCE.md) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for archived evidence and limitations. No new uses or deployments are approved.

This repository provides experimental code and aggregate results. It distributes no trained weights or imagery.

## Intended use

Research on scene-level environmental land cover in the EuroSAT RGB classes Forest, HerbaceousVegetation and SeaLake. The synthetic CPU smoke test exercises the pipeline only. The real-data studies compare a small CNN, frozen DINOv2-Small, TerraMind-Tiny RGB and MobileNetV3-Small with trained linear heads, equal-weight probability mixtures and scene-level gates using global RGB statistics.

## Evidence

The [initial pilots](COLAB_RESULTS_2026-12-19.md) used an exploratory internal split. In the [v0.14 follow-up](COLAB_RESULTS_V014_2026-12-19.md), the fixed triple gained 1.33 accuracy points over DINOv2 on a separate 900-example sample holdout (paired exact p = 0.148). The calibrated triple achieved 0.941 accuracy and macro F1 on 540 balanced EuroSATSpatial examples. Top-2 achieved 0.933 accuracy there. Fewer expert calls alone do not establish lower cost.

The [v0.15 paired study](COLAB_RESULTS_V015_2026-12-19.md) completed on NVIDIA L4 (`540` fresh `EuroSATSpatial` examples excluding the prior `540` v0.14 test tensors; `primary_point_targets_met: true`). Coarse `16×16` `top2` reached `0.9667` accuracy with `33.98%` lower median pass time/estimated units than `triple` (`0.9574`). At native `64×64`, `terramind` jumped `+7.04` pp (`0.9056 → 0.9759`, `p = 3.24e-8`), `terramind+mobilenet` reached `0.9796` accuracy/macro F1 (`CE = 0.0736`, `27.99%` faster than `triple`), and `top2` tied `triple` (`0.9778`) with `30.41%` savings. All six heads selected 32 epochs and interior extended temperatures (`0.30–0.45`).

## Completed extension — Land Cover Suite 1

[Land Cover Suite 1](COLAB_RESULTS_LANDCOVER_2026-12-20.md) completed all four
stages on NVIDIA L4 (`commit d2df1e4`): ten-class EuroSATSpatial `64×64` RGB
(`triple` `0.860`, `dino` `0.829`, `mobile` `0.813`, `terra` `0.683`),
confidence cascade (`targets_met: true`, `-0.89 pp` and `29.62%` savings vs `pair`,
though strictly dominated by `dino` alone), UC Merced Forest/River zero-shot
transfer (`dino` `0.630` Acc / `0.768` F1; `mobile` collapsed to `0.020` on
`Forest`), and 13-band Sentinel-2 vs visible summary features (`0.751` vs
`0.531`, `+22.0 pp`, exact `p = 3.67e-35`).

## Planned backbone adaptation

[RGB adaptation](ADAPTATION.md) compares frozen, low-rank, partial and full
updates for DINOv2, TerraMind RGB and MobileNetV3. The new registry supports
ten families with up to three experts each. Only satellite RGB is populated.
No adapted weights, GPU performance or new generalization results are claimed.

## Follow-up studies awaiting execution

The [three tracks](TRACKS.md) add RGB transfer and conditional routing,
a three-expert multispectral family and a separate paired DINOv2/Prithvi
fusion experiment. Spectral and fusion results have not been measured.
Model checkpoints and prepared datasets stay in the owner's private storage.

## Limitations and access

Published longitude-based partitions have no verified distance buffer. Prior random splits and backbone pretraining may overlap locations. Balanced classes, one dataset and limited samples constrain generalization. No external validation or production deployment. Exclude surveillance, targeting, localization of people or assets and operational decisions. Review [data governance](DATA_GOVERNANCE.md), third-party rights and [execution approval](EXECUTION_APPROVAL.md) before new runs.
