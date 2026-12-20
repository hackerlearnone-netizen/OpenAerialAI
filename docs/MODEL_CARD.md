# OpenAerialAI research model card | v0.15.0

This repository provides experimental code and aggregate results. It distributes no trained weights or imagery.

## Intended use

Research on scene-level environmental land cover in the EuroSAT RGB classes Forest, HerbaceousVegetation and SeaLake. The synthetic CPU smoke test exercises the pipeline only. The real-data studies compare a small CNN, frozen DINOv2-Small, TerraMind-Tiny RGB and MobileNetV3-Small with trained linear heads, equal-weight probability mixtures and scene-level gates using global RGB statistics.

## Evidence

The [initial pilots](COLAB_RESULTS_2026-12-19.md) used an exploratory internal split. In the [v0.14 follow-up](COLAB_RESULTS_V014_2026-12-19.md), the fixed triple gained 1.33 accuracy points over DINOv2 on a separate 900-example sample holdout (paired exact p = 0.148). The calibrated triple achieved 0.941 accuracy and macro F1 on 540 balanced EuroSATSpatial examples. Top-2 achieved 0.933 accuracy there. Fewer expert calls alone do not establish lower cost.

The [v0.15 paired study](COLAB_RESULTS_V015_2026-12-19.md) completed on NVIDIA L4 (`540` fresh `EuroSATSpatial` examples excluding the prior `540` v0.14 test tensors; `primary_point_targets_met: true`). Coarse `16×16` `top2` reached `0.9667` accuracy with `33.98%` lower median pass time/estimated units than `triple` (`0.9574`). At native `64×64`, `terramind` jumped `+7.04` pp (`0.9056 → 0.9759`, `p = 3.24e-8`), `terramind+mobilenet` reached `0.9796` accuracy/macro F1 (`CE = 0.0736`, `27.99%` faster than `triple`), and `top2` tied `triple` (`0.9778`) with `30.41%` savings. All six heads selected 32 epochs and interior extended temperatures (`0.30–0.45`).

## Planned extension

[Land Cover Suite 1](LANDCOVER_SUITE.md) expands the research scope to ten
EuroSAT scene labels, confidence-based conditional inference, an external
Forest/River transfer check and a matched visible versus 13-band comparison.
These experiments have no measurements yet. The external check covers only two
true classes and keeps all ten possible predictions.

## Limitations and access

Published longitude-based partitions have no verified distance buffer. Prior random splits and backbone pretraining may overlap locations. Balanced classes, one dataset and limited samples constrain generalization. No external validation or production deployment. Exclude surveillance, targeting, localization of people or assets and operational decisions. Review [data governance](DATA_GOVERNANCE.md), third-party rights and [execution approval](EXECUTION_APPROVAL.md) before new runs.
