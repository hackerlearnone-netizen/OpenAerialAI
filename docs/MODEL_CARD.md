# OpenAerialAI research model card | v0.15.0

This repository provides experimental code and aggregate results. It distributes no trained weights or imagery.

## Intended use

Research on scene-level environmental land cover in the EuroSAT RGB classes Forest, HerbaceousVegetation and SeaLake. The synthetic CPU smoke test exercises the pipeline only. The real-data studies compare a small CNN, frozen DINOv2-Small, TerraMind-Tiny RGB and MobileNetV3-Small with trained linear heads, equal-weight probability mixtures and scene-level gates using global RGB statistics.

## Evidence

The [initial pilots](COLAB_RESULTS_2026-12-19.md) used an exploratory internal split. In the [v0.14 follow-up](COLAB_RESULTS_V014_2026-12-19.md), the fixed triple gained 1.33 accuracy points over DINOv2 on a separate 900-example sample holdout (paired exact p = 0.148). The calibrated triple achieved 0.941 accuracy and macro F1 on 540 balanced EuroSATSpatial examples. Top-2 achieved 0.933 accuracy there. Fewer expert calls alone do not establish lower cost.

The [v0.15 paired study](EFFICIENCY_V015.md) is prepared and unexecuted. Its native-resolution arm is restricted to the same archive, three labels and aggregate reporting. No measured v0.15 claim is available.

## Limitations and access

Published longitude-based partitions have no verified distance buffer. Prior random splits and backbone pretraining may overlap locations. Balanced classes, one dataset and limited samples constrain generalization. No external validation or production deployment. Exclude surveillance, targeting, localization of people or assets and operational decisions. Review [data governance](DATA_GOVERNANCE.md), third-party rights and [execution approval](EXECUTION_APPROVAL.md) before new runs.
