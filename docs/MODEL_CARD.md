# Model card — pre-model release 0.3.0

There is no trained vision model or measured training result in this release.
The software is an offline project scaffold, an interpretable spectral
reference, and a fixed synthetic training validation experiment with CPU launchers for local, Colab, Kaggle, and Modal environments.

Intended eventual use: environmental Earth observation, particularly
vegetation and land-cover understanding with scientifically validated,
authorized sources. The first experiment uses only fictional non-spatial
aggregate red, green and near-infrared values generated in memory. A tiny
softmax classifier learns three synthetic categories; its held-out evaluation
and JSON checkpoint validate the training/reporting path only.

Limitations: toy distributions are not measured spectra, the aggregate
reference does not classify images or establish physical truth, and the
quality cutoff has not been empirically assessed. Do not use the toy weights
on real imagery. Neither measured performance nor generalization, coverage
or calibration is claimed.

Evaluation: not run. Data: no external dataset bundled or approved for
ingestion. Weights: none yet. Modal costs: no remote operations.

Out of scope: operational intelligence, targeting, surveillance, detecting or
locating individuals or specific assets.
