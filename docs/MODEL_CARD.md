# Model card — pre-model release 0.14.0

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

Version 0.14.0 includes an unexecuted [real-imagery environmental pilot](ENVIRONMENT_GPU_PILOT.md). It is a small coarse scene classifier limited to three natural land-cover classes from the author-published EuroSAT RGB dataset. It has no downloadable weights, outcomes, or independent evaluation at present. Approval and source rights are pending.

The separate [transfer experiment](ENVIRONMENT_TRANSFER_PILOT.md) uses a frozen DINOv2-Small backbone with an individually trained three-category head. Same fixed coarse imagery and internal split, no pretrained weights bundled or downloaded, no measured advantage yet. The model terms and source rights must be reviewed separately.

An additional [TerraMind comparison](ENVIRONMENT_MODEL_COMPARISON.md) has been written but not executed. The same fixed three-class scene task uses only the RGB encoder, frozen, and a linear head. No comparison result or multi-expert model has been trained.

The [fixed two-expert ensemble evaluation](ENVIRONMENT_ENSEMBLE.md) is an unexecuted comparison only. It has no new trainable parameters, uses a fixed 50/50 soft vote of two completed trusted expert runs, and saves only aggregate metrics from the same coarse internal test split. No ensemble gain or independent generalization is measured.

A third [MobileNetV3 candidate and five-way comparison](ENVIRONMENT_ADDITIONAL_EXPERTS.md) have been prepared but never executed. The extra CNN and fixed triple vote remain limited to the original coarse environmental task; no measured advantage or trained router exists.

A [learned top-1 router study](ENVIRONMENT_LEARNED_ROUTER.md) is prepared but unexecuted, restricted to global RGB summary inputs and the fixed coarse internal test split. The 21-parameter gate is fitted on validation only, using frozen expert heads. No measured specialization, routing advantage, generalization or production-ready MoE is claimed.

The [unified Colab plan](COLAB_SUITE.md) covers all distinct fixed studies with an aggregate comparison and a run manifest. It remains unexecuted; [static review](STATIC_REVIEW.md) improved code reuse, input prerequisites, comparison identity and time checks.
