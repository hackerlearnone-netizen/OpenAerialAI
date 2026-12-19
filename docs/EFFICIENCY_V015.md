# v0.15 calibration and inference efficiency | runner handoff

**Completed (2026-12-19).** See [measured results and conclusions](COLAB_RESULTS_V015_2026-12-19.md) and [colab_2026-12-19_v015_summary.json](../results/colab_2026-12-19_v015_summary.json). `primary_point_targets_met: true` (coarse `top2` `+0.93 pp` accuracy and `33.98%` savings vs `triple`; native `64×64` `terramind+mobilenet` reached `0.9796` Acc/F1). Run the [dedicated notebook](../notebooks/colab_efficiency_v015.ipynb) once only for fresh authorized reproduction. The historical seven-stage suite is unnecessary.

## Before starting

1. Follow [execution approval](EXECUTION_APPROVAL.md). Obtain actual owner approval for setup, downloads, both input resolutions, fresh heads and routers, and the estimated total units. Review EuroSAT RGB, published TorchGeo lists, all three weights, dependencies and terms. Use one fresh Colab L4 (preferred for continuity) or A100. Record GPU, start balance, quoted units/hour and time. Budget 15 minutes setup plus 30 minutes study, plus idle/disconnect overhead. Estimate at least 0.75 × hourly rate plus overhead. These are planning allowances, not billing caps.
2. Open the dedicated notebook. If the matching source is not on GitHub main, upload the supplied local `dist/openaerialai-v015.zip` to `/content/openaerialai-v015.zip` **before** execution. A Git archive of the same LF-normalized pyproject.toml and src/openaerialai tree also works. The notebook verifies every required source hash, uses a child environment, and checks GPU, pinned APIs, archive, weights and manifests. No credentials needed.
3. Only after approval, fill the private settings cell with the actual reference (1–160 characters), positive numerical balance, total estimate and hourly rate. Set COMPUTE_UNITS_CHECKED to True and use the following exact acknowledgments. Never commit filled settings.

| Field | Acknowledgment |
|---|---|
| RUN_AUTHORIZATION | `APPROVE_ONE_V015_PAIRED_16_AND_64_BENCHMARK` |
| SOURCE_MODEL_DEPENDENCY_REVIEW | `FIXED_SOURCES_MODELS_AND_DEPENDENCIES_REVIEWED` |
| REVIEW | `SPATIAL_SPLITS_AND_NATIVE_RGB_REVIEWED` |

4. Execute settings and the single run cell. On failure preserve diagnostics privately, stop and disconnect without retry. A digest mismatch or insufficient unused examples requires investigation. Never relax the split or checksum. On success save only the printed **v015-summary.json** for publication. Retain setup and package logs privately for reproducibility. Disconnect and delete the runtime after saving. Record end balance, duration and actual billed units if available.

## Locked design

Use Forest, HerbaceousVegetation and SeaLake only. Reconstruct the [v0.14 spatial test](COLAB_RESULTS_V014_2026-12-19.md), verify its digest and exclude its 540 coarse tensors. Use the next 180 unique examples per class from the same published test region. Exact coarse content is disjoint across partitions. This does not establish independence from earlier random studies, pretraining, or nearby locations. Both resolutions use the same JPEGs. Keep the six gate inputs on coarse RGB throughout.

For each resolution and frozen encoder, cache development features. Fit linear heads with identical seeds under 8, 16 and 32 epoch caps on 900 training samples. Choose the best epoch and cap by minimum cross-entropy on 180 head-validation examples, preferring shorter caps on ties. Compare original and expanded temperature grids on 120 calibration examples by NLL. The expanded grid adds 0.10 through 0.45 in steps of 0.05. Report both on 90 router-development examples, which also select gate epochs. Fit gates on 240 distinct validation examples. Freeze both pipelines before any test inference. Test only the selected heads with expanded-grid calibration.

**Primary comparison** is coarse Top-2 versus coarse calibrated triple. The proposed point targets are at most 1 percentage point accuracy loss and at least 25% lower estimated inference units per 1,000. Report both deltas even if the target fails. A paired exact p-value does not prove equivalence. Also compare Top-2 to every fixed pair, individual experts, Top-1 and native resolution. Treat secondary findings as exploratory. No tuning on test results.

Times cover a 540-sample pass from in-memory tensors through synchronized scores including routing, transfers and fusion. One warm-up per method precedes five rotating-order repeats. Report median and range, throughput, amortized ms/sample and peak PyTorch allocated memory with all backbones resident. Decode, setup, model load and training are excluded. Cost estimates multiply median seconds by hourly rate × 1000 / (3600 × 540). At one rate savings equal wall-time savings. Keep actual whole-session charges separate.

## Repository updates after success

- Verify both resolutions, nine methods each, five timings per method, sample counts 540, previous digest and 540 exclusions. Check that calls sum to 540, 1080 or 1620 as appropriate. Check confusion matrices, temperature boundaries and paired discordances.
- Save the aggregate JSON as `results/colab_YYYY-MM-DD_v015_summary.json`. Keep previous reports. Never publish private references, inputs, per-image predictions, checkpoints or filled notebooks.
- Write `docs/COLAB_RESULTS_V015_YYYY-MM-DD.md` with environment, billing, primary decision, head and calibration development comparisons, paired resolution and fixed-pair comparisons, per-class errors, limitations and next recommendation. Mark missing billing as unknown.
- Link both files in README.md, update docs/MODEL_CARD.md and this status. Run offline tests with src on PYTHONPATH and review the diff. Do not claim results from a partial report.
