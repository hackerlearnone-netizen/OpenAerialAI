# Land Cover Suite 1 | Colab run guide

**Completed (2026-12-20).** See [measured results and conclusions](COLAB_RESULTS_LANDCOVER_2026-12-20.md) and [landcover_2026-12-20_summary.json](../results/landcover_2026-12-20_summary.json). The [notebook](../notebooks/colab_landcover.ipynb) embeds a verified snapshot of the local Python sources on the v0.15 runtime base. No source ZIP, GitHub publication or previous checkpoints required. Do not run the historical notebooks first.

## Pick a schedule

| MODE | Experiments in order | Setup + study allowance |
|---|---|---|
| `core` (default) | rgb, cascade | 15 + 35 min |
| `extensions` | external, spectral | 35 + 35 min |
| `all` | rgb, cascade, external, spectral | 35 + 55 min |
| `rgb` or `cascade` | Only that stage | 15 + 25 min |
| `external` or `spectral` | Only that stage | 25 + 25 min |

- For one setup and shared RGB heads, run **all**. Setup verifies every selected archive before fitting. If an optional download fails in setup no stages will have run.
- To isolate the large downloads, run **core**, then **external** and **spectral** separately. Alternatively use **core** and **extensions** in two independent fresh sessions, subject to account capacity and approvals. Never attach parallel notebooks to the same runtime. Separate sessions repeat setup, and any RGB heads are trained independently.
- To run the most time-consuming download alongside RGB work, start **spectral** in its own session. It skips pretrained weights. Avoid overlapping modes unless deliberately replicating with separate authorization.

## Run once per approved mode

1. Review [execution approval](EXECUTION_APPROVAL.md), [data governance](DATA_GOVERNANCE.md), terms, dependencies, weight licenses, selected stages and total compute budget. Scope includes all ten scene categories, including built land cover. Aggregate research only. No locations, object detection or operational application.
2. Upload only the notebook to Colab. Use one fresh L4 or A100 per session. Note GPU, time, available balance and quoted units/hour. Multiply the allowance in hours by the rate, include idle time and shutdown overhead, and sum across sessions before approving concurrent work. The limits are time allowances, not billing caps. The subprocess timeout adds a minute of grace.
3. Set MODE, enter the actual owner approval reference and type the same mode in APPROVED_MODE. Confirm RIGHTS_DEPENDENCIES_AND_UNITS_REVIEWED only after review. Enter AVAILABLE_COMPUTE_UNITS, APPROVED_ESTIMATE_UNITS and UNITS_PER_HOUR as positive numbers. Keep the filled notebook private.
4. Run settings, then the execution cell once. It installs dependencies in an isolated child environment and verifies selected downloads. Each completed stage writes an atomic JSON report. Save the printed `landcover-<mode>-<id>.zip` from Colab Files before disconnecting. If interrupted, check the printed work directory under `reports/`. Preserve completed reports, stop on failure and do not retry automatically. Record end time and balance, then disconnect and delete the runtime. Concurrent balance changes cannot be attributed to a single job.
5. Use the [merge tool](../tools/merge_landcover.py) locally. Supply one or more downloaded ZIP paths. Example for two sessions, with files renamed locally.

```powershell
python tools/merge_landcover.py core.zip extensions.zip --output results/landcover_run01.json
```

The tool checks stage uniqueness, matching split hashes, methods, counts, accuracy and timing counts. It reports missing stages and refuses to overwrite existing output. Review results across GPUs separately. Keep only aggregate results, document method and error comparisons, billing and limitations under docs/, and link the measured reports in README and MODEL_CARD after review.

## Pasture capacity correction

The first all-stage setup stopped before training. The previous plan required 130 validation-region samples per class but Pasture has 118. The revised plan needs 104, leaving 14 for duplicate exclusions. The test still needs 90 of 115. Setup checks the manifests and exact RGB deduplication before downloading weights or optional archives. The original failed session consumed 1.02 observed units (526.37 to 525.35). No performance result was produced.

## Locked comparisons

All runs sample ten classes from the published [EuroSATSpatial manifests](SPATIAL_EVALUATION.md) with seed 20261222. Each class contributes 250 train, 36 head validation, 34 calibration, 34 policy and 90 test samples. Require exact disjoint decoded RGB content. Longitude splits have no verified buffer and earlier studies may overlap these samples. The 900-example test is shared across internal stages. Freeze the policy on development data before looking at any results. Do not tune between sessions.

- **rgb** measures native 64×64 inputs with frozen TerraMind, MobileNetV3 and DINOv2. Compare these with the equal probability TerraMind/MobileNet pair and triple. Each new ten-way head uses AdamW for up to 32 epochs, validation NLL selection and separate temperature fitting. Report accuracy, supported macro F1, class F1, confusion, NLL, ECE and paired comparisons.
- **cascade** starts with TerraMind, forwards only uncertain rows to MobileNet and averages the two probability vectors there. Choose the fewest calls within one accuracy point of the fixed pair on the policy partition. Test targets are loss of at most one accuracy point and at least 25% median time savings against that pair. Both measured stages rotate method order after warm-up, repeat five times and include gate and fusion costs. Timings exclude loading, training and decoding. Memory includes resident models. Estimated units use quoted rates. Targets and exact paired tests do not establish equivalence.
- **external** keeps the EuroSAT heads frozen and all ten outputs active. Evaluate 100 forest and 100 river images from UC Merced, resized to 64×64. Other predictions count as errors. Macro F1 averages the two supported classes. Sensor, scale and geography differ. This is a limited transfer probe, not validation of ten categories.
- **spectral** aligns TIFFs by the same EuroSAT stems. Compare visible B04/B03/B02 against all 13 bands using global and quadrant means and standard deviations, training-only standardization and calibrated linear heads. This isolates additional spectral information for simple features. It does not measure a multispectral TerraMind model. No paired test here implies broader generalization.

## Sources for review

- Helber et al., [EuroSAT v2](https://zenodo.org/records/7711810). All modes use EuroSAT_RGB.zip. Spectral adds EuroSAT_MS.zip (approximately 2.1 GB, published MD5 091174add3c8e680a49244acf185b9f0). Review Copernicus notices. [TorchGeo band definitions](https://github.com/torchgeo/torchgeo/blob/main/torchgeo/datasets/eurosat.py) identify the visible channels.
- Yang and Newsam, [UC Merced Land Use](https://huggingface.co/datasets/torchgeo/ucmerced/tree/main). External adds roughly 333 MB. [TorchGeo archive reference](https://github.com/torchgeo/torchgeo/blob/main/torchgeo/datasets/ucmerced.py) supplies the pinned revision and SHA-256. Review upstream notices and attribution.
- [Prior runtime and weight review](EFFICIENCY_V015.md). No dataset or third-party weights are bundled. Source identities do not grant authorization. Rebuild the embedded notebook after reviewed source edits with `python tools/build_landcover_notebook.py` and run offline tests before use.
