# OpenAerialAI

Research-stage, open-source-oriented software for environmental Earth observation. The initial scope is **coarse, non-identifying environmental analysis** of documented, authorized satellite-derived reflectance summaries (vegetation, soil, water and land cover). It is not a trained general-purpose image interpretation model, and it is not intended for surveillance, individual localization, targeting, or operational decision-making.

## Status

- [x] Research and initial architecture
- [x] Dataset source review registry (no data approved for downloading or training yet)
- [x] Offline experimental budget and authorization planning
- [x] Interpretable spectral-index reference calculation for aggregate reflectance
- [x] Synthetic test cases (written, not executed)
- [ ] User approval for local tests
- [ ] Source-specific rights review and environmental baseline evaluation
- [ ] User approval for first billed compute job
- [ ] Trained environmental model and independent evaluation

## Repository

```text
src/openaerialai/     # Python modules: source checks, budget, spectral reference, CLI
configs/             # explicit draft experiment (execution disabled)
data/                # source registry, not the underlying imagery
docs/                # research, limitations and approval procedure
tests/               # offline tests with synthetic inputs, no workflows
```

Python 3.11+ is sufficient for the initial standard-library-only package. This repository has **no Modal SDK calls, credentials, scheduled jobs, CI workflows, data-download automation, or training entry points**. An actual experiment requires an explicit new approval and a separate reviewed implementation. The cost planner is a planning estimate, not an enforcement mechanism or cloud quote.

After the project owner approves local execution, the following commands will be available:

```sh
python -m pip install -e .
python -m unittest discover -s tests
openaerialai plan --config configs/experiment.toml --sources data/sources.json
openaerialai spectral-reference --sample data/example-summary.json
```

The example input is entirely synthetic. The spectral reference estimates only mathematical indices from non-spatial aggregate surface-reflectance values. It is not a classifier, does not imply ground truth, and rejects unknown or unvalidated fields.

## Rights and provenance

Original code is Apache-2.0; external datasets and model weights retain their respective terms. A declaration in the registry is not permission to train, redistribute, or retrieve material. A reviewed source must be version-pinned with an attribution notice and explicit rights assessment. See [research](docs/RESEARCH.md), [data governance](docs/DATA_GOVERNANCE.md), and [model card](docs/MODEL_CARD.md).

## Execution control

No paid service, training run, download, or automatic action occurs when the repository is published. See [approval procedure](docs/EXECUTION_APPROVAL.md).
