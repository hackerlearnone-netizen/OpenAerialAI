# Published geographic-split natural-cover study — v0.14.0

Status: prepared, unexecuted. The previous random and sample-disjoint
studies do not establish geographic generalization. This phase uses
the published **EuroSATSpatial** partition (TorchGeo), which separates
training, validation and test regions by longitude with a 60/20/20
overall split. It retains the original fixed three natural-cover
classes, coarse 16x16 RGB representation and three pinned frozen
backbones. No coordinate retrieval, higher-resolution input or
multispectral model is added.

## Sources, identity and credit

- Original EuroSAT RGB: Helber, Bischke, Dengel, Borth,
  https://zenodo.org/records/7711810, existing author MD5.
- TorchGeo EuroSATSpatial protocol and v0.8.1 release manifests:
  https://github.com/torchgeo/torchgeo/blob/v0.8.1/torchgeo/datasets/eurosat.py
- Documentation:
  https://docs.torchgeo.org/en/v0.9.0/api/datasets/eurosat.html
- Fixed public manifest revision:
  https://huggingface.co/datasets/torchgeo/eurosat/tree/1ce6f1bfb56db63fd91b6ecc466ea67f2509774c

The TorchGeo repository declares MIT for these published data
materials. Review its terms, the original EuroSAT terms, Copernicus
Sentinel notice and all existing model terms before use. Only the
three small split text files (roughly 0.53 MB in total) are additional
downloads. The original RGB ZIP and the three existing weight files
are reused; the 2.1 GB multispectral archive is not needed.
The v0.8.1 source specifies these MD5 identities:

| Manifest | Entries (all classes) | MD5 |
|---|---:|---|
| eurosat-spatial-train.txt | 16,200 | 7be3254be39f23ce4d4d144290c93292 |
| eurosat-spatial-val.txt | 5,400 | acf392290050bb3df790dc8fc0ebf193 |
| eurosat-spatial-test.txt | 5,400 | 5ec1733f9c16116bf0aa2d921fc613ef |

The code verifies bounded sizes, checksum, canonical names, disjoint
membership, expected counts and exact matching to the permitted RGB
class filenames. SHA-256 identities are additionally recorded during
execution. It decodes only the three existing permitted classes; no
coordinate or per-example identifier is emitted in results.

## One fixed spatial experiment

Use balanced, fixed-size subsets of the published spatial regions,
not a new random split across regions. The random ordering only chooses
the preregistered number of examples *within* each published region.
Exclude exact duplicate coarse RGB tensors across all selected
partitions, train then validation then test, so test selection cannot
alter development sets.

| Published region | Role | Per class | Total |
|---|---|---:|---:|
| Train | Fresh CNN and linear-head training | 300 | 900 |
| Validation | Select head/CNN epoch | 60 | 180 |
| Validation | Individual temperature scaling | 40 | 120 |
| Validation | Learn correctness gates | 80 | 240 |
| Validation | Select gate epoch | 30 | 90 |
| Test | Final held-out assessment | 180 | 540 |

Seed 20261221 for within-region sample selection. Preserve the original
head and CNN training schedules/model seed; the existing calibration
grid and 40-epoch correctness-supervised gates remain unchanged.
The fixed counts deliberately limit the workload; actual per-class
availability after deduplication has not been checked. Stop before
training if any partition cannot meet its fixed count; no fallback,
resampling across regions, or silent class dropping.

**New weights:** All scratch CNN weights and the three linear heads
are newly fitted within the published training region. The old
random-split heads, calibration scalars and gates are NOT used.
All epoch selection, temperature fits and gate training/development
use only the separate published validation region and disjoint
subsets thereof. The backbone weights remain frozen as before.
Only after all learned parts are fixed, evaluate the test region
on the following:

- Scratch CNN and three individual experts.
- Individual expert before/after calibration.
- Fixed dual and fixed triple; calibrated equal triple.
- Correctness-supervised calibrated top-1 and top-2.
  Actual conditional expert calls on the fixed test data; no
  per-image predictions, routes, spatial outputs or deployed service.

Report aggregate accuracy, Macro-F1, confusion and cross-entropy,
Brier score, ECE, differences against the spatial triple, aggregate
routing counts and expert-sample calls/pass timings. Record exact split
digests and locally created head checksums. Spatial checkpoints have
distinct experiment IDs from old random-run heads; no auto-publishing.

## Interpretation and limitations

The independent regions are those defined by TorchGeo's published
longitude-based membership. This establishes separation of the new
supervised fitting and test partitions according to that protocol;
it does not certify a geographic distance buffer or independent
examples within each region. No coordinates are inferred or used.
Geographic exposure during external backbone pretraining is unknown.
Old exploratory random runs may have sampled from these same
regions or some of these examples; this is not a wholly untouched
external dataset. The evaluated task remains a balanced three-class
environmental benchmark, not global generalization. Differences from
prior random reports are descriptive, since test composition and size
differ. Do not tune against these spatial-test results.

## Execution

The optional spatial phase in the unified notebook asks for
`SPATIAL_APPROVAL`, `SPATIAL_SPLIT_REVIEW` and `SPATIAL_REFERENCE`,
all blank by default. Only after express approval, rights review and
owner-reviewed total Colab units will the three exact manifests be
downloaded during setup. The local runner rechecks them and the
existing source and model identities. No additional packages are
introduced. Allow 900 seconds (15 min) for this phase, beyond the
original 50 min setup/suite, optional 8 min sample-disjoint check,
and optional 12 min calibration/router study. Full planned allowance:
85 minutes with all phases, not a provider billing limit. Stop on
failure without retry; preserve previous stages. No automatic uploads,
runtime deletion or external deployment. Prepare-only: no installation,
data/weight/manifest download, tests or experiments were executed.
