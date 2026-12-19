# Unified fixed Colab suite — v0.14.0

**Prepared, not executed by the developer for this release.** The unified notebook now
includes a separately approval-gated setup phase; the existing local
stage runners and standalone notebooks remain local-input-only.
Open [the notebook](../notebooks/colab_all_experiments.ipynb) in Colab,
choose one L4 or A100 runtime, read the proposals and applicable source
terms, and enter the approval/budget settings only after actual approval
of the entire exact workload. Then use Runtime > Run all. No manual
upload of the repo, dataset or three backbone files is needed.

## Dependency incident and candidate correction

The operator reported a completed DINOv2 experiment on v0.8.0 but a
TerraMind failure: TerraTorch 1.2.5 resolved TorchGeo 0.10.1; its factory
imports `torchgeo.trainers.utils`, which was removed in TorchGeo 0.10.
The tagged TerraTorch source does not constrain TorchGeo's version.
TorchGeo 0.8.1 includes the required `extract_backbone` and
`load_state_dict` functions and supports Python >=3.11. We explicitly pin
0.8.1 (rather than an open-ended range) throughout the fixed TerraMind
path, including dual/five-way/router and the unified preflight. This
addresses the specific known version incompatibility but does not
establish that the complete environment will work.

Evidence reviewed (source only; no installed packages):
- https://github.com/torchgeo/terratorch/blob/v1.2.5/pyproject.toml
- https://github.com/torchgeo/terratorch/blob/v1.2.5/terratorch/models/timm_model_factory.py
- https://github.com/torchgeo/torchgeo/blob/v0.8.1/torchgeo/trainers/utils.py
- https://github.com/torchgeo/torchgeo/blob/v0.8.1/pyproject.toml
- https://pypi.org/project/torchgeo/0.8.1/
- https://pypi.org/project/terratorch/1.2.5/

Candidate package set in the verified source pyproject.toml:
TerraTorch 1.2.5, TorchGeo 0.8.1, timm 1.0.15, Transformers 5.24.1,
safetensors 0.8.0, Lightning 2.6.0, segmentation-models-pytorch 0.5.0,
Pillow >=10 and packaging >=23. The pinned core is not a fully locked
or hash-pinned transitive package graph. Colab-provided CUDA PyTorch
(>=2.6) and torchvision versions are constrained to their existing
values, not deliberately upgraded or replaced. A fresh venv inherits
system site-packages, installs the candidate set in isolation from the
notebook kernel, and the child interpreter checks CUDA, versions and
the previously failing imports before any training or model downloads.
The resolved package inventory is recorded locally. No module monkeypatch
or bypass of a version/API check is used.

## Sequence and planned limits

| Stage | Purpose | Planned application allowance |
|---|---|---:|
| Setup | Source identity, isolated packages and imports, fixed verified downloads | 900 s |
| Suite preflight | Recheck local inputs, dependencies and GPU | 120 s |
| synthetic | Fictional aggregate CPU smoke test | 60 s |
| cnn | Tiny real-imagery CNN trained from scratch | 240 s |
| dinov2 | Frozen DINOv2 head | 300 s |
| terramind | Frozen TerraMind head | 300 s |
| mobilenet | Frozen MobileNetV3 head | 300 s |
| fiveway | Three individual experts, fixed dual and fixed triple | 360 s |
| router | Learned top-1 nonspatial scene-level gate | 420 s |
| **Total** | | **3,000 s (50 min)** |

Setup gets a separate 15-minute allowance and the original suite retains
its 35-minute allowance. Timeouts and cooperative checks stop the
application; they are neither hard session shutdown nor Colab billing
limits. Allocation, setup, idle time and retrieval may consume provider
units. The CPU smoke test uses CPU calculations in the allocated GPU
session, so it may consume GPU session units. The fixed dual and offline
two-report comparison are already covered by the five-way output; no
redundant launches. No automatic alternative provider, retry or resume.

## Fixed source and downloads

The repo is public. The notebook downloads a ZIP of its main branch,
then extracts only the exact expected Python source members and
pyproject.toml, verifying each against an embedded SHA-256 manifest. If
the branch changes, the notebook fails closed on a changed or absent
member rather than silently using newer source. Use the matching
notebook version. No arbitrary ZIP extraction, credentials or remote
model code execution. The following original public files are downloaded
with bounded size and time and exact checksums:

- EuroSAT RGB: https://zenodo.org/records/7711810 (author MD5).
- DINOv2: https://huggingface.co/facebook/dinov2-small (SHA-256).
- TerraMind Tiny: https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-tiny
  (exact reviewed checkpoint revision and SHA-256).
- MobileNetV3 Small: https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k
  (SHA-256).

See the [source-specific terms](ENVIRONMENT_GPU_PILOT.md),
[DINOv2](ENVIRONMENT_TRANSFER_PILOT.md),
[TerraMind](ENVIRONMENT_MODEL_COMPARISON.md) and
[MobileNetV3](ENVIRONMENT_ADDITIONAL_EXPERTS.md) proposals. The local
runners recheck file identity and exact experiment metadata. Only
preexisting fixed loaders are used; output remains aggregate, and
the coarse natural-cover dataset, resolution and split are unchanged.
Hugging Face offline flags and disabled telemetry are used in the child
process; these are not a network sandbox.

## Approval gates and outputs

The unified notebook requires affirmative approval covering the exact
one setup, each of the seven specifically identified stages, verified
same-suite artifact reuse, source/model rights and dependency review.
It also requires a short non-sensitive actual approval reference and
positive available/estimated compute-unit amounts with estimate <=
available balance. A single explicit consolidated approval for those
individually specified actions is mapped into the existing independent
stage gates. All settings are empty or false by default (numeric
amounts zero). The standalone local-input runners retain their
independent approvals. See [execution controls](EXECUTION_APPROVAL.md).

One local private work directory is printed before setup. It contains
setup.json, verified inputs, the environment inventory and fresh suite
result directories with atomic manifest.json, stage reports, checkpoints
and summary.json. The final comparison covers seven real environmental
rows plus a separate synthetic result, the test/validation identities,
aggregate routing counts and measured application timings. The code
stops on the first failure; local results are retained, not automatically
uploaded or deleted. /content is temporary. Retrieve permitted reports
before manually disconnecting/deleting the runtime; check actual
provider usage separately. No enforcement of provider-side spending limits.

The optional separately approved [confirmatory evaluation](CONFIRMATORY_EVALUATION.md) adds a disjoint 900-example holdout after the original suite, with no new training. Its extra allowance is 480 s (8 min). No higher-resolution or arbitrary-image interface is provided. The earlier operator results are evidence only
for the earlier run, not a measured outcome of v0.14.0. Full joint
dependency, checkpoint and CUDA compatibility remain unverified. No
notebook, installation, model/data download, tests or training were
executed in preparing this release.

The separately approved optional [calibration and router study](CALIBRATION_ROUTER.md) adds 720 seconds (12 minutes) after the original suite and optional confirmation, using disjoint calibration, router-training, development and final test partitions. The planned total is 62 minutes with this study alone or 70 minutes with both optional phases; not a provider billing cap.

The optional separately approved [published spatial split phase](SPATIAL_EVALUATION.md) downloads only three pinned membership lists during setup and adds 900 seconds (15 minutes) to the suite. The full planned allowance with all optional phases is 85 minutes; actual provider usage is not capped by this code.
