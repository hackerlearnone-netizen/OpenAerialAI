# Unified fixed Colab suite — v0.10.0

**All code is prepared, unexecuted.** One private Colab notebook sequences
the existing narrow environmental research studies; it does not initiate
anything outside Colab. A notebook being available is not approval to run.

## Sequence and planned limits

| Stage | Purpose | Soft application allowance |
|---|---|---:|
| Preflight | Dependencies, GPU type, exact input identities | 120 s |
| synthetic | Fictional aggregate CPU smoke test | 60 s |
| cnn | Tiny real-imagery CNN trained from scratch | 240 s |
| dinov2 | Frozen DINOv2 head | 300 s |
| terramind | Frozen TerraMind head | 300 s |
| mobilenet | Frozen MobileNetV3 head | 300 s |
| fiveway | Three individual experts, fixed dual and fixed triple | 360 s |
| router | Learned top-1 nonspatial scene-level gate | 420 s |
| **Total** | | **2,100 s (35 min)** |

The 33-minute sum of stage allowances plus 2-minute preflight is a
soft application budget. It excludes provider allocation, any separately
approved preparation, manual uploads and post-run artifact retrieval.
The code will not start another stage if its full allowance no longer
fits within the suite deadline; individual stages have their own
cooperative checks. It cannot guarantee interruption during a blocking
operation or enforce a Colab billing cap. Record actual Colab usage in
the provider dashboard. This is a one-session convenience path:
the CPU smoke test does CPU calculations even though a GPU is allocated,
which can waste some compute units. The separate CPU notebook remains
available if preferred, but do not use it to run this same stage twice
without separate permission.

The five-way report already includes the original two-expert fixed
ensemble and the offline two-report comparison is redundant, so they
are not separately executed. The suite includes all distinct Colab
experiments, not alternative CPU launches on Modal/Kaggle or the offline
unit tests. No higher-resolution, arbitrary imagery, or operational task
is introduced.

## Inputs and runtime

Read the [source-specific terms](ENVIRONMENT_GPU_PILOT.md) and the
[DINOv2](ENVIRONMENT_TRANSFER_PILOT.md),
[TerraMind](ENVIRONMENT_MODEL_COMPARISON.md) and
[MobileNetV3](ENVIRONMENT_ADDITIONAL_EXPERTS.md) model proposals before
training. Supply the trusted repository ZIP, exact author-published
EuroSAT_RGB.zip, and three dedicated private directories, containing
only their respective pinned official model files:
- DINOv2: model.safetensors, 88.2 MB.
- TerraMind: TerraMind_v1_tiny.pt, 212 MB.
- MobileNetV3: model.safetensors, 10.2 MB (separate directory).

The model/archive checksums are validated before importing the ML runtime
and again at each applicable stage. The runtime must already be reviewed
and contain compatible Python 3.11+, PyTorch CUDA 2.6+, Pillow, Transformers,
safetensors, TerraTorch 1.2.5, timm 1.0.15 and their dependencies. A
compatible L4 or A100 must be allocated. The preflight checks imports,
versions and device name but does not load a model, run a sample, or
validate actual checkpoint compatibility. If setup is required, obtain
separate authorization before installing anything; no automatic setup or
network access. The joint environment has never been exercised.

## Approval gates

- Specific approval of this one suite.
- Separate actual approval of every stage listed in the notebook setting
  map, with one short non-sensitive reference per stage.
- Review of the exact dataset, underlying Copernicus notice and model
  terms/provenance.
- Specific permission for the suite to reuse its own newly generated
  trusted local artifacts after automated identity checks. Standalone
  evaluators still require independent artifact review. No external run
  paths may be supplied to the suite.
- Check available Colab units and the expected cost of the complete suite
  in the actual GPU environment; record positive, owner-approved estimated
  units no greater than the current balance. These values are not a live
  meter or guaranteed cap.

See [the approval procedure](EXECUTION_APPROVAL.md).
The [notebook](../notebooks/colab_all_experiments.ipynb) lists the exact
phrases; all approval settings are blank/false/None. Enter values only
after explicit authorization. Before any stage, all prerequisites must
pass. After those actual approvals, the single execution cell orchestrates
the sequence without prompting. It stops on the first failure; it does
not automatically rerun, resume or switch GPU. For review after an
interruption, read the manifest and completed stage directories, and
seek new permission before any additional execution.

## Artifacts

A fresh suite directory is created beneath the chosen local output root,
with an atomic manifest.json recording the state and elapsed time of
each stage and its returned directory name. Stage reports and own
checkpoints remain in their respective newly created directories.
If the runtime is interrupted, the manifest may retain the last running
stage, not a final status. The suite prints the directory before starting
work. No previous directory is overwritten. Default /content is temporary;
choose only an already deliberately mounted private persistent output
location if needed, or retrieve artifacts with the operator's permission.
Do not publish data, checkpoints, or storage links automatically.

After all seven stages complete, summary.json compares the CNN baseline,
three single experts, dual, triple and learned top-1 on the exact same
coarse 180-sample test split. It also includes the distinct fictional CPU
smoke-test result, router timings, aggregate expert route counts and
expert sample-call comparison (not actual latency or monetary savings).
The manifest records the overall per-stage timings.
The validation and test identities are checked across the real-image
reports. No matching result means no summary and no false completion.
No per-image features, routes, images or predictions are saved.
No task-level win or independent geographic generalization is claimed.

## Static review

See [the code review notes](STATIC_REVIEW.md). This is a research
implementation only: no test, installation, dataset/weight download,
inference, training, or cloud execution has been performed.
