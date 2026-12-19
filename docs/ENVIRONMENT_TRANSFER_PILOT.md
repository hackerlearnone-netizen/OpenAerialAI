# Frozen-backbone environmental transfer pilot — awaiting approval

## Decision: DINOv2-Small for the initial low-budget comparison

The project needs a cheap, reproducible transfer baseline rather than a new
foundation model trained from scratch. Candidate review is provisional:
no weights have been downloaded, no accuracy, timing, or memory consumption
has been measured, and no candidate is claimed to be the best on our data.

| Candidate | Published evidence and fit | Decision |
|---|---|---|
| DINOv2-Small (Meta) | General RGB vision features, Apache-2.0 model card; 88.2 MB safetensors file; standard Transformers integration | Chosen for a simple frozen-feature experiment |
| TerraMind-1.0-tiny/small (IBM / ESA / Forschungszentrum Jülich) | Domain-specific multimodal EO; Apache-2.0 model cards, 212 MB / 504 MB checkpoints, TerraTorch integration | Research candidate; not directly compared on the restricted RGB pilot |
| Prithvi-EO-2.0 (NASA / IBM) | Multitemporal multispectral EO; 300M/600M model family trained with HLS data | Different input modality; not selected for this fixed RGB comparison |
| DINOv3 | Recent large general and satellite backbones; separately licensed model family | Not selected; higher setup/rights-review burden and no measured advantage here |
| Existing tiny CNN | No third-party model; same data and metrics | Retain as independent baseline |

DINOv2-Small is not a domain-specific or demonstrated optimal aerial model.
The choice favors low setup cost, compatibility, provenance, and a much
smaller trainable head. Larger or more specialized models may perform better.
The evaluation below must establish whether useful transfer actually occurs
under our coarse-scene constraints.

Sources (reviewed as public model documentation, 2026-12-19):
- Model card and license: https://huggingface.co/facebook/dinov2-small
- Official research: Oquab et al., DINOv2: Learning Robust Visual Features
  without Supervision (2023), https://arxiv.org/abs/2304.07193
- Code/license: https://github.com/facebookresearch/dinov2
- Official weights metadata and SHA-256:
  https://huggingface.co/facebook/dinov2-small/blob/main/model.safetensors
- Model architecture:
  https://huggingface.co/facebook/dinov2-small/blob/main/config.json
- Normalization:
  https://huggingface.co/facebook/dinov2-small/blob/main/preprocessor_config.json
- API: https://huggingface.co/docs/transformers/model_doc/dinov2
- TerraMind: https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-tiny
  and https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-small
- Prithvi: https://ntrs.nasa.gov/citations/20240015391
- DINOv3: https://ai.meta.com/blog/dinov3-self-supervised-vision-model

## One fixed Colab comparison

| Factor | Frozen transfer path |
|---|---|
| Data | Same author-published EuroSAT RGB archive, MD5, seed, exact-byte deduplication and three natural cover classes as the CNN |
| Information resolution | 16 x 16 pixels, upsampled to 112 x 112 only for model compatibility/compute; no additional source detail |
| Split | 900 training, 180 validation, 180 held-out test |
| Pretrained model | facebook/dinov2-small, frozen in evaluation mode |
| Trainable head | Linear classifier, 384 features to 3 outputs; exactly 1,155 parameters |
| Optimization | 8 epochs maximum; AdamW; 0.003 learning rate |
| Encoder batch / head batch | 16 / 64 |
| Compute | One Colab L4 or A100; no CPU fallback, automatic cloud provisioning or retries |
| Soft runtime allowance | 300 seconds for the run; checked between operations, not a hard billing limit |
| Selection / metrics | Lowest validation cross entropy; held-out accuracy, macro F1, per-class F1 and confusion matrix |
| Artifacts | Own head-only best/last checkpoint, history, proposal, report and status |
| Network | No automatic download, package installation, export/remote publication, or storage mount |

The classifier is trained only after generating in-memory scene-level
features from the frozen model. It does not optimize the backbone. No
embeddings or spatial features are saved. Compare the independently approved
CNN baseline and transfer runs on their identical fixed split and report
accuracy, macro F1, elapsed time and provider-reported usage. These are small
internal experiments, not independent geographic evaluation. The 16x16
source representation loses fine detail and the 112x112 resize differs from
the official 224x224 crop, so transfer may not improve results. Classes are
Forest, HerbaceousVegetation and SeaLake only.

## Approval and dependencies

Before even opening a GPU runtime, obtain explicit authorization of this one
run. Review [EuroSAT source rights](ENVIRONMENT_GPU_PILOT.md), model card,
Apache-2.0 model terms, training-data provenance and distribution rights.
The original project remains Apache-2.0; this does not automatically
relicense third-party data, models or derivatives. Do not publish weights
until the specific rights review is complete.

Check Colab GPU availability, unit balance and expected charges. No Modal
charges are incurred by this Colab path, but Colab units may be consumed.
Dependencies must already exist in the trusted runtime: Python 3.11+,
PyTorch with CUDA, Pillow, Transformers with Dinov2Model and safetensors.
No install is triggered. Runtime/version compatibility is untested and
recorded where available. Stop if incompatible rather than downloading or
retrying.

For the approved operator only: open
[the inert notebook](../notebooks/colab_environment_transfer.ipynb) and
supply the trusted 0.10.0 repository source, the exact EuroSAT_RGB.zip, and a
private dedicated directory containing ONLY the official model.safetensors.
The exact published SHA-256 is
ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1.
The code verifies this before loading the weights, constructs the known
model configuration locally, requires safetensors and local-only loading,
and fails on incompatible recorded keys. No remote code is requested.

The notebook approval cells are blank. A new source and model review,
compute-unit confirmation, non-sensitive approval reference and separate
experiment-specific approval are required. No permissions or confirmations
are pre-filled by the project. No training on arbitrary imagery.

## Interruptions

Save artifacts from temporary runtime storage before it expires. An
already-mounted private persistent output path can be selected explicitly.
No automatic resume or retry is implemented; subsequent runs or continuation
require separate approval. Checkpoints hold the trained three-class head
only, not a standalone deployable model or optimizer state. No automatic
comparison run is scheduled.

Status: proposal and source only; no package setup, download, test, or
training performed.

Version 0.10.0 adds a separately approval-gated [TerraMind-Tiny comparison](ENVIRONMENT_MODEL_COMPARISON.md); no candidate ranking has been measured.

The best head checkpoint and exact ordered coarse test split now have SHA-256 identity fields in the completed 0.10.0 report, for the [separate ensemble evaluation](ENVIRONMENT_ENSEMBLE.md). Save the completed run directory; neither a new training nor an ensemble is automatically started.
