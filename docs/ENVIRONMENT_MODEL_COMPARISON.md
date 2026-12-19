# DINOv2-Small vs TerraMind-Tiny — fixed comparison proposal

**Not executed.** OpenAerialAI remains an environmental research project;
this comparison covers only broad natural land cover from the original,
authorized EuroSAT RGB source, reduced to 16 x 16. It does not support
arbitrary imagery, asset detection, localization, surveillance or other tasks.

## Why compare?

A model pretrained specifically on Earth observation may transfer more
effectively than a generic RGB visual encoder. That does not establish which
one wins at the pilot's very low information resolution. TerraMind-1.0-tiny
is the smallest released TerraMind backbone and supports the RGB modality.
DINOv2-Small is the existing inexpensive general-image comparator.
The original tiny CNN remains a separately approved from-scratch reference.

| Factor | DINOv2-Small | TerraMind-1.0-tiny |
|---|---|---|
| Declared model terms | Apache-2.0 | Apache-2.0 |
| Published weight file size | 88.2 MB | 212 MB (includes unused weights) |
| Feature width | 384 | 192 |
| Trainable head parameters | 1,155 | 579 |
| Head setup | Linear, AdamW, LR 0.003 | Same |
| Epoch limit | 8 | 8 |
| Encoder input | 112 x 112 upsampled from 16 x 16 | Same |
| RGB preprocessing | Published DINOv2 normalization | TerraMind RGB training statistics |
| Scene pooling | CLS token | Mean of final-layer tokens |
| Maximum soft time | 300 seconds | 300 seconds |
| Model integration | Transformers | TerraTorch 1.2.5 with TorchGeo 0.8.1 |
| GPU | Single Colab L4/A100 | Same type preferred |

Both use the same fixed archive checksum, class list, random seed,
exact-byte deduplication, 900/180/180 examples and classification metrics.
The same input size does not imply the same token count or computational
work; the frozen encoders differ. The RGB-only pilot cannot exercise
TerraMind's other modalities; no synthetic or missing spectral bands are
constructed. There is no assumption that either model wins. This is one
small internal split, not independent geographic validation.

Approve each experiment separately. The two planned run allowances total
600 seconds of application wall time if both complete within their soft
limits. GPU allocation, dependency setup, uploads and platform overhead
are not bounded by this application limit. No Modal funds are used on
either Colab path; actual Colab units are unknown until the owner checks
them. Identical GPU type is preferred; record the version and actual
provider usage separately. No automatic retries, restarts or upgrade to
larger GPUs.

## Provenance and compatibility

- TerraMind reference: Johannes Jakubik et al., **TerraMind: Large-Scale
  Generative Multimodality for Earth Observation** (ICCV 2025),
  https://arxiv.org/abs/2504.11171.
- Model card and declared Apache-2.0 terms:
  https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-tiny
- Exact weight object:
  https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-tiny/blob/3e763e7a7daa25e73bbe01616bc1ba91ed02a217/TerraMind_v1_tiny.pt
- Published SHA-256:
  e56ea9ebcd4451078b9ca4893d5cd8a89bbee376ae16829c3e7fbbbc76de0eba
- Guide: https://github.com/torchgeo/terratorch/blob/main/docs/guide/terramind.md
- Implementation inspected at v1.2.5:
  https://github.com/torchgeo/terratorch/blob/v1.2.5/terratorch/models/backbones/terramind/model/terramind_register.py
  and https://github.com/torchgeo/terratorch/blob/v1.2.5/terratorch/models/backbones/terramind/model/terramind_vit.py
- Package release: https://pypi.org/project/terratorch/1.2.5/
- DINOv2 source and terms: [previous pilot](ENVIRONMENT_TRANSFER_PILOT.md).

Neither checkpoint has been retrieved or inspected locally. The reviewed API
constructs an RGB-only backbone without pretrained downloads. The pilot
matches the published checksum, then uses PyTorch weights-only loading;
it requires all RGB encoder state-dict entries to match names and shapes
and rejects incompatibility rather than filling missing weights randomly.
Unlike DINOv2's safetensors, the TerraMind file uses PyTorch serialization;
weights-only loading is a safeguard, not a guarantee of trust. Supply only
the pinned official file. Rights to models, data and derived materials,
including applicable notices, must be reviewed before use or distribution.
Original project source remains Apache-2.0.

Colab requires Python 3.11+, a reviewed PyTorch CUDA 2.6+ environment,
Pillow and the pinned TerraTorch 1.2.5, TorchGeo 0.8.1, timm 1.0.15 plus dependencies. They may not be
present in Colab. The optional package extra is declared for a future
separately approved environment setup; never install automatically.
The DINOv2 path remains separately usable in its own reviewed runtime.
No actual dependency installation, compatibility or timing check has been
performed. Model-specific 112 x 112 resize and frozen-feature transfer
are hypotheses, not published benchmark configurations.

## Prepared notebooks and comparison

- [DINOv2](../notebooks/colab_environment_transfer.ipynb)
- [TerraMind](../notebooks/colab_environment_terramind.ipynb)
- Both preserve completed-epoch head-only checkpoints; no automatic resume.
- The optional offline comparison cell reads two completed report.json
  files and validates fixed experiment identity, model SHA-256, data
  source, counts, seed, classes, and completion before comparing accuracy,
  macro-F1 (percentage-point deltas), run times on the same reported GPU,
  and owner-entered measured Colab compute units. No weights, raw imagery
  or per-image embeddings are read by this comparison.
- A run that times out has no completed report and is not eligible for the
  comparison; preserve any checkpoints and stop. Do not repeatedly tune
  based on the held-out test metrics.
- Same GPU name does not ensure identical allocation/load; elapsed time
  is not billing. Manually recorded provider usage is not authenticated
  by the comparison code.

## Multi-expert research direction

An ensemble is not automatically a sparse mixture-of-experts (MoE).
A full end-to-end MoE adds training complexity, routing and cost; executing
two independent backbones can cost more than either one. The initial
research question should instead be whether two individually measured
environmental classifiers add complementary value on broad natural land
cover. A single efficient specialist is preferable if its quality is
comparable. Any subsequent ensemble study should use separate validation
and genuinely independent testing, actual measured resource usage and
an explicit proposal before execution. Do not infer the potential gain
from aggregate accuracy alone or claim a new general model. The [fixed ensemble evaluation](ENVIRONMENT_ENSEMBLE.md) in version 0.13.0 is an evaluation-only, preregistered equal-weight comparison. No router, joint model, inference service or new training job is included.

Version 0.13.0 expert reports additionally record the best-head and ordered test-split SHA-256 identities for the subsequent separately approved ensemble evaluation. Preserve both local run directories.

For the reported TorchGeo 0.10.1 import failure and the fixed candidate dependency set, see [unified Colab setup](COLAB_SUITE.md). The standalone notebook does not install or download anything.
