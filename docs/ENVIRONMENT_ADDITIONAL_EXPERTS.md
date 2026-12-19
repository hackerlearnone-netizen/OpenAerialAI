# Additional low-budget experts — MobileNetV3 comparison

**Research proposal and code only, never executed.** The scope remains
coarse environmental natural land-cover classification on the same fixed
EuroSAT RGB archive and three classes. This is not a general aerial
interpretation, operational intelligence or deployable inference model.

## Candidate review (public documentation, 2026-12-19)

Our two current frozen backbones are transformer-family models. A very
small CNN makes a different inductive bias available for the fixed
environmental comparison and offers a cheap alternative if the two
transformers are unnecessarily expensive. There is no claim of an
accuracy or efficiency advantage on the target data until measured.

| Candidate | Declared model terms / published weight size | Decision |
|---|---|---|
| MobileNetV3-Small, timm lamb_in1k | Apache-2.0, 10.2 MB safetensors; 2.5M parameters, 0.1 GMAC at published 224 input | Add now; distinct CNN and low-cost control |
| EfficientNet-B0, timm tf_efficientnet_b0.in1k | Apache-2.0, 21.4 MB safetensors | Reserve; more CNN variants before evidence would duplicate effort |
| ConvNeXt-Tiny, timm in12k_ft_in1k | Apache-2.0, 114 MB safetensors; 28.6M parameters | Defer; larger, more setup/work for a similar CNN role |
| DINOv2 larger variants | Different size of existing model family | Defer until small-model measurement |
| Existing tiny randomly initialized CNN | No third-party weights | Retain separately approved from-scratch reference |

Sources:
- https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k
- https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k/blob/main/model.safetensors
- https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k/blob/main/config.json
- MobileNetV3, Howard et al., Searching for MobileNetV3 (2019),
  https://arxiv.org/abs/1905.02244
- https://huggingface.co/docs/timm/feature_extraction
- Source reviewed at timm v1.0.15:
  https://github.com/huggingface/pytorch-image-models/blob/v1.0.15/timm/models/mobilenetv3.py
- Package https://pypi.org/project/timm/1.0.15/
- https://huggingface.co/timm/tf_efficientnet_b0.in1k
- https://huggingface.co/timm/tf_efficientnet_b0.in1k/blob/main/model.safetensors
- https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k

Published MACs refer to the upstream model's 224x224 configuration, not
our measured cost. MobileNet may be less accurate or overfit this
restricted setting; weight size alone does not establish speed.

## MobileNetV3 experiment

| Factor | Value |
|---|---|
| Original input | Same fixed archive, 16 x 16 source information only |
| Encoder input | 112 x 112 upsample, ImageNet normalization |
| Split | 900 train, 180 validation, 180 test, same seed/dedup/order |
| Backbone | timm/mobilenetv3_small_100.lamb_in1k (frozen) |
| Pooled feature width | 1,024 (pre-classifier features) |
| Trainable head | 3,075 parameters, 8 epochs maximum, AdamW 0.003 |
| Device | One Colab L4 or A100 |
| Soft time allowance | 300 seconds |
| Output | Own best/last head, checksums, aggregate scores and history |

The pinned timm 1.0.15 model is constructed with pretrained=False;
the published manually provided safetensors file is checked against
SHA-256
46d2c063b18125884c48937afa4c49e18128869e52e8db96df48bf0a4d7ff697
and loaded strictly, before the original classifier is replaced with
identity. Only pooled coarse scene features are used, and only the new
three-class head is optimized. No external model or dataset downloads,
arbitrary image input, model code execution from remote repositories,
automatic installation or uploads. Review the model's declared Apache-2.0
terms, ImageNet provenance and applicable distribution rights together
with the EuroSAT and Copernicus terms before use. No third-party source
or weights are bundled. The code/weights compatibility is untested.

## One comparison, five results

After each of the three pilots (DINOv2, TerraMind and MobileNetV3) has
been separately approved and completed, request separate approval for
one fixed five-way evaluation on their matching coarse test split:

1. DINOv2 alone.
2. TerraMind alone.
3. MobileNetV3 alone.
4. DINOv2 + TerraMind, 50/50 probability mean (the previous dual control).
5. DINOv2 + TerraMind + MobileNetV3, exact equal thirds.

The mixtures are fixed before any results, not optimized on the test set.
This is a dense **ensemble**, not a learned or sparse mixture-of-experts
architecture. It creates zero new trainable parameters and runs the
three encoders sequentially. Only the aggregate metrics, differences and
measured pass/load times are written. No individual predictions or
embeddings are persisted. The application uses a 360-second soft limit
for the five-way comparison. The two-expert comparison can be skipped
if this five-way evaluation is chosen, since the same dual control is
computed without another encoder pass. The three individual 300-second
soft allowances plus the 360-second combined evaluation allowance total
1,260 seconds (21 minutes), excluding provider allocation and environment
preparation. Actual Colab compute units and timing are not known and
are not bounded by these application limits. No Modal charges on this
Colab-only plan.

The new [MobileNetV3 notebook](../notebooks/colab_environment_mobilenet.ipynb)
and [five-way notebook](../notebooks/colab_environment_threeway.ipynb)
start with every approval empty/false. Each expert must output a trusted
report, best_head.pt and status.txt in a private run directory. The
evaluation verifies the original archive, exact pinned model weight
hashes, completed-run metadata, head SHA-256 identities and the exact
recreated ordered test digest. Hashes do not authenticate untrusted
artifacts. Prefer the same runtime type, check actual Colab units, and
do not use any unknown checkpoint. Code requires a reviewed environment
with compatible PyTorch 2.6+ (for local weights-only checkpoint loading),
Pillow, Transformers, safetensors, TerraTorch 1.2.5 with TorchGeo 0.8.1 and timm 1.0.15
already installed. TerraTorch 1.2.5 declares timm>=1.0.15
(https://github.com/torchgeo/terratorch/blob/v1.2.5/pyproject.toml);
joint runtime compatibility remains unverified. No installation,
training, inference, timing or checkpoint verification using actual
data has been performed. Stop on any mismatch without retry.

The test set is small, randomly held out and reused, not an independent
geographic benchmark. Do not claim best model or tune based on these
test scores. A stronger expert or trainable mixture would require a
separate validation plan and new independent authorized environmental
data; it is not implemented here.

Version 0.11.0 adds a separately approval-gated [learned top-1 router experiment](ENVIRONMENT_LEARNED_ROUTER.md). Its gate learns only on validation, with exact validation and test split identity fields now recorded in each expert report. The five-way comparison remains fixed and unchanged as the dense reference.

For the reported TorchGeo 0.10.1 import failure and the fixed candidate dependency set, see [unified Colab setup](COLAB_SUITE.md). The standalone notebook does not install or download anything.
