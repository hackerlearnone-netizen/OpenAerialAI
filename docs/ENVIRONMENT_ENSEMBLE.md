# Fixed two-expert environmental ensemble — evaluation only

**Status: source prepared, not executed.** This preregistered experiment
compares the existing DINOv2-Small and TerraMind-1.0-tiny frozen linear
classifiers with a fixed equal-weight ensemble. No new model training or
additional parameters. It is restricted to the same original EuroSAT RGB
archive and three coarse natural-cover classes. No object-level output,
spatial inference, arbitrary images, operational use, or inference service.

## Design

For every sample from the fixed internal test split, average the two
experts' three class probabilities, with exactly 0.5 weight each.
Use the highest combined probability for the class prediction. This is
soft voting (see https://scikit-learn.org/stable/modules/ensemble#voting-classifier),
not a trainable router or sparse mixture-of-experts model.
The weighting is fixed before any of the three experiments is run.
Do not optimize on the test split or change the weights after seeing results.
Uncalibrated expert probabilities can make equal weighting worse than the
best single model. A gain is not assumed.

| Parameter | Value |
|---|---|
| Data | Same fixed 16 x 16 source information and same original archive MD5 |
| Classes | Forest, HerbaceousVegetation, SeaLake |
| Test set | 180 (60 per class) |
| Expert training prerequisites | Completed separate DINOv2 and TerraMind 0.13.0 frozen-head pilots |
| Expert checkpoints | The best heads chosen by validation loss, not test performance |
| Combination | 50/50 average of class probabilities, exact fixed weights |
| New trainable parameters | 0 |
| GPU | One L4 or A100 in Colab |
| Application soft time allowance | 300 seconds total, including model loads, checks and both test passes |
| Output | Aggregate JSON metrics, timing, identity and status only |

The two expert passes are sequential so the encoders do not need to occupy
GPU memory simultaneously. Features and case-level probabilities remain
temporary in-memory values and are not exported. Both encoders must still
execute; this may cost substantially more than just one expert. The CPU
fusion itself is tiny compared with the model passes, but actual timings
and compute units are unknown. The planned soft application time
allowances for both original transfer pilots and this evaluation add to
900 seconds; allocation, dependency setup, uploads and platform overhead
may incur extra time. No Modal jobs or charges are involved in this
Colab plan. The application limit is not a hard platform billing cap.

## Before execution

1. Review the [DINOv2 proposal](ENVIRONMENT_TRANSFER_PILOT.md),
   [TerraMind proposal](ENVIRONMENT_MODEL_COMPARISON.md), model terms,
   exact weight sources and EuroSAT/Copernicus source rights.
2. Obtain authorization for each independent transfer pilot separately,
   with the new 0.13.0 code. Save its completed trusted run directory,
   specifically report.json, best_head.pt and status.txt. The reports now
   include SHA-256 of the best head and the ordered coarse test tensors.
   Older reports lacking those identities are not accepted by this evaluation.
   No independent experts have been trained by this release.
3. Obtain separate owner permission for one ensemble evaluation, confirm
   available Colab units, both model reviews, source rights, reviewed
   local artifacts and an approval reference.
4. Provide the trusted repository source, original exact EuroSAT archive,
   the two exact model-weight files in dedicated private directories, and
   the two completed local run directories. No downloads or installations
   are triggered; any required setup needs separate approval.
5. Open [the inert Colab notebook](../notebooks/colab_environment_ensemble.ipynb).
   All approval fields begin blank/false. A reviewed compatible runtime
   must already contain Python 3.11+, PyTorch CUDA 2.6+, Pillow,
   Transformers, safetensors and TerraTorch 1.2.5 with TorchGeo 0.8.1 and its dependencies.
   Joint compatibility has not been verified. If anything is absent or
   mismatches, stop. Do not automatically retry.
6. After successful completion, retrieve aggregate results before temporary
   storage expires. The code writes no combined checkpoint or imagery;
   it does not mount Drive or publish material.

## Verification and comparison

The implementation compares the original archive checksum, pinned model
SHA-256 values, exact experiment identities, class/seed/count metadata,
completed status, validation-selected head epoch and head file digests.
The ordered coarse test data are reconstructed with the same fixed loader;
a mismatch in the test-set digest aborts evaluation. The identity digests
do not authenticate self-supplied files. Use only the owner's trusted
locally generated artifacts and the official pinned pretrained files.
PyTorch weights-only loading, file size and head-shape checks are
additional safeguards, not grounds to trust unknown checkpoint files
(https://docs.pytorch.org/docs/stable/generated/torch.load.html).

The single report contains accuracy, macro-F1, cross-entropy, per-class
F1 and confusion matrices of each expert and the ensemble, plus
ensemble-minus-expert accuracy/F1 in percentage points and the aggregate
number of expert disagreements. It re-evaluates both experts on the
same ordered test set in the same runtime. It also records local
load-and-test pass timing for each and the fusion and total wall times.
The times are not standalone inference latency or provider billing;
check actual Colab units in the owner dashboard.

Evaluate the fixed comparison once. The same small internal random
hold-out is reused and is not an independent geographic benchmark.
If a future ensemble or trainable mixture is proposed, evaluate on a
new independent, authorized environmental split. No adaptive router,
class-specific weighting, broad general model, or deployment is included.

## Credits

This study reuses the candidate DINOv2 (Meta AI/FAIR) and TerraMind
(IBM, ESA, Forschungszentrum Jülich) models and EuroSAT (Helber,
Bischke, Dengel, Borth), under their declared terms and underlying
Copernicus notice, subject to specific rights review. Original
OpenAerialAI code remains Apache-2.0. See NOTICE and the predecessor
proposals for exact model provenance and attribution. No third-party
data or weight file is bundled.

Version 0.13.0 adds a separately gated [five-way comparison with MobileNetV3](ENVIRONMENT_ADDITIONAL_EXPERTS.md), including the existing 50/50 dual control. Choose one comparison plan per explicit approval instead of spending compute on redundant evaluation.

For the separately approved learned scene-level top-1 study see [the router proposal](ENVIRONMENT_LEARNED_ROUTER.md). This dual evaluation remains fixed, not a learned router.

For the reported TorchGeo 0.10.1 import failure and the fixed candidate dependency set, see [unified Colab setup](COLAB_SUITE.md). The standalone notebook does not install or download anything.
