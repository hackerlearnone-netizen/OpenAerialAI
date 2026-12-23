# VisDrone transfer arena

[Results and decisions](ROUND_VISARENA_3641_HE.md) | [Next queue](RENEW3641.md)

Private research only. The two default queues can run concurrently. No
VisDrone training, no pseudo-labeling, no distillation from the comparison
models and no release. The model development branch uses the existing
independently trained Renew lineage. No external detector is a dependency
of either of our fits. Treat this as an evaluation of transfer to new
imagery. The reference detectors were already trained on VisDrone.

## Run the default pair

| Platform | First run with CPU | Then run with GPU | Default PLAN |
|---|---|---|---|
| Kaggle | [prepare](../notebooks/kaggle_visarena_prepare.ipynb) | [dual T4](../notebooks/kaggle_visarena_queue.ipynb) | open |
| Colab | [prepare](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/visarena_prepare.ipynb) | [L4 or A100](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/visarena_queue.ipynb) | references |

1. Use private notebooks and private outputs. Review the terms below before
   setting REVIEWED=True. Use internet on both stages for dependencies.
   The CPU stage downloads test-dev and, for references, the three ONNX files.
   GPU workers use staged data only. Allow space for local copies and snapshots.
2. Attach the full **renew-cpu**, **renew711-cpu** and **renew1819-t4-x2**
   private outputs once each to Kaggle CPU. Wait for ready.json and save
   visarena-open in full. Attach just this CPU output to the GPU queue.
   One T4 adapts Tiny19 and the other Person18. No dependency on Renew24-31.
3. Colab defaults to references. No Kaggle inputs needed. Keep the same
   Google Drive account. CPU writes MyDrive/OpenAerialAI/visarena-v1/visarena-references.
   GPU results go under runs/. Set CU_PER_HOUR to the actual rate. Uses the
   prior estimated 60 CU Sensors ledger including existing reservations.
   Avoid concurrent writers to that ledger. The Colab GPU runtime disconnects
   at exit. This budget is an estimate, not a provider billing limit.
4. CPU defaults to 180 minutes and GPU to 90. Interrupt once and wait for saving.
   In Kaggle, save the entire partial output. To move to a new runtime, attach
   that one previous output alongside the original inputs for the current
   stage and set RESUME_FROM_PRIVATE_OUTPUT=True. Colab resumes automatically.
   Keep versions, inputs and plan unchanged. A download, indexing pass, validation
   or scoring pass may repeat. Prediction blocks contain 16 frames. Optimizer,
   permutation, offset and RNG resume from checkpoints. A hard shutdown may
   lose the latest updates. Do not publish any private outputs.
5. Keep weights.json, summary.json and all private folders. The two fits
   save eight epoch files and two best checkpoints. References run inference
   only. Download the two summaries privately with distinct names. Compare
   using `python tools/compare_visarena.py kaggle.json colab.json`. The tool
   checks matching worker hashes and frames, then orders each panel by APsmall.
   The first row is the best in that panel only.
6. Optional PLAN="all" runs both branches on one platform, sequentially on
   Colab or split across T4s. Use the same PLAN on CPU and GPU. Colab's
   open or all modes require the three original private input directories
   (renew-data, renew711-data, renew1819) under visarena-v1/parents.
   Use `python tools/compare_visarena.py summary.json` for a combined run.

## Protocol

* Adapt each FCOS expert for four epochs from its Renew18/19 checkpoint
  with the original source train partition. Mix small-target crops, degraded
  views and original frames. Keep paired controls on source validation and
  test. Validation selection uses the worse AP50 change across original and
  half-detail views with penalties for lost hit and clean frames. Lock the
  checkpoint before VisDrone scoring. No automatic promotion.
* Use the same 1,610 annotated VisDrone2019-DET test-dev images for all
  models. Predictions only see RGB pixels. Each model gets a full-frame
  test and a separate four-view test using 60% width and height crops at
  the corners, with identical 1344 x 768 letterboxing. Restore native
  coordinates. Apply score floor 0.001, class-wise NMS at IoU 0.60 and
  up to 100 detections per panel per image. Internal proposals and training
  budgets differ across architectures. Compare full against full and tiles
  against tiles. Four views cost more than one.
* Score the shared ontology. Person18 and its successor use pedestrian
  (pedestrian + people) and car (car + van). Tiny19 and its successor use
  car, truck, bus and motor. The shared categories approximate the source
  labels. Ignore unsupported classes. Treat dataset ignore regions and
  others as crowd annotations for every evaluated category. No ground-truth
  masks are drawn into images.
* COCO box AP at IoU 0.50 to 0.95, AP50, AP75, AR100 and per-class scores.
  Primary APsmall and ARsmall use COCO's native 32-squared-pixel area
  boundary. A missing size group is unsupported. Published ten-class numbers
  and old Maps scores using masked input are separate. No world-rank claim.
  [UAV-DETR-R50](https://github.com/ValiantDiligent/UAV-DETR) remains
  a literature reference. An attributable matching checkpoint and its
  redistribution terms were not verified.

## Source and license record

* [Songdo Vision v2](https://doi.org/10.5281/zenodo.21728430) by Robert
  Fonod, Haechan Cho, Hwasoo Yeo and Nikolas Geroliminis, and the
  [KIOS aerial data](https://doi.org/10.5281/zenodo.21216709) by Alexandros
  Vasileiadis, Antonis Savva and Christos Kyrkou use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Retain credits, source URLs, license and notices of resizing, cropping,
  label remapping and training. See [independent initialization](RETRAIN.md),
  [Renew7-11](RENEW711.md), [Renew12-17](RENEW1217.md) and [Renew18-19](ROUND_1819_5562.md).
  Recheck the full chain and owner approval before any weight release.
* [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) by the AISKYEYE
  team, Tianjin University. Cite Zhu et al., Vision Meets Drones.
  [Publisher terms](https://aiskyeye.com/data-protection/) specify academic use
  and CC BY-NC-SA 3.0 and explicitly name 2021. Exact applicability to the
  [2019 mirror](https://huggingface.co/datasets/myn0908/Visdrone2019DET/tree/ee2dea283ac551936c2d356c7e74373b56e61152)
  needs confirmation. Restrict 2019 to private academic evaluation under
  the same constraints pending clarification. No redistribution, training,
  validation selection or commercial clearance from this study.
* EdgeFirst / Au-Zone Technologies
  [YOLOv8m](https://huggingface.co/EdgeFirst/visdrone-yolov8-det/tree/fe0657ddd8a2f678e5596e15efb9189aac198d1b),
  [YOLO11m](https://huggingface.co/EdgeFirst/visdrone-yolo11-det/tree/d370ae5666e04330073575f709306c67d4c55d3b)
  and [YOLO26m](https://huggingface.co/EdgeFirst/visdrone-yolo26-det/tree/ed4f6e79529666a452b3f89021a403a663e389d1).
  FP32 ONNX exports based on tiled training. Weights credited to Ultralytics
  under [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html). Cards and
  vendor measurements have separate CC BY-NC 4.0 terms. No vendor scores
  imported. Use isolated, unmodified private inference only. No bundling
  or network service. The open plan does not fetch these checkpoints.
* Runtime dependencies include [TorchVision](https://github.com/pytorch/vision/blob/main/LICENSE)
  and [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) (BSD),
  [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE)
  (MIT), [COCO API](https://github.com/cocodataset/cocoapi) via
  [pycocotools](https://pypi.org/project/pycocotools/) (BSD), Pillow
  (HPND), NumPy (BSD) and safetensors (Apache-2.0). Dependencies are
  installed separately. Platform and CUDA terms remain separate.
  The repository license applies to our code only.

Rebuild via `python tools/build_visarena.py`. Run `python -m pytest tests/test_visarena.py`.
