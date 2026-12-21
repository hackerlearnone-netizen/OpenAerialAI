# Maps on Colab

Maps is independent of Smart. It reads the existing private OpenAerialAI Drive cache, writes under `MyDrive/OpenAerialAI/adaptation-v1/maps-v1/` and has a separate per-session GPU allowance. There is no cumulative Maps budget. All sessions draw from the same Colab balance. Only run one writer per Maps ID.

## Run

1. Use [maps_prepare on CPU](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/maps_prepare.ipynb) with the existing adaptation-v1/cache from earlier experiments. Allow 20 GB free on Drive. Review sources, enable SOURCE_AND_WEIGHT_REVIEW and enter `prepare-maps` in APPROVED_ACTION. Run all. Wait for **Ready for Maps** and Drive sync. CPU checks pinned model weights and forward passes, verifies downloads and prepares split tensors. Completed splits are reusable on a retry. When H–L burn data is present, all three hashes are checked and the tensors are reused.
2. Use [maps_queue on one L4, A100 or G4](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/maps_queue.ipynb). Choose APPROVED_ACTION `maps`, enable review, keep RUN_ID `maps01` and set MINUTES to 5–90. Enter live UNITS_PER_HOUR, AVAILABLE_UNITS and APPROVED_UNITS covering the selected minutes. Prefer 60–90 minutes to allow for Drive reads. The time limit includes setup. The launcher reserves up to 150 seconds for checkpointing and requests automatic disconnect. Check active sessions afterward. To switch to G4 (RTX PRO 6000 Blackwell), wait for Drive sync, reopen the latest queue with the same run ID and PyTorch version, and enter the new live rate. Existing prepared data from the previous release works unchanged.
3. Press Stop **once** during training and wait for sync. Resume with the same notebook version, ID and prepared data on either GPU with the same Torch release. Recheck the live rate. Completed stages are skipped. AdamW moments, order, best weights, random states and progress are saved roughly every 180 seconds between updates and at controlled stops. An unfinished batch, validation or test can be repeated. Forced shutdown can lose work since the last save. Only restore your own trusted checkpoints.
4. Share the private run's `summary.json` for analysis. Each stage under `runs/maps01/` has its own summary, validation history, batch measurements and `best.safetensors` of trainable parameters. The source weights remain necessary. Per-stage CU estimates cover only the last attempt. Check Colab for the actual total including earlier sessions and setup.

## Automatic order and metrics

| Stage | Train / validation / test | Protocol |
|---|---|---|
| land | 7,470 / 1,602 / 1,602 | Full LandCover.ai split, RGB resized to 320 square. Five pixel labels in order background, building, woodland, water, road. ImageNet ResNet-18 with skip decoder, 12 epochs. |
| drone | 6,471 / 548 / 1,610 | VisDrone2019-DET train, val and annotated test-dev. COCO-pretrained Faster R-CNN ResNet-50 FPN, new ten-class predictor, smaller anchors, six epochs. |
| burn (when cached) | 524 / 160 / 120 | Existing H–L six-band Burn Scars split. Learned projection initialized to visible bands, ResNet-18 with skip decoder, 18 epochs. |

Single seed 20261221. Horizontal flips transform images and targets together. Training probes physical batch throughput with a memory margin and retries smaller chunks on CUDA memory exhaustion. Effective update sizes are 16 for segmentation and 8 for detection. Hardware changes can alter rounding and region sampling. The detection model uses FP32. AdamW rates are 0.00003 on unfrozen encoder parameters, 0.001 for segmentation decoder and 0.0002 for detection heads/FPN. Batch normalization statistics are fixed.

Segmentation uses cross-entropy and Dice loss. Validation mean IoU selects the epoch. Test reports include per-class IoU, confusion matrix, Dice, pixel accuracy and example class-ID PNGs with color previews. The 100-tile H–L pilot uses different examples and resolution. Avoid interpreting score differences as a controlled improvement. The published tile split does not guarantee separation of source orthophotos.

VisDrone classes use IDs 1–10 for pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus and motor. Images are letterboxed to 768 × 448. Invalid, ignored and other-category regions are masked with gray using the supplied annotations. The same preprocessing applies on train, validation and test-dev. COCO-style box mAP at IoU 0.50 through 0.95 selects the epoch. Results include AP50, AP75, recall at 100 detections, and per-class AP including truck. This is a local evaluation with annotated ignore masks, not an official VisDrone challenge score. Test-dev previews show up to five images containing labeled trucks, with predictions above 0.35. Preview selection is illustrative. Scoring uses predictions down to 0.01. No claim about forest trucks, hidden vehicles or generalization to other sensors follows from this dataset.

`drone/detections.json` stores a zero-based image index into filenames, a one-based category ID, confidence and [left, top, width, height] in original pixels. The filename list is ordered by test-dev ID.

## Apply a checkpoint to a new photo

With the matching repository checkout and dependencies, make `src` and `experiments` importable. This helper accepts unannotated RGB photos and returns truck and other boxes in [left, top, right, bottom] pixels, or an indexed segmentation mask. Large scenes may need tiling for small objects.

```python
from pathlib import Path
from PIL import Image
from maps.inference import restored, predict_image

root = Path("/content/drive/MyDrive/OpenAerialAI/adaptation-v1")
photo = Image.open("scene.jpg")
detector = restored(root, "maps01", "drone", device="cuda")
boxes = predict_image(detector, photo)
print([box for box in boxes if box["label"] == "truck"])
masker = restored(root, "maps01", "land", device="cuda")
predict_image(masker, photo).save("land_ids.png")
```

## Sources and terms

- [LandCover.ai TACO package](https://huggingface.co/datasets/isp-uv-es/landcover-ai-taco) credits Boguszewski et al. and lists CC BY-NC-SA 4.0. Check restrictions before distribution or organizational use.
- [VisDrone dataset](https://github.com/VisDrone/VisDrone-Dataset) and [archive mirror](https://huggingface.co/datasets/myn0908/Visdrone2019DET). Review upstream access and usage conditions before use. Public access alone does not grant redistribution rights.
- [H–L Burn Scars sources](HL.md), [Torchvision pretrained models](https://pytorch.org/vision/stable/models.html), [pinned revisions and digests](../experiments/maps/data.py). No datasets or trained weights are committed.
- Regenerate both embedded snapshots with `python tools/build_maps.py`. All Colab metrics are pending.
