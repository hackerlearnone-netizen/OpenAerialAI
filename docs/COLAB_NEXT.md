# Private Colab experiments after VisArena

[Transfer results](ROUND_TRANSFER_HE.md) · [המשך בלי לחזור על Transfer](COLAB_RESUME_HE.md) · [VisArena results](ROUND_VISARENA_3641_HE.md) · [Comparison](WORLD_BENCHMARKS_HE.md)

## Detection and Fusion02

After Transfer completes, use `PLAN = "foundation"` directly, even if you originally used `detection`. Both routes use the same Foundation folder. If `visarena-foundation/ready.json` is present, keep it and the existing outputs. Once preparation has synced and the GPU and shared ledger are free, use the updated GPU notebook with the original library versions. Both previous CPU manifest versions are accepted. Keep the budget file. The failed save at `device.type` did not write a new resume.pt, so an interrupted fit can restart from its beginning if no earlier checkpoint exists.

If the original queue stopped at `Starting mobile` with an in-place inference tensor error, reopen the updated GPU notebook and rerun with the same plan, Drive and library versions. The corrected queue accepts the original CPU manifest and preserves completed prediction chunks. Keep the existing preparation and budget ledger.

[CPU preparation](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/colab_next_prepare.ipynb) · [GPU queue](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/colab_next_queue.ipynb)

Use the same Drive as VisArena and the original Renew Colab run. Select a plan in both notebooks. Review the terms below, set `REVIEWED = True` and run all on CPU. Wait for setup and Drive synchronization. On L4 or A100 enter the current Resources rate in `CU_PER_HOUR`, set the same plan and review flag, then run all.

| PLAN | Order and inputs under MyDrive/OpenAerialAI |
|---|---|
| detection (default) | transfer then foundation. Requires both sets of inputs below. |
| transfer | Reuse visarena-v1/visarena-references/{ready.json,frames.json,test.zip}. Fetch two TorchVision COCO weights to colab-next-v1/hub on CPU. |
| foundation | Same files plus one completed sensors-next/renew-v1/*/data bank with parking train, validation and test. |
| fusion | Use adaptation-v1/fsp-v1/data with prepared validation and test chunks, optical and SAR weights, plus runs/fsp/fusion/{summary.json,best.safetensors}. |
| all | detection followed by fusion. Requires all inputs. |

Single-plan reports live at `colab-next-v1/visarena-<plan>/runs/summary.json`. Combined plans also write `colab-next-v1/visarena-<plan>/summary.json`. Preserve all subdirectories. Completed single plans are reusable. If KIOS is unavailable, run transfer first. Never publish the files in Drive.

### Detection protocol

Compare Faster R-CNN with MobileNet V3 Large FPN and ResNet50 FPN using the TorchVision COCO_V1 checkpoints. No VisDrone fitting or threshold selection. Reuse [VisArena](VISDRONE_ARENA.md) frames, full and tiled geometry, group mappings and scoring. Map COCO person, car, motorcycle, bus and truck to the corresponding shared classes. COCO person covers both pedestrian groups and car approximates car plus van. The vehicle and people/car panels overlap. Run the paired retention audit on cached boxes at confidence 0.30 and IoU 0.50, with the same 100 prediction cap. Threshold calibration can differ between models.

Foundation tunes only each ROI classifier and box regressor on [KIOS](RETRAIN.md) for three epochs. All other parameters stay frozen. Select by KIOS validation AP50. Compare the original and tuned models on the same KIOS test images and inspect lost hits and false alarms. Evaluate the tuned model on the people/car panel only. The backbones and proposal networks differ between models. This measures transfer of the complete detector and head adaptation. No claims about isolated backbone effects, global rank or verified absence of pretraining overlap.

Keep all six epoch snapshots, two validation winners and weights.json private. These are research branches using third-party weights. Preserve the [TorchVision BSD notice](https://github.com/pytorch/vision/blob/main/LICENSE), [PyTorch notice](https://github.com/pytorch/pytorch/blob/main/LICENSE), [COCO source terms](https://cocodataset.org/#termsofuse), [VisDrone research conditions](VISDRONE_ARENA.md) and [KIOS credit](RETRAIN.md). No authorization to redistribute checkpoints is inferred from the code license.

### Fusion02

Reuse the [FSP](FSP.md) optical, SAR and continued gated models. Estimate missing optical coverage from all-zero optical pixels. Route missing SAR to optical, missing optical to SAR and partial obstruction to gated fusion above the selected threshold. Compare 5%, 15% and 30% cutoffs with always-gated inference. Select by worst validation mIoU across paired, simulated obstruction and two missing-sensor conditions. Report all test panels with the locked choice. This is a synthetic missing-data test. All-zero pixels can also indicate nodata. No new weights.

## Sensors73–75 and Router V19

[CPU preparation](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors73_75_prepare.ipynb) · [L4/A100 queue](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors73_75_queue.ipynb)

Keep the full [V17 source tree](ROUTER_V18.md) on the original Drive. Leave TASKS at [73, 74, 75]. Review and set REVIEWED, run CPU first, then GPU with the current CU rate. The inherited CPU validation also prints the V18 readiness message before V19. Wait for V19. Outputs are in sensors-next/sensors7375-v1/73-74-75/runs.

73 screens three-expert probability averages globally and in each of two existing routing regions in blocks of twelve. 74 nominates one candidate per context on the search half and requires independent confirmation with no supported class or domain decline. V17 remains the fallback. 75 evaluates the locked policy on the same 13 panels. Review router-v19.json and summary.json. Frozen experts only. No automatic deployment.

## Resume and budget

One Colab GPU writer at a time across these queues and Sensors. They share the existing estimated 60 CU ledger including prior reservations. Actual billing can differ. Kaggle Renew36–41 is independent. Default GPU windows are 90 minutes. Interrupt once and wait for checkpointing, Drive sync and disconnect. Rerun unchanged on the same Drive and library versions. An interrupted preparation step, scoring panel, validation, search block or training interval can repeat. No fixed completion time is guaranteed.

Build with `python tools/build_colab_next.py` and test with `python -m pytest tests/test_colab_next.py tests/test_v18.py`.
