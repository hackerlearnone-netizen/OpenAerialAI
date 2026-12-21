# Maps02 and Maps03 on Colab

These two notebooks use the [measured Maps01](COLAB_RESULTS_MAPS01.md) run. Keep the original Drive cache, maps-v1/data, maps-v1/runs/maps01 and hl-v1/data under MyDrive/OpenAerialAI/adaptation-v1. Review the [data and weight terms](MAPS.md) before running. Allow 10 GB of additional free Drive space. Use one writer at a time.

1. Open [maps23_prepare on CPU](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/maps23_prepare.ipynb). Set SOURCE_AND_WEIGHT_REVIEW to True and APPROVED_ACTION to `prepare-maps23`. Run all. It checks the original split and weight hashes, reconstructs the three models, runs CPU forward checks and downloads the pinned VisDrone training archive to local scratch space. Only the new training crops are added to Drive. Wait for **Ready for Maps23** and Drive sync. A retry reuses completed chunks of up to 256 crops. An unfinished download or chunk may repeat.
2. Open [maps23_queue on one L4 or A100](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/maps23_queue.ipynb). Set SOURCE_AND_WEIGHT_REVIEW to True, APPROVED_ACTION to `maps23` and keep RUN_ID `maps23`. Enter live UNITS_PER_HOUR, AVAILABLE_UNITS and an APPROVED_UNITS allowance covering the session. MINUTES defaults to 90 (5 to 90). The time cap covers setup and reserves up to four minutes for saving. It is per session and separate from Smart. The launcher requests automatic disconnection. Verify in Manage sessions.
3. Stop once and wait for checkpointing and Drive sync. Rerun the same queue with the same ID, code, Torch release and prepared data, updating the GPU rate. Switching L4 and A100 is supported. Automatic physical batch sizing can change numerical results. Each optimizer update still targets eight detector images or sixteen segmentation images except the final short group. Active training saves AdamW state, permutation, offset, best trainable parameters and RNGs on controlled stops and roughly every three minutes between updates. A forced shutdown can lose recent work. Loading, validation and test may repeat. Only restore your own private checkpoints.
4. Keep the full `maps23-v1/runs/maps23/` folder. The queue checks completed stages and skips training them. Each task saves full model state dictionaries for every completed epoch and best.safetensors, plus fit.json and summary.json. An active resume.pt is a recovery checkpoint, potentially older than the final epoch. Use best.safetensors for inference with the matching architecture. At completion check progress.json and weights.json, then share the top-level summary.json for analysis. The delta fields use fractional units relative to Maps01. Last-attempt cost estimates exclude startup and previous attempts.

## Training order

| Order | Stage | Additional epochs | Main validation metric |
|---|---|---:|---|
| 1 | Maps02 drone | 4 | COCO-style mAP |
| 2 | Maps03 land | 6 | Five-class mIoU |
| 3 | Maps03 burn | 6 | Two-class mIoU |

Each stage starts a fresh lower-rate AdamW optimizer from the corresponding Maps01 weights. Epoch zero retains the original checkpoint if validation fails to improve. Training uses the original splits. Validation and testing still use Maps01 full-frame preprocessing.

Maps02 replaces 3,236 of 6,471 training frames with deterministic crops up to 768 by 448 pixels from the original images. Crops prioritize trucks, then smaller boxes. Boxes retaining less than half their original area are masked. The other 3,235 frames preserve full-scene context. Check truck AP together with overall mAP and recall.

Maps03 adds paired vertical flips alongside horizontal flips. Land gives road pixels an additional half-weight cross-entropy term. Burn keeps the original six channels and ignores unlabeled pixels. Check road and burned IoU alongside mIoU.
