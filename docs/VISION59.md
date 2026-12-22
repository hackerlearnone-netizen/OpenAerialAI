# Vision5 through Vision9 on Kaggle

[Prior results](KAGGLE_RESULTS_VISION4_SENSORS09.md) · [CPU notebook](../notebooks/kaggle_vision59_prepare.ipynb) · [T4 x2 notebook](../notebooks/kaggle_vision59_queue.ipynb)

## CPU preparation

Use a private notebook with Internet enabled. Attach these four inputs with their folder structure intact.

| Input | Required content |
| --- | --- |
| [Vision4b CPU](https://www.kaggle.com/code/yehudarubin/openaerialai-vision4b-cpu) | Original `vision4-data/ready.json`, sequence tensors, metadata and ResNet18 weights |
| [Vision4b training](https://www.kaggle.com/code/yehudarubin/openaerialai-vision4b-t4-x2) | `vision4-kaggle/weights.json` and the dual Re-ID best weights |
| Sensors09 thermal training | `sensors913-kaggle/{42,137,2026}/detection/frcnn/best.safetensors` from the isolated thermal run |
| [VeRi on Kaggle](https://www.kaggle.com/datasets/abhyudaya12/veri-vehicle-re-identification-dataset) | `VeRi/ReadMe.txt`, `image_train` and `image_test` |

Optionally attach the complete **Vision3 GPU** output containing `vision3-kaggle/summary.json`, weight index and validation-selected detector. Without it Vision9 uses the pretrained COCO Faster R-CNN baseline. The summary identifies the actual detector. Never mix these protocols in a single comparison.

Review source permissions, private hosting, attribution, privacy and available quota. Set `REVIEWED = True` and run all. Allow disk space for the prepared inputs and the largest temporary archive. CPU downloads AID, LLVIP, UAVDT original frames and COCO weights, with digest checks. Large ZIP files are processed sequentially. The CPU default is 180 minutes per invocation. Save all private output files and check for `vision59-data/ready.json` before allocating GPUs.

## Automatic training and evaluation

Use T4 x2 and attach the new CPU output only. Internet can be disabled. Set `REVIEWED = True` after review. Run all. GPU default is 90 minutes per invocation. Limits are cooperative and verification, I/O and checkpoints can extend elapsed time. More than one invocation may be needed. End idle sessions manually.

| Lane | Automatic order |
| --- | --- |
| 0 | AID average → VeRi GeM → motion → memory → velocity → integration |
| 1 | VeRi average → AID dual → AID GeM → VeRi dual → three LLVIP evaluations |

Interrupt **once** and wait for both workers to save. Rerun in the current workspace or save the entire private output before disconnecting. In a new session reattach the inputs for that step plus the paused output and set `RESUME_FROM_PRIVATE_OUTPUT = True`. Keep the notebook pair, attachments and Torch environment unchanged. Only restore your own files. CPU reuses completed stages, processed frame sequences and range downloads where supported. Active fits save model parameters, optimizer, best state, order, offset and RNG every three minutes between updates and at a controlled stop. Completed jobs are checked and skipped. A hard stop can lose recent progress. Feature extraction and validation can repeat. Thermal evaluation caches 50-image blocks. Integration resumes at sequence boundaries.

Save all of `vision59-kaggle` privately. Check both lane files, `weights.json` and `summary.json`. Nine fits at six epochs each produce 54 epoch snapshots and nine selected files. Four additional evaluations run without weight updates. Keep inherited models and manifests in the CPU bank. Never publish raw footage, locations, indexes or track records without appropriate permission.

## Evaluation design

- **5 · Aerial scene search.** [AID](https://huggingface.co/datasets/isaaccorley/aid/tree/e6767964e40f567a18eac6e6ca5fce397e4ce411) has 30 classes. Start with 6,000 training, 2,000 validation and 2,000 test images. Exclude exact duplicates after resizing. Train on groups of four within each class. Split each evaluation class into query and gallery halves. Compare average, GeM and dual pooling by validation mAP. This measures semantic similarity.
- **6 · Cross-camera retrieval.** Reserve 80 eligible training identities for validation. Use the disjoint VeRi test identities for evaluation. Pick one query and up to nine gallery views per vehicle from distinct cameras. Cap training at eight crops per identity. Exclude duplicate resized crops. Report mAP and Rank-1/5. This is a sampled street-camera protocol, separate from aerial within-video results. A likely match cannot establish identity.
- **7 · Tracking.** Use [Vision4b](VISION4.md) splits and archived UAVDT FRCNN detections. Fit motion, hybrid with two missed observations allowed, and hybrid with velocity extrapolation. Both hybrid variants reuse the frozen Vision4b dual encoder. Select by validation IDF1. Count ID changes, interrupted matches and vehicles never matched using per-frame one-to-one IoU matching at 0.5. The gap count includes reappearances after leaving the frame.
- **8 · External thermal test.** Evaluate the three unmodified Sensors09 detectors on a fixed sample of 600 [LLVIP](https://huggingface.co/datasets/jsonhash/LLVIP/tree/ac1fd33a71b5b6290638800a724c323f99307152) infrared test images. Only pedestrian AP50 is supported. No LLVIP fine-tuning or checkpoint selection. Check the [LLVIP source](https://bupt-ai-cz.github.io/LLVIP/) and [prior attribution](KAGGLE_RESULTS_VISION4_SENSORS09.md).
- **9 · End-to-end pilot.** Run the optional Vision3 detector or the [COCO baseline](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth) on full frames from the nine [UAVDT](https://huggingface.co/datasets/vanthanh/UAVDT-Benchmark-M/tree/ad1cfbe161c183cfdee26f6c42c6fff6552a54dc) test clips. Keep car, truck and bus detections at score 0.30 or above, plus vans for Vision3. Embed the predicted crops with the frozen Vision4b dual encoder. Apply the Vision7 validation winner and save boxes, tracks, embeddings and search results. Ground truth is used for scoring and selecting the first matched query per vehicle. Search all detections at least 20 frames later in the clip, including false alarms. Rank metrics condition on an initial match and a nonempty later gallery. Report misses alongside retrieval. Clip-local detection indices follow frame order, then box order.

One seed per new fit. The three thermal seeds come from the earlier study. Reused benchmarks and these custom protocols are exploratory. The VeRi listing identifies a noncommercial license. Review original dataset terms and any exceptions per source version before using or sharing outputs. No assumption of sublicensing applies.

Build with `python tools/build_kaggle_vision59.py`. Run focused tests with `python -m pytest tests/test_vision59.py`.
