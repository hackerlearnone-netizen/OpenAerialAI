# Vision3 on Kaggle

[Prepare on CPU](../notebooks/kaggle_vision3_prepare.ipynb) · [Train on two T4s](../notebooks/kaggle_vision3_queue.ipynb)

## Run privately

1. Import **prepare** into a private CPU notebook with Internet enabled. No earlier inputs are required. Review the sources, rights, provider quota and settings before setting `REVIEWED = True`. Run all. The default time window is 180 minutes. Save the entire private output containing `vision3-data/ready.json`. A partial preparation only contains progress and cached inputs. Complete it before allocating GPUs.
2. Import **queue** with T4 x2. Attach exactly one matching prepared output. Internet can be disabled. Review settings, set `REVIEWED = True` and run all. Each worker sees one GPU. The default session window is 90 minutes. These are cooperative limits per invocation. I/O and checkpointing can run past the limit. Budget for multiple sessions and end idle sessions manually.
3. To pause, interrupt the running cell **once**. Wait for the checkpoint messages. Save the full private files before leaving. Rerun in the same workspace with the original settings. In a new session attach the previous paused output for that step and set `RESUME_FROM_PRIVATE_OUTPUT = True`. GPU resume also requires the original CPU output. Use the same notebook pair and compatible Torch and Torchvision versions. Never attach untrusted checkpoints.
4. CPU preparation reuses completed splits and finished downloads. It may repeat an incomplete download or decode. GPU checkpoints store the next batch, permutation, optimizer, random states, best state and trainable parameters. Frozen tensors come from the pinned base. Checkpoints are written on a cooperative stop and about every three minutes during training. A hard shutdown can lose unsaved work. Validation and test scoring can restart from their beginning.
5. After both lanes finish, keep all of `vision3-kaggle` privately. Verify both lane files show completion. Expect `weights.json` with **90 epoch snapshots and 9 selected checkpoints**, plus `summary.json`, per-model histories, test boxes or masks in prepared row order and prediction hashes. The selected checkpoints can duplicate epoch weights. Reuse the CPU output to map predictions to source scenes and tile origins.

## Study design

One screening seed (42). Each lane runs sequentially and the lanes can move between families independently.

| GPU | Automatic order |
| --- | --- |
| 0 | Native detector → stacked change → radar control → difference change → gated fusion |
| 1 | Tiny-anchor detector → optical control → Siamese change → stacked fusion |

### Small objects

Two COCO-pretrained Faster R-CNN ResNet50 FPN variants use 512-pixel native VisDrone tiles. The second enlarges the tile to 768 for the network and uses smaller anchors. Three epochs each, batch two. Sample one crop per selected frame with 1,800 training, 400 validation and 800 test-dev frames. Training can target a small instance. Validation and test crop origins are independent of labels. Ignore regions are painted over. Boxes are clipped to tile boundaries.

Select on validation small-object AP50. The local 101-point metric uses one-to-one IoU matching at 0.5, up to 100 predictions per crop and a small box area below 1,024 square pixels after clipping. Unmatched large detections are excluded in the small slice. Report all-size AP50, small AP50 and class supports. This pilot cannot establish full-frame performance or a direct improvement over [Maps23](COLAB_RESULTS_MAPS23.md).

### Building change

Use LEVIR-CD split by original scene, 445 training pairs, 64 validation pairs and 128 test pairs. Resize to 512 pixels, using nearest neighbors for masks. The pinned PNGs include sparse values of 156 and 254 in 32 of 637 masks. Treat these as changes along with 1 and 255, keep 0 as background and reject other values. Compare stacked dates, stacked dates plus absolute difference and a shared Siamese stem with absolute feature difference. The binary mask marks changed buildings without inferring the direction of change.

### Sensor fusion

Use 252 training, 89 validation and 90 test scenes from the Sen1Floods11 v1.1 hand-labeled lists. Reproject Sentinel-1 VV/VH and Sentinel-2 red, green, blue and near-infrared bands onto each reference mask. Clip radar to −35 through 5 dB and scale optical values by 10,000. Ignore unknown labels and missing coverage. Compare radar alone, optical alone, early concatenation and learned spatial gating on the same valid pixels. Optical cloud cover and different acquisition times remain possible confounders. This measures water extent.

Both pixel tasks train compact encoder-decoders from scratch for 12 epochs, batch four. Selection uses validation positive-class IoU. The report includes test IoU, positive F1 and confusion matrices. The fusion comparison subtracts the validation-selected single-sensor control's test IoU from the validation-selected fusion model's test IoU. Negative deltas are retained.

## Provenance and limitations

Review [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) and its [pinned mirror](https://huggingface.co/datasets/myn0908/Visdrone2019DET/tree/ee2dea283ac551936c2d356c7e74373b56e61152), [Torchvision detection weights](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth), [LEVIR-CD](https://justchenhao.github.io/LEVIR/) and the [EVER-Z mirror](https://huggingface.co/datasets/EVER-Z/torchange_levircd/tree/0e2b4b4f7fd844f33ae7924ce81f3da4ae6d2e3e), and [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) before processing. The CPU stage checks pinned archive, shard, weight and split-list hashes. Individual flood rasters are fingerprinted at download. Private hosting, training and downstream redistribution rights require operator review. Keep data, imagery, detailed predictions and weights private.

Build with `python tools/build_kaggle_vision3.py`. Run the focused checks with `python -m pytest tests/test_vision3.py`.
