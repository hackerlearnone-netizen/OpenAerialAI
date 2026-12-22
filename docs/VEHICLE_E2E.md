# Vehicle detection and tracking on Kaggle

The detector and tracker receive full aerial frames and predicted positions. Labels are used for appearance training, validation and scoring. The existing Renew2 Kaggle job is independent.

## Private inputs and order

1. Run [CPU preparation](../notebooks/kaggle_vehicle_e2e_prepare.ipynb) privately with Internet enabled and no inputs. Review the source and settings, then set `REVIEWED = True`. The download is about 5.68 GB. Save the entire private output containing `vehicle-e2e-data/ready.json`.
2. Attach that output and your private [Renew Kaggle detector output](RETRAIN.md) to the [GPU queue](../notebooks/kaggle_vehicle_e2e_queue.ipynb). At least one of `songdo/` and `songdo-context/` must contain the original `fit.json` and `best.safetensors`. The Renew2 Kaggle SAR and segmentation models cannot substitute for this detector.
3. Optionally attach a private `air/` directory containing `fit.json` and `best.safetensors` from [Renew2 Colab](RETRAIN2.md). Use only the matching D1 training split. If absent, Kaggle trains the appearance encoder from scratch and retains all ten epochs and the validation winner. Colab is optional.
4. Select T4 x2, review the settings, set `REVIEWED = True` and run all. Internet can be off. Validation runs concurrently when both detectors and GPUs are available. A single GPU also works. Appearance training and final testing each use one device.

## Resume and privacy

Defaults are 180 minutes on CPU and 90 minutes on GPU. Interrupt once and wait for saving. Keep all private outputs. In a new session attach the original inputs and latest partial output of that stage, then set `RESUME_FROM_PRIVATE_OUTPUT = True`. In the same workspace rerun unchanged. Keep the software versions, code and private inputs fixed. Only attach trusted outputs.

Downloads resume when supported by the server. Incomplete preparation may repeat. Training uses Renew2 checkpoints. Each processed frame is cached. Association and scoring can repeat from saved predictions. Time limits are cooperative.

Keep the entire `vehicle-e2e/` output private, including weights, embeddings and tracks. Only `summary.json` is needed for review. There is no model upload or promotion.

## Protocol

Sohyeong Kim, Georg Anagnostopoulos, Emmanouil Barmpounakis and Nikolas Geroliminis, [pNEUMA Vision](https://zenodo.org/records/7426506), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use D1 frames 1–300 for appearance training, 1051–1170 for validation and 1701–1860 for testing. Internal frame indices start at zero. Each identity seen in earlier splits is ignored during scoring and can absorb at most one unmatched detection per frame after eligible matches.

- Divide each 3840 × 2100 frame into nine overlapping tiles, resize to 960 × 544, project predictions back to native coordinates and apply class-independent NMS at IoU 0.45. Retain up to 300 boxes. Extract 96 × 96 crops at predicted centers and resize to 64 × 64 for the encoder.
- Select a detector and threshold from 0.05, 0.15, 0.30 and 0.50 using motion-only validation IDF1, breaking ties by MOTA and then higher threshold. Save `selection.json` before full-frame test inference. The separate crop-based retrieval metrics from encoder training are excluded from selection.
- Compare motion alone with motion plus appearance on identical test detections. Private files `motion.json` and `appearance_motion.json` contain local track IDs, native xyxy boxes, centers, confidence and zero-based Songdo class labels.
- Match centers one-to-one within 32 native pixels regardless of subtype. Report precision, recall, false alarms, misses, changes from the last matched identity, MOTA and global trajectory IDF1. The IDF1 delta is appearance plus motion minus motion alone.

This custom urban single-clip test does not measure box AP, subtype accuracy, cross-camera identity or forest performance. Unannotated vehicles may count as false positives.
