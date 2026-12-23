# Renew28-31 and Retrieval C/D

[Results and decisions](ROUND_FSP_RENEW28_31_HE.md) | [Aggregate metrics](../results/renew28_31_summary.json) | [Next detection and tracking experiments](RENEW3235.md)

[Private CPU notebook](../notebooks/kaggle_renew2831_prepare.ipynb) | [Private dual T4 notebook](../notebooks/kaggle_renew2831_queue.ipynb) | [Previous measurements](RENEW2023.md#completed-run)

## Run on Kaggle

Import each notebook privately. Disable internet. Use trusted private outputs
from these six notebooks (suffixes after openaerialai-). Use the full completed
version after any resumes, exactly once per input. Renew24-27 is independent.

| Input | Required contents |
|---|---|
| renew-cpu | renew-data, Songdo |
| renew1217-cpu | renew1217-data, all HIT-UAV splits |
| vehicle-e2e-cpu | vehicle-e2e-data, pNEUMA splits |
| vision59-cpu | vision59-data, VeRi, AID and ResNet18 initialization |
| renew1819-t4-x2 | renew1819/tiny19 |
| renew2023-t4-x2 | renew2023/summary.json, 21, A, B and both sets of 22 frame detections |

1. Run preparation on CPU. Review sources and set REVIEWED=True. It checks
   parent hashes, prepared assets and VeRi identity splits, then indexes
   cached detections at confidence >= 0.30. Save the full renew2831-data
   directory with ready.json as private output.
2. Attach the same six inputs plus the new CPU output. Select two T4 GPUs,
   set REVIEWED=True and run all. GPU 0 runs 28, 30 and 31. GPU 1 runs 29,
   C and D. The lanes are independent. One may finish earlier.
3. MINUTES defaults to 90 per session. Interrupt once and wait for the
   worker to save. Retain the full working directory for that stage.
   For a new session add the latest partial output for that stage and
   set RESUME_FROM_PRIVATE_OUTPUT=True. Keep the same inputs, notebook and
   software versions. Resume on the same machine with the existing directory.
   Checkpointing preserves optimizer state, permutation, RNG and next batch.
   CPU verification, individual evaluations or a tracking setting may repeat.
   Forced termination may lose work since the last save.
4. Confirm both lane files show done=3 and current=null. Keep renew2831/
   including summary.json, weights.json, policies, reports, intermediate
   predictions and all 27 weight files (22 epochs plus five best checkpoints).
   A successful session may indicate a pause. Keep all original parents.

## Evaluation

| Stage | Protocol |
|---|---|
| 28 | Continue Tiny19 on Songdo. Repeat training frames with extra or poorly localized predictions. Retain full detail alongside synthetic half and quarter detail. Penalize additional false alarms and lost hit or clean frames in worst-scale validation utility. |
| 29 | Continue Transfer21 on the official HIT-UAV training split. Use person and car only, repeat the thermal channel three times, sometimes invert training contrast. Compare with the same parent on official validation and test. |
| 30 | Fit a small confidence calibrator over saved Pyramid detections, box dimensions, prior-frame support and Tiny19 agreement. Train on the first 60 pNEUMA validation frames, select by Brier score on the remaining 60. |
| 31 | Compare raw and calibrated scores with different thresholds, appearance weights and track lengths. Lock a policy on the latter 60 frames. Require no fewer matches per frame, no extra FP, FN or switches and no lower IDF1. Compare on the original 160 test frames. |
| C | Continue A on VeRi, matching frozen parent embeddings while learning from harder views. Compare solo and blended embeddings across cameras. |
| D | Continue B on AID, compare parent and adapted embedding mixtures with and without query expansion. Count lost and gained top results. |

Stage 30 measures candidate correctness within 32 pixels with greedy matching.
It cannot recover missed detections. Stage 31 uses the previous trajectory
scorer. Adjacent calibration and selection frames can share vehicles and
background. Stage 29 changes HIT from external transfer to in-domain adaptation.
Previously inspected tests are regression panels. New sites and independent
footage are required before generalization claims. No automatic deployment.

Retain [source credits](RENEW2023.md), [HIT-UAV terms](RETRAIN.md) and
[retrieval restrictions](VISION59.md). VeRi stays isolated from tracking.
Keep all outputs and weights private. Rebuild with
`python tools/build_renew2831.py` and test with `python -m pytest tests/test_renew2831.py`.
