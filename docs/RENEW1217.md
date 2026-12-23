# Renew12–17 and Router V14 • private Kaggle

Separate from Colab. Retain the [previous source notices](RENEW711.md) and [HIT-UAV attribution](RETRAIN.md). Review the author and archive terms, including the HIT-UAV discrepancy. Keep all data, kernels, outputs and weights private.

1. Run [CPU preparation](../notebooks/kaggle_renew1217_prepare.ipynb) with internet enabled. Keep renew1217-data. HIT-UAV test frames are used only to assess thermal transfer of car detectors. A single thermal band is repeated across three channels.
2. Attach that output plus renew711-cpu, renew-cpu, vehicle-e2e-cpu, renew36-t4-x2, renew711-t4-x2 and vehicle-e2e-t4-x2 from your own account. Run the [private dual T4 queue](../notebooks/kaggle_renew1217_queue.ipynb) with internet off. Set REVIEWED after review in each notebook. Both lanes use private prior checkpoints.
3. Interrupt once and allow checkpointing. The default window is 90 minutes. To resume from a saved output, attach the whole partial output alongside the same inputs and enable RESUME_FROM_PRIVATE_OUTPUT. Keep source and software versions fixed. Preserve all of renew1217, including epoch files, selected weights and manifests.

12 focuses on people, 13 on motorcycles and 14 on trucks. 15 is the thermal transfer assessment. 16 shares a backbone across separate KIOS and Songdo heads. 17 compares the earlier offline tracking policy against contrast normalization and a higher-resolution tiny detector. V14 uses image contrast and object size from the small detector to choose Songdo specialists by validation AP50. Sparse bins fall back to the overall validation leader. These are exploratory comparisons.

## Starting points from Renew7–11

On 500 Songdo test frames, the small specialist reached 75.79% macro AP50 versus 71.95% for Dense. Its car, bus, truck and motorcycle scores were 98.46%, 93.25%, 77.37% and 34.08%. On 240 KIOS frames the parking specialist reached 31.02% person AP50 and 95.06% car AP50. The joint car detector reached 98.34% on Songdo and 94.98% on KIOS. Both sources were used in training. On 160 pNEUMA test frames, the offline four-hit filter reduced switches from 298 to 220 at a cost of 113 fewer true positives. IDF1 was 27.27% and MOTA remained negative at −29.57%. V12 picked the same expert in both brightness bins. Early fusion led Renew11 at 6.16% foreground mIoU. These are repeated benchmarks.
