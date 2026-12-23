# Sensors63–70 and Router V17

[Completed results and decisions](ROUND_ATLAS_V17.md) | [Next experiments](ROUTER_V18.md)

[CPU preparation](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors63_70_prepare.ipynb) · [L4/A100 queue](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors63_70_queue.ipynb) · [Previous results](ROUND_1819_5562.md)

Keep [Sensors55–62](SENSORS55_62.md) and all preceding Drive inputs,
registries and weights intact under MyDrive/OpenAerialAI/sensors-next.
Retain the original data credits and restrictions. Nothing is published.

1. Select CPU, review inputs, set REVIEWED to True and run all. Keep TASKS
   at 63 through 70 in both notebooks. CPU verifies inherited file hashes,
   checks the V16 registry and creates deterministic validation partitions.
   Wait for Ready and Drive synchronization. No new datasets are downloaded.
2. Run the queue on one L4 or A100. Set REVIEWED to True and CU_PER_HOUR
   to the current rate. The 90-minute default covers one session. The shared
   Sensors 60 CU ledger includes prior runs and reservations. Check available
   time and use only one Sensors writer. Atlas has a separate directory.
3. Interrupt once and wait for saving and Drive sync. Resume with the same
   source, task order, inputs and PyTorch version. Update the rate if changing
   GPU. A partial evaluation, calibration half or CPU scan may repeat.
   Uncontrolled termination can lose updates after the last periodic save.
4. Keep the complete sensors6370-v1/63-64-65-66-67-68-69-70 directory. The
   eight fits produce 58 epoch files and eight best files. Inspect runs/weights.json,
   router-v17.json, benchmark.json and summary.json. Preserve resume.pt on pause.

| Task | Continuation |
|---|---|
| 63 | 56-rare with full views and foreground-focused crops |
| 64 | 55-swin with thermal-channel dropout |
| 65 | 47-rare with mixed spatial detail |
| 66 | 32-als with perturbations to laser features |
| 67 | 50-jitter with spectral gain variation and masked bands |
| 68 | 50-control with dropped contiguous hyperspectral bands |
| 69 | 42-siamese with alignment perturbation and 60-early with additional flood adaptation |
| 70 | Lock V17 and compare V15, V16 and V17 on all 13 panels |

V17 screens single experts, pairs and the earlier policies. Rank by domain
mean, weakest domain, overall score and a small cost per extra expert.
Select one challenger on half of the available validation rows. Require it
to improve V16 overall on both halves without losses for supported classes
or domains. Otherwise keep V16. V16 can still invoke up to three experts.
The split is a selection safeguard. These validation sets were also used
for checkpoint selection and are not independent geographic tests.

Use `sensors6370.route(bank,out,g,x,available,device,flood=False)` with the
original prepared tensor layout, declared family and available channels.
Set flood=True only for the declared flood context. The Italian calibration
windows are separate from the general change validation set. Incompatible
actions fall back to compatible V16 experts. Unknown raw sensors are outside
this protocol. The test comparisons retain per-domain and per-class scores,
and count rows that gained or lost correct predictions. For segmentation
a row is a tile, for spectral and laser tasks a sample. The 13 panels include
previously inspected tests. Require new locations before generalization
claims. No automatic deployment.

Build with `python tools/build_v17.py` and test with `python -m pytest tests/test_v17.py`.
