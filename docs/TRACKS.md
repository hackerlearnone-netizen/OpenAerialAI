# RGB, multispectral and fusion experiments

Prepared for owner-run Colab sessions. No measured results for these tracks yet. Use the dedicated notebooks below. All include the code snapshot. No manual source upload is needed.

## Run order

| Step | Notebook | Device | Settings | APPROVED_ACTION |
|---|---|---|---|---|
| 1 | [Prepare](../notebooks/track_prepare.ipynb) | CPU | SCOPE = AB | `prepare-AB` |
| 2A | [RGB](../notebooks/track_A.ipynb) | L4 | RGB_RUN = auto, SWEEP = True | `A-sweep` |
| 2B | [Multispectral](../notebooks/track_B.ipynb) | L4 | Default | `B` |
| 3 | [Prepare](../notebooks/track_prepare.ipynb) | CPU | SCOPE = C | `prepare-C` |
| 4 | [Fusion pilot](../notebooks/track_C_pilot.ipynb) | L4 | RUN_ID = study01 | `C_pilot` |
| 5 | [Large fusion experiment](../notebooks/track_C_large.ipynb) | B200 only | Same RUN_ID as pilot | `C_large` |

1. Use your original private Drive. Keep `MyDrive/OpenAerialAI/adaptation-v1/cache` and the [previous all+full run](ADAPTATION.md) including the 12 private checkpoints and their reports. A looks for one folder containing `summary-all-full.json` in `adaptation-v1/runs`. If multiple exist, enter the folder name as RGB_RUN. B and C need the original cache but do not depend on the earlier trained checkpoints.
2. Review [execution approval](EXECUTION_APPROVAL.md), [data governance](DATA_GOVERNANCE.md), terms for the datasets and model weights, storage and total units. Fill settings only in private copies. Confirm SOURCE_AND_WEIGHT_REVIEW and the exact action. Run both cells in order, granting access to the same private Drive. CPU preparation uses up to 100 minutes. Leave space for multiple GB of data and private checkpoints. Budget roughly 5 GB extra for AB and 10 GB or more for ABC, including scratch space and depending on retained runs.
3. Wait until CPU preparation succeeds and Drive sync finishes. Disconnect CPU. Launch A and B in two **independent** L4 runtimes if your account permits concurrent GPUs. Otherwise run the two notebooks in sequence, in either order. The jobs only read shared inputs and write under different track folders. Use the same RUN_ID across A and B if desired. Do not run preparation while either job is active. Do not run two writers for the same track and ID.
4. Enter live UNITS_PER_HOUR, AVAILABLE_UNITS and APPROVED_UNITS for each runtime. Allow for startup and idle time. Sum both estimates in advance. Default limits are 90 minutes for A, 75 for B, 30 for the pilot and 105 for large C. These are ceilings for work in the second cell, not speed predictions or billing limits. GPU notebooks install dependencies, copy inputs from Drive, and request disconnection on exit. Verify actual sessions and balances, especially after a failure or manual interruption. Keep all unrelated work outside these runtimes.
5. To stage all data up front, select `ABC` with `prepare-ABC` on CPU. This downloads the additional 300M checkpoint and prepares expanded data but never starts a GPU. A or B can also be prepared individually. The verified EuroSAT_MS archive is retained to avoid a second public download. After preparing C, run its pilot first. Review pilot.json before allocating B200. The L4 projection is for L4 training only. It cannot predict B200 throughput. The large run requires the matching pilot and a separate explicit launch. No automatic promotion.
6. Reserve the entire B200 window for the final job. The 105-minute cap leaves 15 minutes of a two-hour allocation for connection, teardown and delays. Reduce MINUTES if any allocation has already been used. Drive mounting and shutdown can exceed a software timer. Monitor provider usage. A partial run can save a best checkpoint without final metrics. Never report that as a finished trial.

## What each track tests

### A · RGB robustness and routing

- Reconstruct and verify all twelve earlier classifiers, including original base digests, labels, splits and saved tuned state. Replay the 900-example benchmark, the 200-example additional geographic holdout and UC Merced Forest/River (200 images, ten possible predictions).
- Select each expert by validation NLL. Evaluate all seven nonempty combinations. Pick the order after DINOv2 and both thresholds on the 340-example policy partition. Maximize correct predictions then minimize calls. Only uncertain examples reach later stages. Measure the primary, DINOv2 partial, fixed pair, triple and cascade with one warm-up and five rotated repeats. Record exact paired differences versus DINOv2 partial.
- The optional sweep uses DINOv2 for 12 epochs and TerraMind for 24, ranks 4, 8, 16, 32, alpha = 2 × rank and seeds 20261222–20261224. That is 24 additional fits. For checkpoint evaluation only, set SWEEP = False and approve `A-replay`. Treat sweep results as exploratory and compare variation across seeds.

### B · Native spectral family

Train six variants on the matched 2,500 training scenes. The three family members are TerraMind-tiny S2L1C and Prithvi-EO-2.0-tiny-TL with frozen and LoRA trials each, plus a 13-band CNN. A visible-only CNN is the matched control. Use validation NLL to select transformer variants and calibration NLL to select temperatures. Report individual and combined scores. The CNN arm uses training-only normalization. No coordinates or acquisition timestamps are supplied. These are Sentinel-2 transfers, not an assertion that EuroSAT is radiometrically identical to HLS.

The [EuroSAT archive](https://zenodo.org/records/7711810) is paired by original scene stem. Source channel order follows [TorchGeo EuroSAT](https://github.com/torchgeo/torchgeo/blob/main/torchgeo/datasets/eurosat.py). B8A moves before B09 for [TerraMind](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-tiny). [Prithvi tiny](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL) and [Prithvi 300M](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M) receive B02, B03, B04, B8A, B11 and B12. Revisions and digests are pinned in tracks/prepare.py. CPU preparation checks real encoder outputs and gradient flow before GPU use.

### C · Larger paired fusion

Expand to at least 15,000 distinct training-region scenes, retaining the original validation, calibration and test partitions. This uses more EuroSAT scenes, not a new external dataset. Combine the last two DINOv2-Small blocks with the last six Prithvi 300M blocks, with a fused head and two auxiliary heads. Both backbones start from their original pretrained weights. Comparing the auxiliary heads with the joint head is a within-model ablation, not independent single-model training. Batch 32, BF16, up to eight epochs. The pilot exercises 12 optimizer steps on L4 and discards them. The B200 job starts fresh, checks both branches and picks the minimum validation loss. Inspect completed_epochs because it can finish early to reserve evaluation time.

## Outputs and limitations

Under `MyDrive/OpenAerialAI/adaptation-v1/tracks-v1/`, CPU writes `data/`. Each accelerator job writes `<A|B|C>/<RUN_ID>/`. Collect `summary.json` per track and `C/<RUN_ID>/pilot.json` separately. Do not publish caches, filled notebooks or model weights. A and B reuse matching completed trial files. Interrupted fits restart from original weights. Use a fresh ID for a changed experiment or a new C trial. Preserve partial results for diagnosis.

Fresh means 20 more unique decoded RGB tiles per class outside the five current splits, sampled from the same published test region. It does not exclude every historical experiment or verify a geographic buffer. UC Merced is a limited two-label transfer test. Never tune thresholds using either holdout. Record the hardware, run ID, elapsed time, actual balance change and any failed stages in the eventual write-up. Regenerate notebooks with `python tools/build_tracks.py` and `python tools/build_adaptation.py` after source edits.
