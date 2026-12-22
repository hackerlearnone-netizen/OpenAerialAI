# Maps04 on Colab

Use the same private Drive as [Maps23](COLAB_RESULTS_MAPS23.md). Keep maps-v1/data, maps23-v1/data and maps23-v1/runs/maps23 under MyDrive/OpenAerialAI/adaptation-v1. Both full best.safetensors files, the original backbones, run identity, summary, crop files and split manifests must remain intact. Review the [source terms](MAPS.md) and [licensing notes](THIRD_PARTY_LICENSES.md) before running.

1. Open [CPU preparation](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/maps04_prepare.ipynb). Set SOURCE_AND_WEIGHT_REVIEW to True and APPROVED_ACTION to `prepare-maps04`. Run all. The notebook checks the exported checkpoint hashes, loads full state dictionaries, tests forward passes and selects additional training indices. It uses cached images and crops. Allow 10 GB free for outputs and temporary files. Wait for **Ready for Maps04** and Drive sync. A retry can reuse checks for unchanged files. The land training mask scan can repeat.
2. Open the [automatic queue](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/maps04_queue.ipynb) on one L4 or A100. Set SOURCE_AND_WEIGHT_REVIEW to True, APPROVED_ACTION to `maps04` and keep RUN_ID `maps04`. Fill UNITS_PER_HOUR, AVAILABLE_UNITS and APPROVED_UNITS from the current session and your allowance. MINUTES defaults to 90 and accepts 5 to 90 per session, including setup. The launcher reserves up to four minutes for saving, requests disconnection and uses its own session allowance. Check active sessions afterward.
3. Stop once and wait for the checkpoint and Drive sync. Reopen the same queue and ID with the same Torch release and inputs. Switching L4 and A100 is supported. Update the live rate and run only one writer at a time. Active training saves trainable weights, optimizer, sample order, offset, best parameters and RNG state roughly every three minutes between updates and on controlled pauses. Loading, incomplete batches, validation or testing may repeat. Forced shutdown can lose unsaved work. Automatic microbatch changes can affect numerical results.
4. Keep the complete `maps04-v1/runs/maps04/` tree. Each stage writes a full state dictionary and validation metrics for every completed epoch, best.safetensors, fit.json and summary.json. Use best.safetensors for inference. An intermediate resume.pt can be older than the finished model. Completed stages are checked and skipped. Wait for weights.json, progress.json marked complete and the top-level summary.json. Only the last file is needed for analysis.

## Study design

Both stages use the measured Maps23 validation winner, fresh AdamW state and half the previous learning rates. The imported checkpoint remains eligible as epoch zero and wins ties. Validation and test use the same unmodified splits and full-frame preprocessing. GPU loading rechecks input digests.

| Order | Training | Selection |
|---|---|---|
| Drone | Four epochs from Maps23 epoch 3. Reuse the 3,236 crops and 3,235 full frames. Repeat up to 647 rows containing trucks and up to 647 other rows with boxes smaller than 1,024 pixels in the detector input. | Validation mAP |
| Land | Six epochs from Maps23 epoch 6. Repeat up to 1,494 road-containing tiles. Add paired transposition to flips and keep the existing extra road loss. | Validation mIoU |

No row receives more than one extra presentation per epoch. Physical batches adapt to the GPU with effective batches of eight detector frames and sixteen land tiles except the final group. Inspect truck AP, bicycle AP and road IoU for tradeoffs. Deltas use fractional units relative to Maps23. Burn Scars remains at its previous best.

Regenerate with `python tools/build_maps04.py`.
