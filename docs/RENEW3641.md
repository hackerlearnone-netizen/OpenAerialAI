# Renew36–41 | Private Kaggle transfer and tracking

[Completed results before the fusion fix](ROUND_RENEW3641_HE.md) | [Replay cached Renew39 with the new queue](MOE_V20_24.md). For an unfinished original session use the matching d3d425d notebooks. The revised notebooks have a new source identity and require fresh output folders.

[Previous measurements](ROUND_VISARENA_3641_HE.md) · [Prepare](../notebooks/kaggle_renew3641_prepare.ipynb) · [Run](../notebooks/kaggle_renew3641_queue.ipynb)

## Run order

1. Import the preparation notebook privately on Kaggle with CPU and Internet off. Attach the completed **openaerialai-renew3235-cpu** output containing `renew3235-data/ready.json`. Keep its original directory tree. Review the inherited terms and settings, set `REVIEWED = True` and run all. Save the complete private output with `renew3641-data/ready.json`.
2. Import the queue privately with **T4 x2**, Internet off. Attach **both CPU outputs** from step 1, exactly once each. Set `REVIEWED = True` after review and run all. GPU 0 runs 37 then Songdo 39–40. GPU 1 runs 38 then KIOS 39–40 and the cached video experiment 41. No dependency on V18, GPU output of Renew32–35, VisDrone, or external reference weights.
3. Both stages default to 90 minutes per session (5–360). Interrupt once and wait for saving. Keep all output files. Rerun unchanged in the same workspace. On a new session attach the same inputs **plus the latest private partial output of that stage** and set `RESUME_FROM_PRIVATE_OUTPUT = True`. Use identical code, software versions and inputs. Resume requires a saved identity file. Restart normally if interrupted before initialization. Only load trusted private outputs.
4. Check `renew3641/lane0.json` and `lane1.json`. Preserve the complete private directory including resume files, prediction chunks, policy files and tracks. A training checkpoint retains optimizer, model, permutation and RNG state. An interrupted validation, test, copy or scoring pass may repeat. A hard disconnect can lose updates since the last checkpoint.
5. Completion requires `summary.json` and `weights.json`. Expect four epoch files and one validation winner for each of 37 and 38, ten weight files in total. Other stages reuse frozen models or cached predictions. Keep the summary private for analysis as it contains frame indices. No automatic promotion.

## Research questions

| Stage | Method and control |
|---|---|
| 36 | Verify the original CPU hashes, dimensions, label ranges and box bounds in all six splits. Send known boxes through the VisArena projection code for full frames and all four views including an odd-size grid. Fail above 0.01 pixel error. This does not validate detector calibration or external annotations. |
| 37 | Train a TorchVision Faster R-CNN with new proposal and ROI heads on Songdo cars, initialized from the private Renew28 FCOS backbone. Evaluate transfer to KIOS without using KIOS validation for selection. |
| 38 | Same architecture, seed, number of updates and initial backbone. Sample approximately equal amounts of Songdo and KIOS with replacement. Only cars share labels. Compare with 37 on each domain. KIOS is now in-domain. Differences include the effect of sampling and validation coverage. |
| 39 | Use Renew28 and Person26 on full frames and four overlapping crops at native, half and quarter simulated detail. Cache predictions per eight images. Remove cut-edge tile proposals and retain only small tile candidates. |
| 40 | Score the 39 caches. Compare full frame, two additive tile gates, stricter score filtering and a combined policy. Keep full-frame boxes first in additive modes. Choose on validation across all scales. Reject AP50 or small AP50 loss, fewer TP, more FP or lost hit or clean frames per class. Inspect test regressions and instance turnover before use. |
| 41 | Compare Renew35 old-9 with 7- and 12-observation appearance histories and gaps up to 16 frames on fixed pNEUMA detections. Select on the last 60 validation frames with unchanged TP, FP, FN and no worse switches or IDF1. Audit on 160 test frames. This is offline stitching within one clip. |

For 37–38 the validation objective maximizes worst AP50 across training domains and full and half detail. Test also includes quarter detail. Small AP50 uses area below 1,024 pixels on the prepared grid. Source tests are exploratory. Rerun a separate matched external benchmark before drawing conclusions about VisDrone.

## Provenance

Retain [Songdo and KIOS credits](RETRAIN.md), [pNEUMA Vision notices](VEHICLE_E2E.md), [private bank lineage](RENEW3235.md) and [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) and [TorchVision](https://github.com/pytorch/vision/blob/main/LICENSE) BSD notices. No third-party pretrained detector is fetched. Preserve existing restrictions and keep all checkpoints private.

Build with `python tools/build_renew3641.py` and test with `python -m pytest tests/test_renew3641.py`. The notebooks embed the verified Renew32–35 code archive, the new experiment and VisArena geometry functions.
