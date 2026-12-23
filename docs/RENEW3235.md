# Renew32-35 | Private Kaggle queue

[Results and decisions](ROUND_VISARENA_3641_HE.md) | [Next queue](RENEW3641.md)

[Results motivating the study](ROUND_FSP_RENEW28_31_HE.md) | [CPU preparation](../notebooks/kaggle_renew3235_prepare.ipynb) | [Two T4 queue](../notebooks/kaggle_renew3235_queue.ipynb)

## Inputs and order

Run independently of Router V18 and VisArena. Use private notebooks with Internet disabled. Attach exactly one trusted completed output per row to CPU. The directory names in the second column determine input discovery.

| Prior Kaggle job | Required directory |
|---|---|
| renew-cpu | renew-data |
| renew711-cpu | renew711-data |
| vehicle-e2e-cpu | vehicle-e2e-data |
| renew2831-cpu | renew2831-data |
| vehicle-e2e-t4-x2 | vehicle-e2e/air |
| renew2427-t4-x2 | renew2427/person26 |
| renew2831-t4-x2 | renew2831/28 |

1. Review the inputs and terms, set `REVIEWED = True` and run all on CPU. Preparation checks file hashes, video provenance and disjoint vehicle identities, indexes small training boxes and copies the required assets and three parent checkpoints. Save the complete private output containing `renew3235-data/ready.json`.
2. Attach only that output to the GPU notebook for a fresh run. Select T4 x2, review and set `REVIEWED = True`, then run all. GPU 0 runs 32. GPU 1 runs 33, 34 and 35 sequentially. Each lane can finish independently.
3. Both notebooks default to 90 minutes per session. Interrupt once and wait for checkpointing. Rerun unchanged in the same workspace. In a new session attach the original inputs of that stage plus its latest entire partial output and set `RESUME_FROM_PRIVATE_OUTPUT = True`. Keep source, inputs and software versions fixed. An interrupted copy, training interval or evaluation can repeat.
4. Keep the whole private `renew3235/` directory. Check lane0.json and lane1.json for progress. Completion requires summary.json and weights.json. Expect 13 epoch files and three best checkpoints. Task 35 saves association results and policy without training another model. Share only the summary for review.

## Decisions to test

- **32 and 33** continue Renew28 on Songdo and Person26 on KIOS for four epochs each. A training draw has a 35% chance of cropping around one of the five smallest boxes in a frame containing a small target, 30% chance of simulated detail loss and 35% chance of full detail. Compare parent and candidate on identical native, half and quarter detail inputs. Small AP50 uses area below 1,024 pixels on the prepared grid. The validation score takes the worst scale after penalizing overall AP50 losses, extra false alarms and lost hits or clean frames per class. Inspect all changes even if the score improves. These panels cannot establish a VisDrone ranking.
- **34** continues the aerial appearance encoder for five epochs using triplets and hard negatives within a batch. Use disjoint identities and a gallery at least ten frames after each query. Rank validation mAP with a penalty for a Rank-1 decline. This single pNEUMA clip tests aerial retrieval. Cross-camera generalization remains open.
- **35** reuses the cached Pyramid detections at confidence 0.5, appearance weight 0.45 and four hits. Compare original and new embeddings with no joining or offline motion and appearance matching across gaps of up to five or nine frames. Joining only changes track IDs. The last 60 validation frames choose by IDF1 then MOTA. Reject candidates losing matches in any eligible frame, increasing FP, FN or switches, or reducing IDF1. Audit all six policies on 160 test frames and report the locked choice separately. Repeated tests are exploratory. Confirm on independent video before promotion.

Keep all inputs, snapshots, prediction caches and identities private. No automatic deployment or release. Preserve the original credits and terms for [Songdo and KIOS](RETRAIN.md), [pNEUMA Vision](VEHICLE_E2E.md), [Person26](RENEW2427.md) and [Renew28 and cached predictions](RENEW2831.md). No VeRi, HIT-UAV or VisDrone data enter the training batches.

Rebuild both notebooks with `python tools/build_renew3235.py`. The builder verifies the embedded parent archive and adds the new source file.
