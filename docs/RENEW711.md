# Renew7–11 • Vehicle E2E V3 • Router V12

This private Kaggle queue is independent of Sensors28–36. It does not mount Drive, use a Colab ledger, or upload checkpoints. Keep all notebooks, outputs and datasets private. Use only your own trusted outputs.

## Run order

1. Import [CPU preparation](../notebooks/kaggle_renew711_prepare.ipynb). Use CPU with Internet enabled, no inputs. Review the sources and set `REVIEWED = True`. Run all. This prepares the KIOS parking data in the same format as [Renew](RETRAIN.md). Save the whole output containing `renew711-data/ready.json`.
2. Import the [GPU queue](../notebooks/kaggle_renew711_queue.ipynb). Use two T4s. Internet can be disabled. Attach the seven private outputs below, each once. Preserve their original subfolders. Review the sources and set `REVIEWED = True`. Run all.

| Notebook output | Required contents |
| --- | --- |
| New CPU output | renew711-data |
| [Renew CPU](https://www.kaggle.com/code/yehudarubin/openaerialai-renew-cpu) | renew-data, Songdo |
| [Renew2 CPU](https://www.kaggle.com/code/yehudarubin/openaerialai-renew2-cpu) | renew2-data, registered TUFSeg |
| [Vehicle E2E CPU](https://www.kaggle.com/code/yehudarubin/openaerialai-vehicle-e2e-cpu) | vehicle-e2e-data, D1 video |
| [Renew3–6 GPU](https://www.kaggle.com/code/yehudarubin/openaerialai-renew36-t4-x2) | renew36/dense and renew36/pyramid including validation metadata |
| [Renew2 GPU](https://www.kaggle.com/code/yehudarubin/openaerialai-renew2-t4-x2) | renew2-kaggle/rgb, thermal and fusion |
| [Vehicle E2E GPU](https://www.kaggle.com/code/yehudarubin/openaerialai-vehicle-e2e-t4-x2) | vehicle-e2e/air |

### Pause and recovery

Default time windows are 180 minutes CPU and 90 minutes GPU per invocation. These are cooperative windows, not completion estimates. Interrupt once, wait for saving and save all private files before leaving. Within the same workspace rerun unchanged. In a fresh session attach the same inputs plus the last partial output of this stage and set `RESUME_FROM_PRIVATE_OUTPUT = True`. Keep the code, software versions and inputs fixed. If stopped during initial verification before the workspace exists, repeat with resume disabled.

Completed training is verified and skipped. The optimizer, permutation, RNG and batch position are checkpointed. Individual evaluations and incomplete CPU preparation can repeat. Fusion checkpoints counts every 32 samples. Video predictions are cached per frame. Final scoring and brightness evaluation may repeat. Keep the six earlier inputs as the router references their models by digest.

### Experiments

| Stage | Selection and evaluation |
| --- | --- |
| 7 | Continue Dense for five epochs on Songdo. Focus crops on motorcycles or the smallest objects. Select by equal weighting of macro AP50 and motorcycle AP50. |
| 8 | Initialize a two-class detector from Dense. Preserve its car classifier and initialize a new person classifier. Train on KIOS with person-centered crops and select by macro and person AP50. No Colab checkpoint is needed. |
| 9 | Adapt Pyramid to a shared car class with balanced Songdo and KIOS sampling. Select by harmonic mean of validation car AP50. Report both test domains. Also evaluate Dense on KIOS and the parking specialist on Songdo. The latter inherits Songdo weights. These are transfer diagnostics, not two unseen-domain claims. |
| 10 and Vehicle E2E V3 | Compare Pyramid, Dense and the new small-object expert on D1 validation. Sweep seven confidence thresholds, motion alone or combined with appearance, and a minimum of one, two or four observations per track. Filtering uses the full sequence and is offline. Relative to Pyramid at 0.5 with appearance, accept no additional false positives, no IDF1 loss and at most 0.03 absolute recall loss on validation. Maximize MOTA within the feasible set. Evaluate the locked choice and baseline on the same 160 held-out frames. |
| 11 | Compare original RGB, thermal and early-fusion TUFSeg predictions with equal RGB/thermal probability averaging and a 25/25/50 blend. Select by validation foreground mIoU. This is registered semantic segmentation. It does not provide paired pedestrian detection. |
| Router V12 | Use declared task and available modalities. For Songdo compare fixed selection with automatic brightness routing. Use training median brightness, select by validation AP50 and fall back to the overall winner when a bin lacks 20 frames or any class. Test metrics never choose the winner. |

The first lane runs 7 and 11. The second runs 8 and 9. The final video and routing comparisons run after both lanes finish. Experiments reuse earlier test sets and are exploratory. The system does not infer flight altitude, camera identity or geographic location.

### Outputs and sources

Keep all of `renew711/` including the 15 epoch snapshots, three validation winners, `weights.json`, `router-v12.json`, validation grids and private tracking data. Only `summary.json` is needed to review results. The Python inference entry point is `renew711.policy.route`. Supply the index, a mapping from model key to private best checkpoint path, the context key and a prepared uint8 BCHW batch. Urban inputs use RGB, thermal or RGB followed by thermal. Use the video evaluation entry point for sequence data. Router V12 is independent of the separate multisensor Router V11.

Retain attribution and modification notices from [Renew](RETRAIN.md), [Renew2](RETRAIN2.md), [Vehicle E2E](VEHICLE_E2E.md) and [Renew3–6](FRONTIER.md). Data sources are [Songdo Vision](https://zenodo.org/records/21728430), [KIOS aerial detection](https://zenodo.org/records/21216709), [TUFSeg](https://zenodo.org/records/10814413) and [pNEUMA Vision](https://zenodo.org/records/7426506). The runs reuse the splits described there. No deployment or distribution is approved.

Build with `python tools/build_renew711.py`. Test with `python -m pytest tests/test_renew711.py` in the project environment.
