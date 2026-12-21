# Sensors02 on two Kaggle T4s

## Start

1. Import [the notebook](../notebooks/kaggle_sensors02.ipynb) into a private Kaggle notebook. Select **GPU T4 x2**. No new CPU preparation is needed for the measured [Sensors01](KAGGLE_RESULTS_SENSORS01.md) run.
2. Attach the two original private notebook outputs as inputs. The CPU output must contain `sensors-v1/data/ready.json` and its tensors. The GPU output must contain `sensors-kaggle/identity.json`, both worker directories, their nine `fit.json` files and all nine `best.safetensors`. Attach each only once. Public metrics alone cannot restore models. The launcher checks input identity and all parent weight hashes against the measured run.
3. Review the [dataset terms](SENSORS.md) and model terms. Enable Internet for the first run with `PRETRAINED_SAR=True` to download about 94 MB. Set it to `False` to train only the nine original experts offline. Keep this choice fixed for resume. Set `REVIEWED=True`, leave `RESUME_FROM_PRIVATE_OUTPUT=False` and choose `MINUTES` from 5 to 360 (default 90). Run all. The time cap applies to training. Setup, saving and final reporting can add time.
4. Keep the output under `/kaggle/working/sensors02-kaggle` private. Each T4 has a different set of fits. See `lane0.json` and `lane1.json` for progress. A completed run creates `summary.json` and `weights.json`.

## Stop and resume

Interrupt once and wait for both workers to finish saving. Save the current files as a private output before closing the session. Do not rerun from scratch when saving. In the same live session, rerun the notebook to reuse local files. In a fresh session attach both original outputs **and** the latest trusted Sensors02 output, set `RESUME_FROM_PRIVATE_OUTPUT=True`, and use matching code, PyTorch and transfer settings. The previous output is copied to writable storage. Only load your own checkpoints.

Completed fits are checked and skipped. Checkpoints include optimizer, sample order, next batch, random states and best parameters. They are refreshed every epoch, approximately every 120 seconds between updates and on a controlled training pause. A forced shutdown without persisted files may lose progress. Feature extraction or incomplete evaluation can repeat.

## Protocol

- Each of the nine experts starts at its own validation-best epoch (10, 11 or 12). Sensors01 retained parameters only. Sensors02 starts a new AdamW optimizer at 0.0003, trains up to epoch 40 **total** and stops after six epochs without lower validation loss. The imported state remains eligible, so a continuation can keep the old weights. Changes on the test set can have either sign.
- Thermal uses capped square-root negative-to-positive ratios from training targets and a log-odds offset inside weighted binary cross entropy. The unweighted validation loss selects checkpoints. AP per label follows the original order Person, Car, Bicycle, OtherVehicle.
- The optional SAR comparison uses [TorchGeo's Sentinel-1 ResNet-50 MoCo](https://huggingface.co/torchgeo/resnet50_sentinel1_all_moco) from [SSL4EO-S12](https://github.com/zhu-xlab/SSL4EO-S12), CC BY 4.0 according to the model card. The pinned backbone is frozen. A new 10-class linear head uses L2-normalized features of the same standardized two-channel 64×64 inputs and AdamW at 0.001. This is an internal transfer baseline. Keep `moco.pth` alongside the fitted head.
- The simulated router searches orders of up to three experts and confidence thresholds on half the validation rows. It averages predictions for uncertain examples. Thermal confidence uses the least certain binary label. The other half must show lower loss than the search-selected single, otherwise the router uses that single. Validation was also used for early stopping. Test labels never select the policy.
- Each task's `summary.json` entry includes the expert scores, best validation single, simulated router policy and calls, original winner scores and deltas against that winner. Deltas are fractions. Multiply by 100 for percentage points. The Crop report also contains accuracy on unseen sequences. No localization or end-to-end routing latency is measured.
- Keep the whole output. Each directory contains `best.safetensors`, `fit.json`, `resume.pt`, `pred.safetensors` and `result.json`. The new output never overwrites Sensors01. Regenerate with `python tools/build_kaggle_sensors02.py`.
