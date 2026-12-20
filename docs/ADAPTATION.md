# Family registry and RGB adaptation | experiment 1

**Completed (2026-12-20).** See [measured results and conclusions](COLAB_RESULTS_ADAPTATION_2026-12-20.md) and [adaptation_2026-12-20_summary.json](../results/adaptation_2026-12-20_summary.json) (`all+full` on NVIDIA L4, `0.28` compute units; DINOv2-anchored cascade reached **`0.9044`** Acc / **`0.9031`** Macro F1 forwarding only `8.9%` to `TerraMind(partial)`). The two self-contained notebooks embed a reviewed snapshot of the Python sources. After editing sources regenerate both with `python tools/build_adaptation.py`. The earlier frozen research notebooks remain separate.

## Recommended schedule

| Step | Runtime | Action | Output |
|---|---|---|---|
| [1. Prepare](../notebooks/adapt_01_prepare_cpu.ipynb) | CPU | `prepare` | Verified data and base weight cache |
| [2. First pass](../notebooks/adapt_02_train_gpu.ipynb) | L4 | `dino` | DINOv2 frozen control, LoRA, last two blocks |
| 3. Extend using notebook 2 | Same GPU type and software | `all` | Remaining experts and conditional comparison |
| 4. Optional full updates using notebook 2 | Same GPU type and software | `all+full` | Three additional full-backbone trials and new routing report |

Use a private Google Drive with adequate space and fresh dedicated runtimes. Both notebooks mount Drive after approval. Review [execution](EXECUTION_APPROVAL.md), [data governance](DATA_GOVERNANCE.md), source, weight and fine-tuning terms, dependencies and storage before setting SOURCE_AND_WEIGHT_REVIEW. Keep inputs, caches, checkpoints and filled notebooks private. Use only your own trusted cache. Do not mount a shared writable directory.

1. Select CPU, set APPROVED_ACTION to `prepare` and run the two cells in order. The notebook fetches only EuroSAT RGB, spatial manifests and three original weight files. It checks file hashes, exact five split identities from [Land Cover Suite 1](../results/landcover_2026-12-20_summary.json), then checks gradients for every backbone and adaptation type using synthetic input. No optimizer step. Wait for cache publication and Drive sync. Disconnect CPU. An existing ready cache is preserved.
2. Start a fresh L4 session in the same account. The GPU notebook reads the prepared cache from `MyDrive/OpenAerialAI/adaptation-v1/cache`. It still installs pinned dependencies in an isolated environment and copies required files from Drive to local storage. It does not fetch datasets or model weights from the public internet. Select GPU matching actual hardware. Options include T4 (FP32), L4, A100 and G4 (RTX PRO 6000 Blackwell), H100 and B200. BF16 is used when hardware supports it. Hardware compatibility and timing need a real run.
3. Choose PLAN (`dino`, `mobile`, `terra`, `duo` for DINOv2 + MobileNet or `all`). Tick INCLUDE_FULL only for full updating in addition to the other methods. Enter the exact plan name in APPROVED_ACTION, appending `+full` when checked. Choose a unique RUN_ID for a new comparison. Use the same RUN_ID to extend a prior plan on matching hardware and runtime. For parallel sessions use separate IDs to avoid concurrent writes. Combined routing needs the participating models under one ID.
4. Enter observed UNITS_PER_HOUR and AVAILABLE_UNITS, a reviewed APPROVED_UNITS estimate covering MINUTES × rate / 60 and overhead, and a runtime limit. These are checks, not a provider billing cap. The 5–105 minute window begins when the second cell starts and includes mounting and installation. B200 is optional. If using a two-hour allocation, allow time for startup, Drive sync and teardown outside the cell. No guarantee all stages fit. DISCONNECT_AFTER defaults to true and requests termination even on execution errors. Never run unrelated work in this session. Check active sessions and balance yourself, particularly if a cell is stopped, validation fails early, or the browser disconnects.
5. Reports are written under `MyDrive/OpenAerialAI/adaptation-v1/runs/<RUN_ID>/<expert>/<method>/`. Each finished trial has a private `best.safetensors` plus aggregate `report.json`. End-of-plan reports are `summary-<plan>[-full].json`. Only finished, identity-matched trials with matching checkpoint digests are reused. An interrupted trial starts over when authorized again. A changed environment requires a fresh ID. There is no unattended retry. Preserve the cache until comparisons are finished.

## Model design

The [registry](../src/openaerialai/adaptation/__init__.py) accepts up to three distinct experts per family. The active satellite RGB group is DINOv2-Small, MobileNetV3-Small and TerraMind-tiny RGB. Aerial RGB, drone RGB, multispectral, hyperspectral, thermal, SAR, LiDAR, panchromatic and temporal groups have no registered models. Unsupported selections fail explicitly. Family selection is explicit, with no sensor guessing. The generic registry supports independent loaders and feature functions. Extending training also requires a reviewed input reader, preprocessing, backbone targets and benchmark for that family.

Ten EuroSAT classes, native 64×64 RGB, 112×112 encoder inputs, 2,500 training, 360 validation, 340 calibration, 340 policy and 900 test examples. The test set has been used by earlier research. Results are exploratory. No external-transfer claim. Compare methods within the same runtime and seed.

| Method | Updated parameters | Epoch cap | Encoder LR |
|---|---|---:|---:|
| frozen | classifier only, cached features | 32 | 0 |
| lora | rank 8, alpha 16, transformer Q/V or combined QKV and MobileNet pointwise block convolutions excluding squeeze-excitation | 12 | 0.0005 |
| partial | final two transformer blocks or MobileNet stages | 12 | 0.00003 |
| full | all backbone parameters participating in the forward pass | 12 | 0.00001 |

All arms start from the original verified weights and matched initial linear heads. AdamW, head LR 0.003, batch 64, gradient clipping 1. Dropout and batch normalization running statistics stay in evaluation mode. Gradients still flow through selected parameters. LoRA uses PyTorch weight parametrizations. Restore the original backbone, construct the matching Classifier then restore the saved trainable tensors. Full checkpoints can contain proprietary third-party parameters. Do not upload them to GitHub.

Select each checkpoint and each expert's adaptation method by validation NLL only. Calibrate on the calibration partition. For duo/all choose the DINOv2 fallback partner and confidence threshold by maximum correct policy predictions, breaking ties by fewer secondary calls. A zero threshold can legitimately choose primary-only. Execute the second expert only on uncertain examples. Compare against DINOv2 and the same fixed pair on the test split. Times include batched resident inference, one warm-up and five rotated repeats. They exclude dataset load and model transfer. Report accuracy, macro F1, NLL, ECE, per-class errors, paired differences and timings. Distinguish training cost from inference savings. Do not select a winner by repeatedly tuning against this test.
