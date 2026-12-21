# OpenAerialAI benchmark protocol

This is a research comparison on public data. No Arena scores have been measured yet. The model registry is finite. A win here applies to a particular split, input, method and candidate set.

## Colab runbook

1. Use a private copy and the same Drive as [D–G](DG.md). The adaptation cache, Track B data and studies-v2 TerraMind Base weights are prerequisites. See [H–L](HL.md) for the additional data and terms. H–L training is unnecessary. The CPU notebook reuses verified files and prepares missing H–L data. Allow 25 GB free as a starting estimate, more if earlier caches are incomplete. Large optimizer checkpoints can occupy several GB. Avoid concurrent writers.
2. Open [Arena preparation](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/arena_prepare.ipynb) on CPU. Review sources and terms, enable SOURCE_AND_WEIGHT_REVIEW, set APPROVED_ACTION to `prepare-arena`, run all and wait for **Ready for Arena** and Drive sync. This checks pinned artifacts and tests each encoder with LoRA on CPU. A failed model blocks preparation so the candidate set cannot silently shrink.
3. Open [Arena queue](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/arena_queue.ipynb) on one L4, A100 or G4. Set APPROVED_ACTION to `arena`, enable review and enter the live units/hour, available balance and approved session allowance covering the selected minutes at that rate. Start with RUN_ID `smart02` and PROFILE `smart`. Choose 45, 60 or up to 90 minutes **per session**, including setup. The session requests automatic disconnect. Check active sessions afterward. To switch to G4 (RTX PRO 6000 Blackwell), wait for Drive sync, reopen the latest queue with the same run ID and PyTorch version, and enter the new live rate. Existing prepared data from the previous release works unchanged.
4. To pause during training press Stop **once** and wait for checkpoint, sync and disconnect. Run the same notebook with the same ID and profile on either GPU to continue. Completed trials are skipped. Training saves state about every 180 seconds between updates and at controlled stops. Interrupted feature extraction, validation or inference can repeat. Forced disconnect can lose work since the last successful save. Full tuning reserves extra time for checkpoint I/O. Only resume trusted private checkpoints. A changed source snapshot, inputs or incompatible Torch version requires a new ID. Keep matched notebook copies for long runs.
5. Continue Smart with the same ID until complete or out of budget. The other profiles share trials with one another in a separate directory and have only per-session limits. Keep previous notebook copies for old experiments.

## GPU diagnostics

The queue streams child stdout and stderr into the cell. On a nonzero exit it repeats the last 40 lines and appends a timestamped entry to the private run's `error.log` before Drive sync. For Smart the path is `MyDrive/OpenAerialAI/adaptation-v1/arena-v1/smart-runs/smart02/error.log` with the default ID. Fixed profiles use `arena-v1/runs/<RUN_ID>/error.log`. A forced VM loss can prevent logging. If you share a traceback, remove private paths and identifiers. The logging update alone requires no new CPU preparation or run ID.

For a Smart run from ad0a10b, aa1bf91 or c9b0f9b, open the current queue with the same ID. The updated launcher accepts the matching preparation and previous identity, preserving completed trials, promotions and the existing budget.

ConvNeXt Tiny uses FP32 for its encoder and classification head, including batch probes, feature extraction, adaptation and evaluation on both GPUs. The previous BF16 probe failed at the depthwise convolution on an L4 with Torch 2.14.1+cu130 and cuDNN 92400. The queue checks two training images in FP32 only and writes `cuda_probe.json`. The other models retain their original autocast policy. New trial results record precision. Compare speed with the precision difference in mind. The cell reports each probe size, train and validation extraction, and head tuning. Missing `batches.json` alone does not identify the failure because frozen feature extraction precedes that file.

## Smart automatic batching

Use a fresh run ID (`smart02` by default) for this protocol. The CPU manifest from c76b55e can be reused. To finish a partially trained fixed-batch Smart run, keep its original notebook. Both versions share the 80 CU ledger.

Smart probes only training samples, without updating weights. For each model, input, method, GPU and software snapshot, it warms up each candidate and chooses the highest median throughput of three synchronized measurements within a 12% memory margin and an allowance for Adam state. Physical batches can grow to 512 for scene inference or 128 for dense inference. Measurements count against the session budget. See `arena-v1/batch-cache/<source>/`, trial `batches.json` and the training and inference batch records in `result.json`. Inference rates describe the chosen operating point, so check GPU and physical batch before comparing speed.

All Smart candidates in the same protocol have the same optimizer schedule. Frozen scene heads use 512 samples per update, adapted scene models use 128, and dense models use 32. The final update of an epoch uses all remaining samples. Smaller physical batches accumulate gradients over the same shuffled indices. Split segmentation updates compute the loss on the full group and replay chunks with its logit gradients to preserve Dice. A CUDA memory error during forward or backward halves the chunk and retries without advancing the optimizer. A stop during accumulation resumes at the first unfinished update. Device changes can introduce floating point differences. Larger effective batches change the number of updates relative to the older fixed profiles. Compare Smart scores within this protocol.

## Smart budget and selection

Run only one Smart session at a time. The parent notebook reserves up to the entire session cost in `arena-v1/smart-budget.json` after mounting Drive and before installing dependencies. All Smart IDs on that Drive share the same estimated 80 CU ceiling. It never resets automatically. A short final session is clipped to the available units. The launcher refuses to proceed with less than 270 seconds left after mounting. On exit it records elapsed time from the start of the cell plus a minute for shutdown, capped at the reservation. A crash can leave the full reservation in place. Keep the ledger intact and wait for Drive sync between sessions.

This is an estimate based on the manually entered hourly rate. Colab controls billing. GPU time before launching, failed mounts, storage sync delays and an unsuccessful disconnect can incur additional charges. Check your actual balance and update the rate every session, especially after switching hardware. Completion within 80 CU is not guaranteed.

Smart prioritizes RESISC-45, spatial RGB, multispectral EuroSAT and AID. RGB starts with DINOv2 S/B/L, GeoRSCLIP, RemoteCLIP, TerraMind Tiny and ConvNeXt Tiny. Other groups retain the compatible spectral or segmentation candidates. Promotion uses minimum validation loss within each panel with ties broken by model ID. The maximum is 172 fits across 12 panels.

| Stage | Selection | Fits |
|---|---|---:|
| Frozen | All shortlisted candidates, seed 42 | 55 |
| Repeat | Top four or fewer, seeds 137 and 2026 | 74 |
| LoRA | Top three by mean frozen loss across three seeds, train at 42 | 31 |
| Full | Best LoRA candidate, train at 42 | 12 |

See `arena-v1/smart-runs/<RUN_ID>/` for `promotions.json`, `progress.json`, `smart.csv` and `smart.json`. The repeat cohort includes the original seed for individual models. Repeat routing uses only the two additional seeds. At the end of each single-label panel, `<panel>-full-42/final_router.json` compares up to three experts after selecting the best seed-42 method per architecture on validation. This additional simulation stays separate from the single-model rankings. Adapted scores use one seed and are exploratory.

## Fixed profiles

| PROFILE | Methods | Seeds | Individual fits from scratch |
|---|---|---|---:|
| screen | Frozen encoder and supervised head | 42 | 121 |
| repeat | Frozen encoder and supervised head | 42, 137, 2026 | 363 |
| lora | Rank 8 and head | same three | 363 |
| full | All parameters | same three | 363 |
| all | All three methods | same three | 1089 |

## Comparable groups

- The 18 RGB candidates are DINOv2 S/B/L, RemoteCLIP and GeoRSCLIP ViT-B/32, TerraMind Tiny RGB, MobileNet, ResNet-50, ConvNeXt Tiny, Swin Tiny, DeiT Small, DINO S/B, MAE Base, supervised ViT S/B and DINOv2 with registers S/B. Inputs use 224 square and model-specific normalization.
- RGB classification covers UC Merced, EuroSAT, the smaller spatial EuroSAT split, RESISC-45 and AID. BigEarthNet v2 uses the GEO-Bench-2 RGB subset and 19 binary targets. See [D–G](DG.md) and [H–L](HL.md) for split definitions. The spatial experiment uses train, validation and test only. It omits the policy, calibration and fresh sets.
- Both EuroSAT splits have separate 112-square multispectral groups for TerraMind Tiny/Base with 13 bands and Prithvi Tiny/300M with six selected bands. The two input groups have independent rankings.
- LandCover.ai uses DINOv2 S/B/L patch features. Burn Scars uses Prithvi Tiny/300M with six HLS channels. Both use a linear pixel head and bilinear upsampling to 224. These are adapted segmentation protocols. They do not evaluate vehicle localization.
- Exact [additional timm identifiers, revisions and SHA-256](../experiments/arena/weights.py), [DINOv2 and CLIP sources](../experiments/hl/data.py), [spectral weights](../src/openaerialai_studies/large.py) and [model adapters](../experiments/arena/models.py) are versioned. For each timm entry consult the card at `https://huggingface.co/timm/<identifier>`. Check each dataset and model license before use or redistribution. A public download does not establish unrestricted rights. No weights or raw data are published with these notebooks.
- DINOv3, SatMAE/++, SpectralGPT, DOFA/+, OlmoEarth and closed APIs are outside this registry. MAE Base here is the general vision model. Adding a candidate requires a verified source, a compatible preprocessing and feature adapter, and protocol validation. Pretraining data and possible overlap with benchmarks are uncontrolled.

## Scoring and interpretation

All models within a panel use identical split tensors, label order, sample permutations, batch sizes, epoch counts and optimizer settings for that method. AdamW trains the head at 0.003. Frozen trials use 12 epochs and batch 128 for scenes. Adaptation uses five epochs and batch 16 with encoder rates 0.0003 for LoRA and 0.00001 for full tuning. Segmentation always uses batch 8. Encoder dropout and running statistics stay fixed. LoRA covers supported attention, MLP and pointwise projections. Parameter counts and computational costs vary. Validation loss selects the epoch. No test data enters fitting or routing decisions.

For single-label tasks OpenAerialAI greedily selects up to three models by validation NLL, then picks confidence thresholds by validation accuracy, calls and NLL. It simulates routing on stored predictions. Compare it to the validation-selected single and inspect wins, losses and calls per image. This system has access to a larger search budget than an individual model. Its calls are simulated and do not measure end-to-end latency. Other tasks report individual models only.

Fixed-profile results live in `MyDrive/OpenAerialAI/adaptation-v1/arena-v1/runs/<RUN_ID>/`. Smart uses the sibling `smart-runs` folder.

- `<profile>.csv` ranks completed panels separately by accuracy, macro AP or mean IoU. `<profile>.json` contains means, sample standard deviations and seeds. Check `progress.json` for completion. A one-seed result is exploratory.
- Each panel has `summary.json`. Per-model results include fit history, test metrics, memory including resident data, timed inference seconds and estimated inference units per 1,000 examples at the entered rate. Compare timing only on matching GPUs and runtime versions. Use Colab billing for actual totals. Sessions and source identity are logged. New runs retain best.safetensors and fit.json for every completed trial. Keep the original base weights for frozen heads and LoRA adapters. Plan for multiple GB per fully tuned backbone across seeds. Earlier Smart02 trials retained predictions but discarded fitted weights.
- Single-label reports include macro F1, confusion, NLL and 15-bin ECE. Multilabel reports include AP and F1. Dense reports include Dice and class IoU. Predictions and checkpoints stay private. For public claims report the exact commit, protocol, inputs, seed count, per-model costs and any earlier exposure to these splits. A local ranking does not confer an official leaderboard position.
