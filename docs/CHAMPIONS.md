# Router V2 and Champions

Use the private Drive that completed [Smart02](COLAB_RESULTS_SMART02_2026-12-21.md) at ab741cc. Keep the original Arena, D–G, H–L, adaptation, studies and tracks caches. The public CSV and JSON reports alone lack per-image probabilities and training data. The launcher reads the original data and creates a separate `champions-v1` directory.

## Run on Colab

1. Open [champions_prepare on CPU](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/champions_prepare.ipynb). Review the [data and weights](ARENA.md), set `SOURCE_AND_WEIGHT_REVIEW=True` and `APPROVED_ACTION="prepare-champions"`. Run all. This checks inputs and encoder weights, matches Smart02 predictions to split labels and stores replay tensors. Wait for **Ready for Router V2 and Champions** and Drive sync. The notebook prints a storage estimate from the trainable parameter counts. Allow room for retained weights, the largest optimizer checkpoint and temporary writes. The 35 GB suggestion is a planning estimate.
2. Open [champions_queue](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/champions_queue.ipynb) on a single L4, A100 or G4. Set `SOURCE_AND_WEIGHT_REVIEW=True`, `APPROVED_ACTION="champions"`, `RUN_ID="champions01"`. Enter the live `UNITS_PER_HOUR`, current `AVAILABLE_UNITS` and `APPROVED_UNITS` covering the selected 5–90 minutes. Run all. The launcher requests disconnection at the end. Check active sessions. Its per-session allowance is independent of the Smart ledger. Colab sessions draw on the same balance.
3. Press Stop once and wait for the checkpoint, Drive sync and disconnect. Reopen the same notebook version with the same ID, data, Drive and PyTorch version, updating the live rate if switching GPUs. One writer per ID. Loading, router search for an incomplete panel and evaluation may repeat. Training saves optimizer, order and RNG about every 180 seconds between updates and on a controlled pause. Forced termination may lose work since the last save. Only load your own trusted checkpoints.

## Protocol

The queue first simulates routing on saved predictions for nine single-label panels. The CPU shortlists up to three distinct architectures per panel from LoRA and full tuning by validation loss. The policy search uses a deterministic half of seed 42 validation samples to rank candidate orders and confidence thresholds. It averages predictions only for examples still below the threshold. A cascade must improve accuracy on the search portion and improve accuracy or break an accuracy tie by lower log loss on the remaining portion. Otherwise the single model stays active. Both portions were already involved in Smart model selection. This check is exploratory. The test scores are reported after policy selection. V1 and V2 use different shortlists, so their difference can reflect both selection and routing.

Champions freezes that policy, repeats the selected experts and single baseline with seeds 137 and 2026, and reports mean and sample deviation including the original seed 42. The three other tasks (BigEarthNet v2, land and burn) repeat one validation-selected specialist each. The result is 24–52 new fits depending on the chosen policies. The original splits, training schedules and automatic batching are reused. These experiments measure sensitivity to seed on known splits. They do not measure geographic generalization on new data or end-to-end routing latency.

## Files on Drive

In `MyDrive/OpenAerialAI/adaptation-v1/champions-v1/runs/champions01/`:

- `router_v2.json` contains the baseline, order, thresholds, V1 accuracy, V2 metrics, calls and corrected or newly introduced errors for seed 42.
- `progress.json`, `sessions.json` and, on child failure, `error.log` track execution. `champions.csv` and `summary.json` contain aggregated results. Check `complete` before reporting three-seed results.
- `weights.json` indexes each new best checkpoint, seed, labels, expert and SHA-256. Keep the per-expert `best.safetensors`, `fit.json` and `result.json` with the original base checkpoints. LoRA files contain the trained parameters including the head. Recreate the same architecture and adapters before restoring. Full tuning stores the trained backbone and head. The earlier Smart02 run discarded its trained weights. Only its measurements and saved predictions are reused.

Regenerate both notebooks with `python tools/build_champions.py`.

[Smart RGB01](SMART_RGB_HE.md) replays the archived EuroSAT decisions and evaluates the six retained Champions01 LoRA checkpoints with frozen routing policies on TorchGeo RGB.
