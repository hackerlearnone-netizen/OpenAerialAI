# H through L on one L4 or A100

These are new experiments. The previous [dg01 measurements](COLAB_RESULTS_DG_2026-12-20.md)
are separate. Use private notebooks on the original Drive. Keep `cache/dino`,
`dg-v1/data` and `studies-v2/weights/TerraMind_v1_base.pt` under
`MyDrive/OpenAerialAI/adaptation-v1`. Allow at least 15 GB of free Drive storage
and 35 GB of local CPU scratch space. New downloads total approximately 20 GB
before retries. The largest is a 9.1 GB GEO-Bench-2 archive.

## Run

1. Open [hl_prepare on CPU High-RAM](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/hl_prepare.ipynb).
   Review sources and terms below. Set `SOURCE_AND_WEIGHT_REVIEW=True` and
   `APPROVED_ACTION="prepare-H-L"`. Run both code cells in order. Wait for
   `Ready for H through L` and Drive sync. Preparation checks the dg-v1 tensors,
   verifies hashes and tests new encoders on CPU. A restart verifies and reuses
   published weights and completed dataset manifests. Unfinished downloads restart.
2. Open [hl_queue on L4 or A100](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/hl_queue.ipynb)
   in a fresh session. Set `RUN_ID="hl01"`, `APPROVED_ACTION="H-L"`,
   `SOURCE_AND_WEIGHT_REVIEW=True` and fill in live `UNITS_PER_HOUR`,
   `AVAILABLE_UNITS` and `APPROVED_UNITS`. The allowance must cover the rate
   times `MINUTES / 60` and fit the balance. The notebook detects the allocated
   GPU. Set the current rate for that GPU every time. The default and maximum
   are 90 minutes per session, including setup and reserving the last minute
   for checkpointing. At 2.73 CU/hour this requires at least 4.095 CU.
   This is an example allowance. Drive cleanup may extend past the cap. Runtime
   and actual charges have not been measured. Run both cells once.
3. After the final summary, check the session manager. The notebook requests
   automatic GPU disconnection even on execution errors. A disconnect can
   interrupt Drive sync. No automatic paid reconnect is attempted.

## Pause and switch GPUs

Press the running cell's Stop button **once**. Wait for the pause message,
Drive synchronization and automatic disconnection before changing runtimes.
Do not delete the runtime while it is saving. The time limit also requests
a pause. Open the same notebook again on either GPU with the same RUN_ID,
prepared Drive, notebook revision and PyTorch release. CUDA build suffixes can
differ. Update the three budget fields. Each launch gets a fresh time allowance.
There is no need to repeat CPU preparation if the H–L cache is ready.

The queue runs H, I, J, K-aid, K-benv2, L-land and L-burn in order.
Completed task summaries and finished H/I fits from the original a9ad58b
notebook are reusable. That version did not save incomplete optimizer steps.
New training loops save trainable weights, optimizer, shuffle order, next
batch, best validation state and random generators on controlled pause and
roughly every three minutes during training. A forced runtime loss can only
recover the last checkpoint that reached Drive. Frozen feature extraction,
unfinished evaluation and timing runs may repeat. GPU changes can cause small
numerical differences. Check `sessions.json` and the completing device in each
new task summary when interpreting timings. Use a new ID after configuration
or input changes.
Avoid simultaneous writers. Read `hl-v1/runs/hl01/progress.json` for completed
tasks and `hl-v1/runs/hl01/summary.json` for the combined results. Keep weights
and raw masks private. Each task folder has a summary. Elapsed seconds refer to
the completing attempt only.

## Protocol

| Stage | Input and analysis |
|---|---|
| H | Matched public EuroSAT multispectral splits from F. Six epochs per recipe. Compare TerraMind Base LoRA rank 8 and tuning the last 2, 4 or 6 blocks. Test rotations and flips on the last-two recipe at 112 and 224 pixels. Rank by validation NLL and repeat the winner with two additional seeds. Report accuracy, macro F1, confusion matrix, NLL and ten-bin calibration error. |
| I | RESISC-45. One seed, six epochs per candidate. LoRA rank 16 on DINOv2 Small, Base and Large, partial tuning of Base and frozen visual features with trained heads for RemoteCLIP and GeoRSCLIP ViT-B/32. This is a screening run. |
| J | Rank the primary by validation NLL. Greedily add two complementary configurations by validation NLL of their average. Choose confidence thresholds by validation accuracy, breaking ties by calls and NLL. Compare one, conditional and always-three inference on test. Report counts, median synchronized time after warm-up, memory with the three models resident and estimated CU per 1,000 tiles excluding loading. |
| K-aid | Test the fixed RESISC classifier and router on AID before fitting on AID. Evaluate 20 mapped classes with all 45 outputs, six proxy unknown classes for AUROC and exclude four ambiguous classes. Mapping is a research assumption. Separately fit a 30-class linear head on the frozen winning encoder using AID train/val/test 6,000/2,000/2,000. |
| K-benv2 | GEO-Bench-2 BigEarthNet v2 subset, 20,000/4,000/4,000. Frozen DINOv2 Small on Sentinel-2 RGB derived from bands 4/3/2 with clipping at 3,000. Train a 19-label head by binary cross entropy. Report macro AP over supported classes, micro and macro F1 at 0.5, and descriptive micro F1 for country and season groups with 20 or more test samples. |
| L-land | LandCover.ai 100-tile pilot, 70/15/15, five pixel labels including background. |
| L-burn | GEO-Bench-2 Burn Scars, 524/160/120, six input bands. Ignore missing mask pixels. |

L trains separate compact U-Nets from scratch at 224 pixels with paired rotations
and flips, nearest-neighbor mask resizing and cross entropy plus Dice loss.
Select by validation mean IoU. Each task saves weights, a sample prediction
PNG containing numeric class IDs, class IoU, mean IoU, Dice, pixel accuracy
and predicted pixel fractions. Fractions are over valid pixels in the test set.
These experiments perform semantic segmentation. There are no vehicle labels,
object boxes, GPS localization, paired change maps or operational alerting.

Two GEO-Bench-2 datasets are used with custom protocols. These are not official
leaderboard submissions. The existing EuroSAT and RESISC tests have previously
informed development. AID transfer cannot rule out overlap with public model
pretraining. Compare only matched protocols and confirm winners on independent data.

## Sources and attribution

- [TerraMind Base](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base),
  [DINOv2 Base](https://huggingface.co/facebook/dinov2-base),
  [DINOv2 Large](https://huggingface.co/facebook/dinov2-large),
  [RemoteCLIP](https://huggingface.co/chendelong/RemoteCLIP) and
  [GeoRSCLIP](https://huggingface.co/Zilun/GeoRSCLIP).
- [AID](https://huggingface.co/datasets/isaaccorley/aid),
  [LandCover.ai sample](https://huggingface.co/datasets/isaaccorley/landcoverai)
  and [prior data terms](DG.md).
- [GEO-Bench-2](https://github.com/The-AI-Alliance/GEO-Bench-2),
  [Burn Scars data and attribution](https://huggingface.co/datasets/aialliance/burn_scars)
  and [BigEarthNet v2 data and attribution](https://huggingface.co/datasets/aialliance/benv2).
  Cite [Clasen et al., reBEN](https://arxiv.org/abs/2407.03653) and
  [BigEarthNet](https://bigearth.net/) when reporting results.
  Review each source's license before use or redistribution.

Regenerate with `python tools/build_hl.py`. Run `python -m pytest tests/test_hl.py`
with src on the Python path. The source archive includes earlier D-G helpers
and experiments/hl. Colab uses uv with the runtime Python and a fallback that
avoids ensurepip. Model and dataset downloads occur during CPU preparation.
The GPU environment still installs dependencies.
