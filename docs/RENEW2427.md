# Renew24–27 | private dual T4 queue

[Completed results and decisions](ROUND_ATLAS_V17.md) | [Next experiments](ROUTER_V18.md)

[Reported Renew18–19 results](ROUND_1819_5562.md) · [CPU preparation](../notebooks/kaggle_renew2427_prepare.ipynb) · [GPU queue](../notebooks/kaggle_renew2427_queue.ipynb)

Keep both notebooks, attached inputs, saved versions and all outputs private.
Retain [dataset notices](RENEW1217.md). Use only trusted original runs.

1. Attach the four private outputs below to the CPU notebook, disable
   internet and select CPU. Set REVIEWED to True after checking the inputs.
   Run all. CPU verifies assets and weights, indexes training positives and
   collects sharpness quantiles from up to 256 training frames per family.
   Save the full renew2427-data directory with ready.json. A partial CPU
   run can repeat a family.
2. Attach the same four original outputs **and** the CPU output to a private
   dual T4 session. Run the GPU notebook with REVIEWED set to True. No
   Renew20–23, Atlas or Colab files are needed. Both lanes start together.
3. MINUTES defaults to 90. Interrupt once and allow saving. Save the complete
   private renew2427 directory. To continue in a new session attach the latest
   partial GPU output alongside the five inputs, enable RESUME_FROM_PRIVATE_OUTPUT
   and reuse the same code and software versions. Keep one copy of each input.
   Prediction caches resume by chunk. A partial policy search or evaluation may
   repeat. A hard stop can lose work since the last checkpoint.

| Original Kaggle output suffix | Required contents |
|---|---|
| renew-cpu | renew-data |
| renew711-cpu | renew711-data |
| renew1217-t4-x2 | renew1217/person12 and tiny13 |
| renew1819-t4-x2 | renew1819/person18 and tiny19 |

## Per-lane protocol

Each lane evaluates 24 and 25 on its own domain before continuation. Lane 0
then trains 26 on KIOS people. Lane 1 trains 27 on Songdo motorcycles. Scores
are private research measurements. HOLD parents are experimental candidates.

- **24** selects a sharpness threshold on validation. At inference the ratio
  of second to first image differences determines the generation. Constant
  policies are included. Synthetic scale labels are excluded from model inputs.
- **25** reuses those bins and compares old, new and combined detections for
  each class using validation only. Combined boxes undergo class-aware
  suppression at IoU 0.5. Score both policies on identical frames at native,
  half and quarter detail. Compare against both parents. This measures
  accuracy using cached predictions, without a routing latency claim.
- **26 and 27** start from person18 and tiny19 respectively. Mine training
  frames with target misses or unmatched detections, mix positive frames
  with uniform draws and retain full frames alongside focused crops and
  lower-detail examples. Select checkpoints by worst and mean change in
  validation utility. Utility penalizes lost hits, lost clean frames and
  additional false positives. Read test AP50, counts and review flags
  separately. No checkpoint is automatically promoted.

Keep summary.json, weights.json and all ten new weight files including
four epochs and a best checkpoint per lane. Sections 24 and 25 save policies
and predictions. Existing parents remain in their original private outputs.
Rebuild using `python tools/build_v17.py`.
