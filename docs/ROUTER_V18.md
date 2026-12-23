# Router V18 and the post-VisArena audit

[Results and decisions](ROUND_VISARENA_3641_HE.md) | [Next queue](RENEW3641.md)

[Last round](ROUND_ATLAS_V17.md) | [V17 source requirements](SENSORS63_70.md) | [VisArena restrictions](VISDRONE_ARENA.md)

## Sensors71-72 on Colab

1. Keep the original Sensors tree in MyDrive/OpenAerialAI/sensors-next.
   [Prepare on CPU](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors71_72_prepare.ipynb).
   Check inherited source notices and set REVIEWED=True. Leave TASKS=[71,72].
   Preparation checks hashes for the existing V17 fallback run, validation
   partitions, expert files and their dependencies. Wait for Ready and Drive sync.
2. After the VisArena Colab GPU run finishes, open the
   [L4/A100 queue](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/sensors71_72_queue.ipynb).
   Set REVIEWED=True and CU_PER_HOUR from Resources. The shared Sensors
   60 CU estimate includes VisArena and prior sessions. Use one writer.
   Default window 90 minutes. Interrupt once and wait for synchronization.
   Resume unchanged with the same PyTorch version. Each completed search,
   decision and panel is reused. An interrupted half or panel can repeat.
3. Save sensors7172-v1/71-72/runs in full, including router-v18.json,
   decision files, progress.json and summary.json. V18 reuses frozen
   checkpoints. weights.json has no new trained files. Keep original
   weights private. No automatic deployment or model release.

71 uses the saved V17 search and confirmation halves. It tests single
experts and pairs globally or on one side of V16's existing input feature
threshold. Other rows keep V17. A strict overall improvement and no losses
on supported classes or domains are required before ranking by domain,
worst domain and total score with a small pair cost. Only the nominee
can pass confirmation. No runner-up is selected after observing confirmation.
Inspect search_veto and confirmation_veto in the decision files. These are
reused validation partitions and are not independent evidence of transfer.

72 compares the locked policy on all 13 regression panels. Unchanged
contexts explicitly reuse V17 scores. Changed contexts replay both policies
and count better and worse rows. Check those counts even when the mean
improves. For inference use sensors7172.route with V18 data and runs paths,
the same tensor layout, available channels and explicit flood flag as V17.

## Detection retention on CPU

Wait for the relevant VisArena summary and keep all prediction blocks.
No changes to current GPU or preparation notebooks are required.

* [Private Kaggle CPU notebook](../notebooks/kaggle_visarena_audit.ipynb).
  Attach the open CPU output and complete open GPU output. Run all.
  Internet and GPU are unnecessary.
* [Colab CPU notebook](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/visarena_audit.ipynb).
  Use the same Drive as the references queue. Reads the saved reference
  predictions and writes visarena-references/retention.json.
* Each branch produces retention.json. Keep both files separately.
  Keep the two original summaries for tools/compare_visarena.py.
  For local use run `python tools/audit_visarena.py BANK RUNS`.

This diagnostic uses the original two class panels, confidence 0.30,
up to 100 predictions, descending-score matching at IoU 0.50 and ignores
unmatched predictions with at least half their area in a crowd region.
It compares exact small target identities within a frame (area <= 1024
native pixels), lost and gained targets, frames and false positives.
Full versus tiles and parent versus continuation use the same rows.
Use this as a supplement to COCO AP. Keep test labels out of model selection.

Rebuild with tools/build_v18.py and tools/build_visarena_audit.py.
Run `python -m pytest tests/test_v18.py tests/test_v17.py`.
