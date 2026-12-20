# D through G on one L4

Use two private Colab sessions in sequence. Run the settings and execution cells
in order. The notebooks contain the source snapshot. No GitHub credentials or
B200 runtime are needed. This is an experiment plan, with results pending.

## 1. Stage on CPU

Open [dg_prepare in Colab](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/dg_prepare.ipynb).
Use CPU, preferably High-RAM. Allow at least 10 GB of free Drive space.
Keep the same Drive as [the V2 runs](COLAB_RESULTS_STUDIES_V2_2026-12-20.md).
Under `MyDrive/OpenAerialAI/adaptation-v1/` the notebooks expect `cache/`,
`tracks-v1/data/` from B and `studies-v2/weights/TerraMind_v1_base.pt`.

Review the data and model terms below, then set

```python
APPROVED_ACTION = "prepare-D-G"
SOURCE_AND_WEIGHT_REVIEW = True
```

Preparation reuses the public RGB caches when present and checks the saved
EuroSAT_MS archive, downloading it on CPU if missing. It validates the
EuroSAT public filenames and class order, stages multispectral tensors and
decodes the three RESISC partitions. Allow the process to finish and Drive to
sync after `Ready for D through G`. The CPU timeout is three hours.
Both notebooks use the runtime Python with `uv venv --system-site-packages --seed`.
If uv is absent, they use `venv --without-pip` with the system pip. Neither
path needs ensurepip. Look for `Environment ready` before dependency installation.
If an older notebook stopped during setup, reopen both updated notebooks from
GitHub and finish CPU preparation before allocating the L4.
If interrupted, repeat this step. Completed datasets with manifests are verified
and reused. Keep the prepared data unchanged during the L4 run.

## 2. Start one L4 session

Open [dg_queue in Colab](https://colab.research.google.com/github/hackerlearnone-netizen/OpenAerialAI/blob/main/notebooks/dg_queue.ipynb).
Choose L4 and set

```python
RUN_ID = "dg01"
MINUTES = 300
APPROVED_ACTION = "D-G"
SOURCE_AND_WEIGHT_REVIEW = True
```

Fill in `UNITS_PER_HOUR` from the displayed L4 rate, `AVAILABLE_UNITS` from
the current balance and `APPROVED_UNITS` from your budget. The last must cover
rate × minutes / 60 and fit the balance. At the previous 2.73 CU/h rate the
300-minute cap requires 13.65 CU. This is a configurable wall-clock limit
including setup, not a runtime prediction or a billing guarantee. Colab can
disconnect sooner. The notebook requests automatic disconnection after execution.
Check active sessions after exit, particularly after errors.

| Order | Experiment | Repeats and decision rule |
|---|---|---|
| D | TerraMind Base on the existing geographic subset | Five seeds each for ranks 8, 16, 32 at 0.0003, rank 16 at 0.0001 and 0.0006, rank 16 with rotation/reflection, and fine-tuning the final two blocks at 0.00001. Select by mean validation NLL. |
| E | Selected D checkpoints alongside DINOv2 Small LoRA rank 16 | Match five seeds. Compare each expert, equal and policy-weighted averaging, conditional RGB calls, linear and MLP heads. Read `vs_terra_base.candidate_only` as errors fixed and `reference_only` as new errors. |
| F-eurosat | Public EuroSAT RGB, 16,200 / 5,400 / 5,400 | Frozen DINOv2 with a trained head and DINOv2 LoRA rank 16. |
| F-ms | Same ordered partitions and labels with 13 spectral bands | TerraMind Base LoRA rank 8 at 0.0003, fixed before public evaluation. The encoder and the input bands both differ from RGB. |
| F-ucmerced | UC Merced, 1,260 / 420 / 420, 21 classes | Frozen DINOv2, MobileNetV3 and TerraMind Tiny with trained heads, plus DINOv2 LoRA rank 16. |
| G-resisc45 | NWPU-RESISC45, 18,900 / 6,300 / 6,300, 45 classes | Same four aerial configurations, supervised on this collection. No UC Merced adapters are imported. |

All fits use 12 epochs with checkpoint selection by validation NLL. F and G
use three seeds per configuration and original pretrained weights, independent
of D and E. Aerial inputs are resized to 224 × 224. Frozen features are
computed once per encoder and dataset during a session. Report accuracy mean
and sample deviation, per-run macro F1, per-class F1, confusion matrices and
NLL. These are scene classification benchmarks. G measures supervised transfer
to a new dataset, not zero-shot performance. The spatial holdouts have already
informed development. Use those results for diagnostics.

## Results and recovery

Look under `MyDrive/OpenAerialAI/adaptation-v1/dg-v1/runs/dg01/`.
The root `progress.json` lists completed tasks. The root `summary.json`
appears after G. Keep all six task-level `summary.json` files for detailed
analysis. Do not publish private weights or imagery.

On timeout or disconnection, relaunch the L4 notebook with the same RUN_ID,
source, inputs and runtime version. Update the balance and budget for that
session. Completed tasks are skipped. Inside an unfinished task, completed
fits can be restored and scored again. An interrupted fit restarts from epoch
one. No automatic reconnection or new paid session is requested. Avoid concurrent
writers to the same run. Use a new ID for a changed configuration.

## Sources and reproducibility

Review [EuroSAT](https://zenodo.org/records/7711810),
[UC Merced](https://huggingface.co/datasets/torchgeo/ucmerced),
[TerraMind Base](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base)
and the [existing adaptation guide](ADAPTATION.md).
The [timm RESISC45 mirror](https://huggingface.co/datasets/timm/resisc45)
identifies its license as unknown and describes its chosen split. Check your
authorization for the intended use. The loader pins revision
`fe12fc5f1b7606543b0355eda392f1ddc54625c6`, checks file hashes and rejects
repeated image IDs. The public split is one reproducible protocol. Compare
papers only when their partitions and evaluation conditions match.

Regenerate via `python tools/build_dg.py`. With `src` on the Python path run
`python -m pytest tests/test_dg.py`. Local synthetic tests exercise serial
execution, interruptions, training and scoring. Colab throughput and real
data compatibility still require a live run.
