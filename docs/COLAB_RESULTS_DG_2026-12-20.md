# Measured Colab Results — D through G (`dg01`, 2026-12-20)

Full execution of `dg_prepare.ipynb` (CPU High-RAM) followed by `dg_queue.ipynb` (`D → E → F-eurosat → F-ms → F-ucmerced → G-resisc45`) on a single Google Colab `NVIDIA L4` (`RUN_ID="dg01"`, commit `658ac48`).

- **Bootstrap fix verified:** Both notebooks succeeded cleanly on Colab Python 3.13 using `uv venv --system-site-packages --seed` (without `ensurepip`).
- **Prepare (`dg_prepare.ipynb`, CPU High-RAM):** `10.76` min, `519.18` → `519.14` CU (`0.04` CU observed).
- **Queue (`dg_queue.ipynb`, `NVIDIA L4 High-RAM`):** `~73` min (`Executing 1h 12m 51s` immediately before completion checkmark), `519.12` → `515.63` CU (**`3.49` CU observed** at `~2.73 CU/hr`).
- **Cleanup:** Drive flushed/unmounted and runtime automatically unassigned (`0 active sessions`).
- **Full artifacts in Google Drive:** `MyDrive/OpenAerialAI/adaptation-v1/dg-v1/runs/dg01/` (task-level `summary.json`, `progress.json`, `identity.json`).

---

## 1. Stage D — `TerraMind-1.0-base` tuning (geographic subset, 5 seeds)

- **Selected by validation NLL:** **`partial`** (fine-tuning final two blocks at `1e-5`).
- **Policy accuracy:** **`0.9829 ± 0.0013`**
- **Test accuracy (`900`):** **`0.9591 ± 0.0009`** (`0.9578`–`0.9600`)
- **Fresh accuracy (`200`):** **`0.9700 ± 0.0000`**

---

## 2. Stage E — `TerraMind-1.0-base` + `DINOv2-Small LoRA r=16` (5 matched seeds)

| Method | Test Acc (`900`) | Test Range | Fresh Acc (`200`) |
|---|---:|---:|---:|
| `spectral` (`TerraMind Base partial`) | `0.9591 ± 0.0009` | `0.9578–0.9600` | `0.9700` |
| `rgb` (`DINOv2 r=16`) | `0.9247 ± 0.0100` | `0.9089–0.9344` | `0.9310` |
| **`pair` (equal avg)** | **`0.9631`** | — | **`0.9720`** |
| `weighted` (policy) | `0.9598 ± 0.0009` | `0.9589–0.9611` | `0.9700` |
| **`conditional` (conditional RGB)** | **`0.9636 ± 0.0045`** | `0.9589–0.9700` | `0.9690` |
| `linear` head | `0.9522 ± 0.0067` | `0.9456–0.9633` | `0.9600` |
| `mlp` head | `0.9533 ± 0.0086` | `0.9444–0.9667` | `0.9600` |

- `E/summary.json` contains `70` `vs_terra_base` paired comparison entries (`candidate_only`, `reference_only`, `delta_pp`, `exact_p`).

---

## 3. Stage F — Public Benchmarks (3 seeds each)

### `F-eurosat` (Public EuroSAT RGB, `16,200 / 5,400 / 5,400`)

| Config | Test Acc Mean ± SD | Range |
|---|---:|---:|
| `dino-frozen` | `0.9391 ± 0.0007` | `0.9383–0.9398` |
| **`dino-lora16`** | **`0.9805 ± 0.0009`** | `0.9796–0.9815` |

### `F-ms` (Public EuroSAT 13-band MS, same ordered splits)

| Config | Test Acc Mean ± SD | Range |
|---|---:|---:|
| **`terra-base-lora8`** | **`0.9898 ± 0.0011`** | `0.9885–0.9906` |

### `F-ucmerced` (UC Merced 21 classes, `1,260 / 420 / 420`)

| Config | Test Acc Mean ± SD | Range |
|---|---:|---:|
| `dino-frozen` | `0.9103 ± 0.0036` | `0.9071–0.9143` |
| `mobile-frozen` | `0.9278 ± 0.0014` | `0.9262–0.9286` |
| `terra-frozen` | `0.5452 ± 0.0126` | `0.5357–0.5595` |
| **`dino-lora16`** | **`0.9833 ± 0.0024`** | `0.9810–0.9857` |

---

## 4. Stage G — `G-resisc45` (NWPU-RESISC45, 45 classes, `18,900 / 6,300 / 6,300`, 3 seeds)

- All 12 seed runs (`dino-frozen`, `mobile-frozen`, `terra-frozen`, `dino-lora16` × seeds `20261232`–`20261234`) completed before `dg_queue.ipynb` exited cleanly and automatically unassigned at `18:11 UTC`.
- **Aggregate metrics pending readback:** The final Terminal query for `G-resisc45/summary.json` (plus `macro_f1_supported` / `nll` for `F-*`) was interrupted by automatic `runtime.unassign()`. Read them directly from `MyDrive/OpenAerialAI/adaptation-v1/dg-v1/runs/dg01/G-resisc45/summary.json` (no GPU re-run needed).

---

## Key Takeaways

1. **`TerraMind-1.0-base` `partial` (`0.9591` test / `0.9700` fresh) sets a new single-model spatial holdout record**, beating the previous `screen` `LoRA` (`0.9489` / `0.965`) with tiny variance (`sd = 0.0009`).
2. **Adding `DINOv2-Small LoRA r=16` on top of `TerraMind Base` still helps:** `conditional` reaches **`0.9636` test** (up to `0.9700`), and `pair` reaches **`0.9631` test / `0.9720` fresh**.
3. **13-band MS vs RGB on matched public EuroSAT splits:** `TerraMind-base LoRA r=8` hits **`0.9898`** vs `DINOv2 LoRA r=16` RGB **`0.9805`** (`+0.93 pp` at near-ceiling accuracy; encoder and input bands both differ).
4. **High-resolution aerial RGB transfer (`UC Merced`):** `DINOv2 LoRA r=16` jumps from `0.9103` (frozen) to **`0.9833`**, whereas `TerraMind-tiny` frozen drops to `0.5452` (as expected for a Sentinel-2 foundation model without aerial adaptation).
5. **Measured GPU efficiency:** `dg01` consumed only **`~1.0 GB` VRAM** during `G-resisc45` and **`3.49` CU** total across ~73 minutes on L4 (`515.63` CU remaining).
