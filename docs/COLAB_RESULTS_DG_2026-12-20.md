# Measured Colab Results — D through G (`dg01`, 2026-12-20)

Full execution of `dg_prepare.ipynb` (CPU High-RAM) followed by `dg_queue.ipynb` (`D → E → F-eurosat → F-ms → F-ucmerced → G-resisc45`) on a single Google Colab `NVIDIA L4` (`RUN_ID="dg01"`, commit `658ac48`, `torch 2.14.1+cu130`). All aggregate metrics were read back verbatim from Google Drive (`MyDrive/OpenAerialAI/adaptation-v1/dg-v1/runs/dg01/`).

- **Bootstrap fix verified:** Both notebooks succeeded cleanly on Colab Python 3.13 using `uv venv --system-site-packages --seed` (without `ensurepip`).
- **Prepare (`dg_prepare.ipynb`, CPU High-RAM):** `10.76` min, `519.18` → `519.14` CU (`0.04` CU observed).
- **Queue (`dg_queue.ipynb`, `NVIDIA L4 High-RAM`):** `~73` min (`Executing 1h 12m 51s` immediately before completion checkmark), `519.12` → `515.63` CU (**`3.49` CU observed** at `~2.73 CU/hr`).
- **Readback (`CPU`):** `515.63` → `515.60` CU (`0.03` CU).
- **Cleanup:** `0 active sessions` after exit.
- **Root file verified:** `dg01/progress.json` == `dg01/summary.json` (`4,243` bytes).

---

## 1. Stage D — `TerraMind-1.0-base` tuning (geographic subset, 5 seeds each)

Selected by validation NLL: **`partial`** (fine-tuning final two blocks at `1e-5`).

| Config | Trainable | Policy Acc | Policy NLL | Test Acc (`900`) | Test F1 | Test NLL | Test ECE10 | Fresh Acc (`200`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `r16-low` | `597,514` | `0.9582` | `0.1317` | `0.9331 ± 0.0065` | `0.9292` | `0.2328` | `0.0284` | `0.9480` |
| `r8` | `302,602` | `0.9659` | `0.1176` | `0.9369 ± 0.0057` | `0.9346` | `0.2284` | `0.0268` | `0.9540` |
| `r32` | `1,187,338` | `0.9753` | `0.0885` | `0.9384 ± 0.0083` | `0.9370` | `0.2377` | `0.0357` | `0.9530` |
| `r16` | `597,514` | `0.9724` | `0.0926` | `0.9402 ± 0.0046` | `0.9388` | `0.2288` | `0.0253` | `0.9500` |
| `r16-aug` | `597,514` | `0.9753` | `0.0924` | `0.9429 ± 0.0059` | `0.9417` | `0.2187` | `0.0314` | `0.9620` |
| `r16-high` | `597,514` | `0.9812` | `0.0811` | `0.9511 ± 0.0058` | `0.9502` | `0.1903` | `0.0176` | `0.9570` |
| **`partial` (selected)** | **`14,166,538`** | **`0.9829`** | **`0.0563`** | **`0.9591 ± 0.0009`** | **`0.9582`** | **`0.1388`** | **`0.0120`** | **`0.9700 ± 0.0000`** |

---

## 2. Stage E — `TerraMind-1.0-base` (`partial`) + `DINOv2-Small LoRA r=16` (5 matched seeds)

| Method | Test Acc (`900`) | Test F1 | Test NLL | Test ECE10 | Fresh Acc (`200`) | Fresh NLL |
|---|---:|---:|---:|---:|---:|---:|
| `spectral` (`TerraMind Base partial`) | `0.9591 ± 0.0009` | `0.9582` | `0.1388` | `0.0120` | `0.9700` | `0.0744` |
| `rgb` (`DINOv2 r=16`) | `0.9247 ± 0.0100` | `0.9233` | `0.3118` | `0.0400` | `0.9310` | `0.2686` |
| **`pair` (equal avg)** | **`0.9631 ± 0.0038`** | **`0.9623`** | `0.1637` | `0.0412` | **`0.9720`** | `0.1212` |
| `weighted` (policy) | `0.9598 ± 0.0009` | `0.9589` | **`0.1372`** | **`0.0117`** | `0.9700` | `0.0749` |
| **`conditional` (conditional RGB)** | **`0.9636 ± 0.0045`** | **`0.9627`** | `0.1383` | `0.0140` | `0.9690` | **`0.0741`** |
| `linear` head | `0.9522 ± 0.0067` | `0.9514` | `0.1565` | `0.0192` | `0.9600` | `0.1082` |
| `mlp` head | `0.9533 ± 0.0086` | `0.9526` | `0.1572` | `0.0132` | `0.9600` | `0.1123` |

- **`conditional` vs `TerraMind Base` on `test` (`900`):** RGB calls were `[0, 22, 23, 25, 22]` (only `0–2.8%` of tiles!). Paired gains `(candidate_only, reference_only, delta_pp, exact_p)`:
  - seed `20261232`: `(0, 0, 0.00 pp, p=1.0)`
  - seed `20261233`: `(6, 2, +0.44 pp, p=0.289)`
  - seed `20261234`: `(11, 0, +1.22 pp, p=0.00098)`
  - seed `20261235`: `(6, 1, +0.56 pp, p=0.125)`
  - seed `20261236`: `(5, 5, 0.00 pp, p=1.0)`
- Across all 5 seeds, `conditional` fixed **`28` errors** and introduced only **`8` new errors** (`+0.44 pp` mean gain) while calling the RGB expert on `<3%` of tiles!

---

## 3. Stage F — Public Benchmarks (3 seeds each)

### `F-eurosat` (Public EuroSAT RGB, `16,200 / 5,400 / 5,400`)

| Config | Trainable | Test Acc Mean ± SD | Range | Test NLL |
|---|---:|---:|---:|---:|
| `dino-frozen` | `3,850` | `0.9391 ± 0.0007` | `0.9383–0.9398` | `0.2207 ± 0.0003` |
| **`dino-lora16`** | **`298,762`** | **`0.9805 ± 0.0009`** | `0.9796–0.9815` | **`0.0820 ± 0.0063`** |

### `F-ms` (Public EuroSAT 13-band MS, same ordered splits)

| Config | Trainable | Test Acc Mean ± SD | Range | Test NLL |
|---|---:|---:|---:|---:|
| **`terra-base-lora8`** | **`302,602`** | **`0.9898 ± 0.0011`** | `0.9885–0.9906` | **`0.0425 ± 0.0066`** |

### `F-ucmerced` (UC Merced 21 classes, `1,260 / 420 / 420`)

| Config | Trainable | Test Acc Mean ± SD | Range | Test NLL |
|---|---:|---:|---:|---:|
| `terra-frozen` | `4,053` | `0.5452 ± 0.0126` | `0.5357–0.5595` | `2.4600 ± 0.0032` |
| `dino-frozen` | `8,085` | `0.9103 ± 0.0036` | `0.9071–0.9143` | `0.9558 ± 0.0025` |
| `mobile-frozen` | `21,525` | `0.9278 ± 0.0014` | `0.9262–0.9286` | `0.6916 ± 0.0010` |
| **`dino-lora16`** | **`302,997`** | **`0.9833 ± 0.0024`** | `0.9810–0.9857` | **`0.1165 ± 0.0065`** |

---

## 4. Stage G — `G-resisc45` (NWPU-RESISC45, 45 classes, `18,900 / 6,300 / 6,300`, 3 seeds)

| Config | Trainable | Test Acc Mean ± SD | Range | Test NLL |
|---|---:|---:|---:|---:|
| `terra-frozen` | `8,685` | `0.5421 ± 0.0030` | `0.5390–0.5451` | `1.8088 ± 0.0009` |
| `mobile-frozen` | `46,125` | `0.8403 ± 0.0020` | `0.8389–0.8425` | `0.5558 ± 0.0007` |
| `dino-frozen` | `17,325` | `0.8435 ± 0.0015` | `0.8419–0.8448` | `0.5750 ± 0.0015` |
| **`dino-lora16`** | **`312,237`** | **`0.9353 ± 0.0037`** | `0.9311–0.9376` | **`0.2345 ± 0.0230`** |

---

## Key Takeaways

1. **`TerraMind-1.0-base` `partial` (`0.9591 ± 0.0009` test / `0.9700 ± 0.0000` fresh / `0.1388` NLL)** is the clear winner of `D`, outperforming every LoRA configuration (`r8`, `r16`, `r32`, `r16-low`, `r16-aug`, `r16-high`) with remarkably tight seed variance.
2. **Conditional RGB routing (`E`) is the best efficiency/accuracy trade-off:** `conditional` reaches **`0.9636` test** (28 errors fixed vs 8 new across 5 seeds) while calling `DINOv2-Small` on only **`0–2.8%`** of test tiles (`0–25 / 900`). Equal-average `pair` reaches **`0.9631` test / `0.9720` fresh** at the cost of calling both models on 100% of tiles (and higher NLL `0.1637` vs `0.1383`).
3. **13-band MS vs RGB on matched public EuroSAT splits (`F`):** `TerraMind-base LoRA r=8` achieves **`0.9898`** (`0.0425` NLL) vs `DINOv2 LoRA r=16` RGB **`0.9805`** (`0.0820` NLL) — halving NLL and cutting the remaining error rate nearly in half (both encoder and bands differ).
4. **High-resolution aerial RGB transfer (`F-ucmerced` & `G-resisc45`):** `DINOv2 LoRA r=16` dominates both benchmarks (**`0.9833`** on 21-class UC Merced, **`0.9353`** on 45-class RESISC45 — **`+9.19 pp`** over frozen DINOv2 and **`+9.51 pp`** over frozen MobileNetV3). Frozen `TerraMind-tiny` stalls near `0.54` on both aerial collections, confirming the domain mismatch between Sentinel-2 and high-resolution aerial RGB.
5. **Compute efficiency:** Total observed cost for the entire `prepare` + `D–G` + readback workflow was only **`3.56` CU** (`519.18` → `515.60` CU).
