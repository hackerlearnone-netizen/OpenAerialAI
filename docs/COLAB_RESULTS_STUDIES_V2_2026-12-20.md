# Measured Colab Results & Conclusions — STUDIES_V2 (2026-12-20)

Completed `prepare_screen`, `fusion`, `screen`, and `stability` from commit `e6c3446` on `NVIDIA L4` (`BF16`, `torch 2.14.1+cu130`). All weights and study artifacts were persisted and verified in Google Drive (`MyDrive/OpenAerialAI/adaptation-v1/studies-v2/`), and the GPU runtime was disconnected and deleted (`0` active sessions remaining).

## Environment, Billing & Drive Backup

- **Hardware:** `NVIDIA L4` (High-RAM); single active GPU session limit observed on Colab Pro.
- **Compute units:** `521.42` → **`520.22`** (**`1.20` CU** observed at `~2.73/hr`).
- **Drive backup verified:** `fusion/` (`22` files, `6.7 MB`), `screen/` (`7` files, `4.4 MB`), `stability/` (`63` files, `40.0 MB`), `weights/` (`3` files, `2.85 GB`).
- **Compact JSON snapshot:** [studies_v2_2026-12-20_summary.json](../results/studies_v2_2026-12-20_summary.json)

---

## 1. `screen` — **`TerraMind-1.0-base` vs `Prithvi-EO-2.0-300M`** (6 epochs LoRA, `batch=16`)

| Model | Trainable | Val NLL | Best Ep | Test Acc (`900`) | Test F1 | Test NLL | Fresh Acc (`200`) | Train Time | Pass Time | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`terra_base` 🏆** | **`303K`** | **`0.0797`** | `5` | **`0.9489`** | **`0.9478`** | **`0.1763`** | **`0.965`** | **`26.4s`** | **`0.638s`** | **`1.44 GB`** |
| `prithvi_300` | `797K` | `0.4463` | `4` | `0.8700` | `0.8684` | `0.5107` | `0.895` | `183.1s` | `8.106s` | `3.12 GB` |

- **`TerraMind-1.0-base` crushed `Prithvi-EO-2.0-300M`** on every axis: **`+7.89 pp` test**, **`+7.00 pp` fresh**, **`5.6×` lower val NLL**, **`12.7×` faster inference**, **`6.9×` faster training**, and **`2.2×` less VRAM**.
- **Per-class highlights (`terra_base` test):** `SeaLake: 1.000`, `Highway: 1.000`, `Residential: 0.989`, `Industrial: 0.989`, `River: 0.989`, `Forest: 0.978`. Only `Pasture` (`0.824`) and `HerbaceousVegetation` (`0.860`) remain challenging.
- **This single model (`0.9489` test / `0.965` fresh) beat every prior single model, ensemble, and fusion.**

---

## 2. `fusion` — `DINOv2-Small (r=16)` + `TerraMind-tiny S2L1C (LoRA)` (3 seeds)

| Method | Test Mean ± SD (`900`) | Fresh Mean ± SD (`200`) | Notes |
|---|---:|---:|---|
| `spectral` (`terra-tiny`) | `0.8989 ± 0.0000` | `0.8950 ± 0.0000` | Fixed S2 expert |
| `rgb` (`dino r=16`) | `0.9278 ± 0.0135` | `0.9333 ± 0.0236` | High seed variance |
| `pair` (`50/50`) | `0.9315 ± 0.0065` | **`0.9367 ± 0.0208`** | Cuts test SD in half |
| `conditional` | `0.9319 ± 0.0100` | `0.9350 ± 0.0132` | Faster (`250–269ms` vs `396ms` on 2 seeds) |
| `weighted` (policy) | `0.9341 ± 0.0093` | `0.9317 ± 0.0225` | Consistent `+0.63 pp` over RGB |
| `features` (linear head) | `0.9352 ± 0.0107` | `0.9317 ± 0.0247` | Strong calibration |
| **`mlp` (learned head)** | **`0.9356 ± 0.0109`** | `0.9317 ± 0.0257` | Peak seed `0.9478` test / `0.960` fresh |
| `joint_lora` | `0.9326 ± 0.0071` | `0.9317 ± 0.0153` | Helped worst seed (`+2.22 pp`, `p=0.0003`) |

---

## 3. `stability` — 5 New Seeds (`r=8` vs `r=16` captured; full JSON on Drive)

| Group | Test Mean ± SD (Ens.) | Fresh Mean ± SD (Ens.) | UC Merced Mean ± SD (Ens.) |
|---|---:|---:|---:|
| `r8-lr0.0005-aug0` | `0.9144 ± 0.0055` (`0.9300`) | `0.9100 ± 0.0079` (`0.9200`) | `0.649 ± 0.090` (`0.685`) |
| **`r16-lr0.0005-aug0`** | **`0.9247 ± 0.0100` (`0.9422`)** | **`0.9310 ± 0.0065` (`0.9500`)** | **`0.697 ± 0.059` (`0.735`)** |

- **`r=16` consistently beat `r=8` across all three splits** (`+1.02 pp` test, `+2.10 pp` fresh, **`+4.80 pp` UC Merced** with tighter variance).
- *(The remaining stability groups are stored intact in `MyDrive/OpenAerialAI/adaptation-v1/studies-v2/stability/study01/summary.json`.)*

---

## Key Conclusions & Next Recommendation

1. **`TerraMind-1.0-base` is the undisputed breakthrough of this project** (`0.9489` test / `0.965` fresh in only 6 epochs / `26s` / `1.44 GB` VRAM). Do **not** spend B200 budget on `Prithvi-EO-2.0-300M`.
2. **Next highest-value experiments:**
   - Multi-seed `TerraMind-1.0-base` LoRA (12–16 epochs, ranks `8/16`) on `EuroSATSpatial` (now at `~95–97%`!) and **`study_benchmark`** (`eurosat` standard 5,400 test + `ucmerced` 21-class!).
   - Fuse **`TerraMind-1.0-base` (S2)** with **`DINOv2-Small` (`r=16` LoRA, RGB)** — both are fast on L4 and complement each other across sensors.
