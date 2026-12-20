# Measured Colab Results & Conclusions — Land Cover Suite 1 (2026-12-20)

Full execution of all four stages (`rgb`, `cascade`, `external`, `spectral`) from commit `d2df1e4` on a single Google Colab `NVIDIA L4` session (`0` active sessions remaining after completion).

## Environment & Billing

- **Hardware:** Google Colab `NVIDIA L4` (High-RAM); runtime disconnected and deleted (`0` active sessions).
- **Pinned runtime:** `terratorch==1.2.5`, `torchgeo==0.8.1`, `timm==1.0.15`, `torch==2.14.1+cu130`, `pillow==13.0.0`, `rasterio==1.5.2`.
- **Compute units:** `525.35` → **`524.08`** (`1.27` units observed at `~2.73` units/hour quoted, including the 2.0 GB `EuroSAT_MS.zip` download). Actual whole-session invoice: **unknown**.
- **Splits (`seed=20261222`, 10 classes, `EuroSATSpatial`):** `per_class = {train: 250, validation: 36, calibration: 34, policy: 34, test: 90}` (`900` test samples, exact decoded RGB content disjoint).
- **Prior failure caught & resolved:** The initial run failed on `Pasture` validation capacity (`118` tiles available vs `130` requested); commit `d2df1e4` adjusted `COUNTS` and added early RGB verification before large downloads.
- **Raw JSON snapshot:** [landcover_2026-12-20_summary.json](../results/landcover_2026-12-20_summary.json)

---

## 1. `rgb` — 10-Class `EuroSATSpatial` (`64×64`, `n=900`)

Temperatures selected on `calibration`: `terra: 0.50`, `mobile: 0.67`, `dino: 0.67`. All three 10-way linear heads selected epoch `32/32`.

| Method | Accuracy | Macro F1 | NLL | ECE-10 | Median (s) | Units/1k | Savings vs Pair |
|---|---:|---:|---:|---:|---:|---:|---:|
| `terra` (`TerraMind-tiny`) | `0.6833` | `0.6718` | `0.9105` | `0.0546` | **`0.408s`** | `0.000344` | `64.25%` |
| `mobile` (`MobileNetV3-Small`) | `0.8133` | `0.8086` | `0.5370` | `0.0355` | `0.737s` | `0.000621` | `35.46%` |
| **`dino` (`DINOv2-Small`)** | **`0.8289`** | **`0.8231`** | **`0.4860`** | **`0.0262`** | `0.469s` | `0.000395` | `58.88%` |
| `pair` (`terra+mobile`) | `0.8367` | `0.8322` | `0.5589` | `0.1093` | `1.141s` | `0.000962` | `0.00%` |
| **`triple` (all 3)** | **`0.8600`** | **`0.8566`** | **`0.4760`** | `0.1102` | `1.608s` | `0.001355` | `-40.87%` |

- `triple` vs `pair`: **`+2.33` pp** (`39` vs `18` discordant samples, exact `p = 0.0075`).
- Weakest classes were `PermanentCrop` (`F1: 0.407–0.632`), `Pasture` (`0.606–0.750`), and `Highway` (`0.423–0.816`).

---

## 2. `cascade` — `TerraMind → MobileNetV3` (`threshold=0.8`)

- **`targets_met: true`:**
  - `cascade`: Accuracy **`0.8278`**, Macro F1 **`0.8228`**, NLL `0.6301`, ECE `0.0849`, calls `terra: 900, mobile: 479` (`53.2%` forwarded), median **`0.794s`**.
  - vs `pair` (`0.8367`, `1.129s`): **`-0.89` pp** (`1` vs `9`, `p = 0.0215`, passes `≥ -1.0 pp` target) and **`29.62%` median time / units savings** (passes `≥ 25%` target).
- **Important baseline note:** `DINOv2-Small` alone (`0.8289` Acc, `0.469s`) **strictly Pareto-dominated `cascade`** (`0.8278` Acc, `0.794s`) on 10 classes.

---

## 3. `external` — Zero-Shot Transfer to UC Merced (`Forest` + `River`, `n=200`)

Frozen EuroSAT 10-way heads evaluated on UC Merced aerial tiles resized to `64×64` (predictions outside `Forest`/`River` count as errors):

| Method | Accuracy | Supported Macro F1 | `Forest` F1 | `River` F1 | NLL | ECE-10 |
|---|---:|---:|---:|---:|---:|---:|
| **`dino` (`DINOv2-Small`)** | **`0.630`** | **`0.768`** | **`0.693`** (53/100) | `0.844` (73/100) | **`1.070`** | `0.128` |
| `triple` | `0.455` | `0.582` | `0.333` (20/100) | `0.830` (71/100) | `1.543` | **`0.112`** |
| `mobile` (`MobileNetV3-Small`) | `0.390` | `0.445` | `0.020` (1/100) | **`0.870`** (77/100) | `4.040` | `0.473` |
| `pair` (`terra+mobile`) | `0.335` | `0.407` | `0.020` (1/100) | `0.795` (66/100) | `2.497` | `0.244` |
| `terra` (`TerraMind-tiny`) | `0.215` | `0.344` | `0.333` (20/100) | `0.354` (23/100) | `3.230` | `0.340` |

- `MobileNetV3` predicted `69/100` UC Merced `Forest` tiles as `Residential`. `DINOv2` was by far the most transferable backbone across sensor/scale/geography shift.

---

## 4. `spectral` — 13 Sentinel-2 Bands vs Visible `B04/B03/B02` (`n=900`)

Simple global + quadrant mean/std features with training-only standardization and calibrated linear heads:

| Input Bands | Accuracy | Macro F1 | NLL | ECE-10 | Selected `T` |
|---|---:|---:|---:|---:|---:|
| `visible` (`B04/B03/B02`) | `0.5311` | `0.5108` | `1.3814` | `0.0532` | `0.8` |
| **`all13` (13 Sentinel-2 bands)** | **`0.7511`** | **`0.7418`** | **`0.8208`** | **`0.0355`** | `1.0` |

- **Paired gain (`all13` vs `visible`):** **`+22.00` pp** (`239` all13-only vs `41` visible-only, exact **`p = 3.67e-35`**).
- Largest class F1 gains: `SeaLake` (`0.370 → 0.972`), `River` (`0.458 → 0.876`), `Highway` (`0.180 → 0.528`).

---

## Key Conclusions & Next Recommendations

1. **Task complexity completely changed the winner:** Unlike the 3-class natural-cover task (`v0.15`), on 10 classes **`TerraMind-tiny` (`192`-dim frozen head)** fell sharply to `0.6833`, while **`DINOv2-Small` (`384`-dim)** became the clear single-model leader on both **in-domain 10-class EuroSATSpatial (`0.8289`, `0.469s`)** and **out-of-domain UC Merced (`0.630`, `F1=0.768`)**.
2. **Ensemble diversity remains statistically significant at 10 classes:** `triple` beat `pair` by `+2.33 pp` (`p = 0.0075`), reaching `0.8600` accuracy / `0.8566` macro F1.
3. **Cross-sensor robustness:** `MobileNetV3` overfit to EuroSAT's domain (`Forest F1=0.020` on UC Merced). `DINOv2` should be the anchor expert in any cascade or multi-sensor system.
4. **Multispectral bands carry massive signal:** Even a trivial summary-statistics linear model jumped **`+22.00 pp`** (`p = 3.67e-35`) using all 13 Sentinel-2 bands instead of RGB alone.
5. **Recommended next step:** Replace the `TerraMind → MobileNetV3` cascade with a **`DINOv2`-anchored cascade**, and evaluate a **native multispectral backbone** (e.g. TerraMind full 13-band / Sentinel-2 input) on 10-class EuroSAT or BigEarthNet.
