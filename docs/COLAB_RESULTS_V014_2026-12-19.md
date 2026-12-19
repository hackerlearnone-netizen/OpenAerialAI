# Measured Colab Results & Conclusions — v0.14.0 (2026-12-19)

Complete execution of the three `openaerialai 0.14.0` follow-up studies on Google Colab `NVIDIA L4` GPU (`0` active sessions remaining after completion).

## Environment & Compute

- **Hardware:** Google Colab `NVIDIA L4` (`53.0 GB` System RAM, `22.5 GB` GPU RAM).
- **Pinned runtime:** `openaerialai==0.14.0`, `terratorch==1.2.5`, `torchgeo==0.8.1`, `timm==1.0.15`, `torch==2.14.1+cu130`, `transformers==5.24.1`.
- **Compute units balance:** `526.97` → **`526.81`** (`0.16` compute units total for the unified suite + all three `0.14.0` studies).
- **Local tests:** `36/36` `unittest` passed (`6.5s`) + `19/19` `pytest` passed (`4.8s`) = **`55/55` tests passing**.
- **Raw JSON snapshot:** [colab_2026-12-19_v014_summary.json](../results/colab_2026-12-19_v014_summary.json)

---

## 1. Confirmatory Sample-Disjoint Holdout (`n=900`, seed `20261219`)

Excludes exact coarse RGB tensors from all original `train`/`validation`/`test` splits (`holdout_sha256: 31dac737a39f07c123c86bb407911cab98e47d30cdbcd70a23b7bf6c8e37db7b`).

| Method | Accuracy | Macro F1 | Cross-Entropy | `Forest` F1 | `Herb.` F1 | `SeaLake` F1 |
|---|---:|---:|---:|---:|---:|---:|
| `dinov2` | `0.918` | `0.919` | `0.452` | `0.901` | `0.922` | `0.933` |
| `terramind` | `0.908` | `0.907` | `0.692` | `0.906` | `0.929` | `0.887` |
| `mobilenet` | `0.904` | `0.904` | **`0.384`** | `0.881` | `0.950` | `0.882` |
| `fixed_dual` (`DINO + Terra`) | `0.930` | `0.930` | `0.557` | `0.918` | `0.936` | **`0.937`** |
| **`fixed_triple` (1/3 each)** | **`0.931`** | **`0.931`** | `0.489` | **`0.925`** | **`0.957`** | `0.912` |

- **Primary paired comparison (`fixed_triple` vs `dinov2`):** `35` triple-only correct, `23` dinov2-only correct, `803` both correct, `39` both wrong → **`+1.33` pp**, two-sided exact **`p = 0.148`** (not statistically significant at α=0.05).

---

## 2. Temperature Scaling & Correctness-Supervised Routing (`n=900`, seed `20261220`)

Excludes original splits and the reserved `v0.12` confirmatory holdout (`test_sha256: 87d9e4cdbe6343c48e25cc24b41dcd63247d7bd5a42e2a0018d4c3a006507838`).

### Calibration (`calibration` split NLL fit, `T ∈ [0.5, ..., 4.0]`)

All three heads selected **`T = 0.5`** (the lower bound of the grid), confirming all three 8-epoch linear heads were under-confident:

| Expert | Selected `T` | Test CE (Before → After) | Test Brier (Before → After) | Test ECE-10 (Before → After) |
|---|---:|---:|---:|---:|
| `dinov2` | `0.5` | `0.453 → 0.263` | `0.224 → 0.138` | `0.243 → 0.076` |
| `terramind` | `0.5` | `0.690 → 0.498` | `0.391 → 0.277` | `0.382 → 0.249` |
| `mobilenet` | `0.5` | `0.412 → 0.317` | `0.215 → 0.173` | `0.160 → 0.027` |
| `fixed_triple` → `calibrated_triple` | — | `0.499 → 0.324` | `0.255 → 0.160` | `0.286 → 0.152` |

### Routing & Ensemble Comparison (`n=900`)

| Method | Accuracy | Macro F1 | Cross-Entropy | ECE-10 | Expert Calls | Routing Counts (`D / T / M`) |
|---|---:|---:|---:|---:|---:|---|
| `original_top1_replay` | `0.882` | `0.883` | `0.415` | `0.157` | `900` | `74 / 0 / 826` *(collapsed)* |
| `calibrated_top1` | `0.902` | `0.903` | `0.446` | `0.159` | `900` | `6 / 411 / 483` |
| `calibrated_top2` | **`0.916`** | `0.916` | `0.338` | `0.155` | `1,800` | `171 / 794 / 835` |
| `fixed_triple` | **`0.916`** | **`0.916`** | `0.499` | `0.286` | `2,700` | `900 / 900 / 900` |
| `calibrated_triple` | `0.914` | `0.915` | **`0.324`** | **`0.152`** | `2,700` | `900 / 900 / 900` |

- **Primary paired comparison (`calibrated_top2` vs `fixed_triple`):** exact tie (`18` vs `18` discordant samples, **`0.00` pp**, **`p = 1.0`**) with **`33%` fewer expert-sample calls** (`1,800` vs `2,700`) and substantially better calibration (`CE 0.338` vs `0.499`, `ECE 0.155` vs `0.286`).
- **Top-1 improvement:** `calibrated_top1` beat `original_top1_replay` by **`+2.00` pp** and eliminated the `terramind: 0` routing collapse.

---

## 3. Published `EuroSATSpatial` Longitude-Based Geographic Study (`n=540`, seed `20261221`)

All heads, temperatures (`all T = 0.5`), and gates were freshly trained on the published TorchGeo longitude-based `60/20/20` manifests (`revision 1ce6f1bfb56db63fd91b6ecc466ea67f2509774c`; `test_sha256: 3bf679ab5c0ac3d3a7ecc63fb6d5e4ce588a54a80ea1d8705ac071a75e3c36b0`).

| Method | Accuracy | Macro F1 | Cross-Entropy | ECE-10 | Expert Calls | Routing Counts (`D / T / M`) |
|---|---:|---:|---:|---:|---:|---|
| `cnn_from_scratch` | `0.539` | `0.526` | `0.885` | `0.092` | — | — |
| `terramind` | `0.850` | `0.850` | `0.702` | `0.336` | `540` | — |
| `dinov2` | `0.906` | `0.907` | `0.494` | `0.245` | `540` | — |
| **`mobilenet`** | **`0.917`** | **`0.917`** | **`0.382`** | `0.199` | `540` | — |
| `fixed_dual` (`DINO + Terra`) | `0.917` | `0.918` | `0.584` | `0.335` | `1,080` | — |
| **`calibrated_top1`** | `0.920` | `0.921` | **`0.257`** | `0.089` | **`540`** | `56 / 98 / 386` |
| **`calibrated_top2`** | `0.933` | `0.934` | `0.355` | `0.205` | `1,080` | `174 / 515 / 391` |
| `fixed_triple` | `0.935` | `0.936` | `0.505` | `0.311` | `1,620` | `540 / 540 / 540` |
| **`calibrated_triple`** | **`0.941`** | **`0.941`** | `0.325` | `0.183` | `1,620` | `540 / 540 / 540` |

---

## Key Conclusions

1. **Geographic splitting inverted the individual expert ranking:** Under `EuroSATSpatial`, `TerraMind-1.0-tiny` dropped to `0.850` (`SeaLake F1=0.780`, 58/180 misclassified as `Forest`), while the lightweight CNN `MobileNetV3-Small` outperformed both ViTs (`0.917` vs `0.906` `DINOv2` vs `0.850` `TerraMind`).
2. **Temperature scaling + correctness-supervised routing solved routing collapse:** Every head hit the lower temperature bound (`T=0.5`), cutting NLL/ECE sharply. On `n=900`, `calibrated_top1` gained `+2.00` pp over the old CE-based router and restored TerraMind routing (`0 → 411`). On `EuroSATSpatial`, `calibrated_top1` (`0.920`, `ECE=0.089`) beat every individual expert using only `1/3` of dense expert calls.
3. **New project peak:** `calibrated_triple` reached **`0.941` Accuracy / `0.941` Macro F1** on `EuroSATSpatial` (`+0.56` pp over uncalibrated `fixed_triple`, `CE 0.505 → 0.325`, `ECE 0.311 → 0.183`).
4. **Pareto winner for compute efficiency:** `calibrated_top2` tied `fixed_triple` exactly on `n=900` (`0.916` vs `0.916`, `p=1.0`) and came within `-0.19` pp on `EuroSATSpatial` (`0.933` vs `0.935`) while using **`33%` fewer expert-sample calls**.
5. **Recommended next steps:** Expand the temperature grid below `0.5` (e.g. `0.1–4.0`) or train linear heads longer than 8 epochs; test native `64×64` resolution instead of `16×16` downsampling; and evaluate on an external dataset with verified geographic buffers.
