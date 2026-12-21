# Measured Colab Results — Arena `smart02` (2026-12-21)

Complete execution of the **`smart02`** open-weight benchmark queue (`PROFILE="smart"`, commit `ab741cc`, `progress.json: {"profile": "smart", "complete": true, "panels": 96}`, `60` panel directories, `162` rows in [smart02_2026-12-21.csv](../results/smart02_2026-12-21.csv)).

- **Total Smart Budget Used:** **`30.854 / 80.000 CU`** (`49.146 CU` remaining in the Arena ledger).
- **Actual Colab Balance After Readback:** **`476.45 CU`** (`0 active sessions`).
- **Sessions (6 total: `5× NVIDIA L4`, `1× NVIDIA A100-SXM4-80GB`):**
  - `L4` (`2.73 CU/hr`): `667.1s` (`0.551 CU`), `221.1s` (`0.213 CU`), `4885.2s` (`3.750 CU`), `5165.1s` (`3.962 CU`), `5164.9s` (`3.962 CU`)
  - `A100-SXM4-80GB` (`13.10 CU/hr`): `5000.5s` (`18.415 CU`)
- **Fixes verified along the way:** `aa1bf91` (live child stdout/stderr streaming), `c9b0f9b` (ConvNeXt CUDA probing), `eaa7cb5` (`ConvNeXt Tiny` FP32 under `cuDNN 92400` / `CUDA 13.0`), `ab741cc` (G4/A100/L4 portable resume).
- **Full Artifacts:** [smart02_2026-12-21.csv](../results/smart02_2026-12-21.csv) and [smart02_2026-12-21_bundle.json](../results/smart02_2026-12-21_bundle.json).

---

## 1. Best Results Across All 12 Panels

| Panel | Metric | Best Frozen (`repeat`) | Best `LoRA` (single) | Best `Full` (single) | Best `OpenAerialAI` (router) |
|---|---|---:|---:|---:|---:|
| **`ucmerced`** (21 classes) | `acc` | `remote` `0.9583` | **`large` `0.9929`** | **`large` `0.9929`** | **`0.9929`** (`large-lora`, `base-lora`, `convnext_t-lora`) |
| **`ms13`** (EuroSAT 13-band) | `acc` | `terra_base` `0.9549` | **`terra_base` `0.9911`** | `terra_base` `0.9891` | `0.9909` (`lora`) / `0.9894` (`full`) |
| **`aid`** (30 classes) | `acc` | `remote` `0.9492` | `large` `0.9835` | `large` `0.9795` | **`0.9890`** (`large-lora`, `base-lora`, `geo-lora`) |
| **`eurosat`** (EuroSAT RGB) | `acc` | `large` `0.9313` | `convnext_t` `0.9826` | `convnext_t` `0.9817` | **`0.9865`** (`convnext_t-lora`, `large-lora`, `base-lora`) |
| **`ms6`** (EuroSAT 6-band) | `acc` | `prithvi_300` `0.8280` | `prithvi_300` `0.9709` | **`prithvi_300` `0.9837`** | `0.9737` (`lora`) / **`0.9837`** (`full`) |
| **`resisc45`** (45 classes) | `acc` | `geo` `0.9056` | `large` `0.9579` | `large` `0.9598` | **`0.9649`** (`large-lora`, `geo-lora`, `remote-lora`) |
| **`spatial`** (Spatial RGB) | `acc` | `convnext_t` `0.8304` | `large` `0.9500` | `large` `0.9222` | **`0.9522`** (`lora`) / `0.9344` (`full`) |
| **`spatial_ms13`** (Spatial 13-band) | `acc` | `terra_base` `0.8672` | `terra_base` `0.9411` | `terra_base` `0.9256` | **`0.9433`** (`terra_base-lora`, `terra_tiny-lora`) |
| **`spatial_ms6`** (Spatial 6-band) | `acc` | `prithvi_300` `0.7211` | **`prithvi_300` `0.8878`** | `prithvi_300` `0.8556` | **`0.8878`** (`lora`) / `0.8556` (`full`) |
| **`benv2`** (19-label RGB) | `macro_ap` | `large` `0.5307` | **`large` `0.6755`** | `large` `0.6707` | — |
| **`burn`** (Burn Scars seg.) | `mean_iou` | `prithvi_300` `0.5521` | `prithvi_300` `0.8804` | **`prithvi_300` `0.8951`** | — |
| **`land`** (LandCover.ai seg.) | `mean_iou` | `small` `0.2950` | `base` `0.2670` | **`large` `0.3226`** | — |

---

## 2. Final Cross-Method Routers (`<panel>-full-42/final_router.json`)

| Panel | `n` | Accuracy | Macro F1 | Selected Experts |
|---|---:|---:|---:|---|
| `ucmerced-full-42` | `420` | **`0.9929`** | `0.9925` | `large-lora`, `base-lora`, `convnext_t-lora` |
| `ms13-full-42` | `5,400` | **`0.9894`** | `0.9892` | `terra_base-full`, `terra_tiny-lora` |
| `aid-full-42` | `2,000` | **`0.9890`** | `0.9886` | `large-lora`, `base-lora`, `geo-lora` |
| `eurosat-full-42` | `5,400` | **`0.9865`** | `0.9862` | `convnext_t-lora`, `large-lora`, `base-lora` |
| `ms6-full-42` | `5,400` | **`0.9837`** | `0.9831` | `prithvi_300-full`, `prithvi_tiny-lora` |
| `resisc45-full-42` | `6,300` | **`0.9649`** | `0.9648` | `large-lora`, `geo-lora`, `remote-lora` |
| `spatial_ms13-full-42` | `900` | **`0.9433`** | `0.9428` | `terra_base-lora`, `terra_tiny-lora` |
| `spatial-full-42` | `900` | **`0.9344`** | `0.9328` | `large-full`, `convnext_t-lora`, `base-lora` |
| `spatial_ms6-full-42` | `900` | **`0.8556`** | `0.8538` | `prithvi_300-full`, `prithvi_tiny-lora` |

---

## Key Takeaways

1. **Completed way under budget:** `smart02` finished all `60` panel directories (`96` logical panels) in **`30.854 / 80 CU`** (`38.6%` of the ledger).
2. **`LoRA` consistently beats or matches `Full` on smaller/spatial RGB & 13-band tasks:** `large-lora` beats `large-full` on `aid` (`+0.40 pp`), `benv2` (`+0.48 pp` AP), and `spatial` (`+2.78 pp`), while `terra_base-lora` beats `terra_base-full` on `ms13` (`0.9911` vs `0.9891`) and `spatial_ms13` (`0.9411` vs `0.9256`).
3. **`Full` tuning shines on `Prithvi-300M` (`ms6`, `burn`) and `land`:** `prithvi_300-full` jumps to **`0.9837`** on `ms6` (`+1.28 pp` over LoRA) and **`0.8951` mIoU** on Burn Scars (beating the `L-burn` scratch U-Net `0.8426` by **`+5.25 pp` mIoU**!).
4. **Simulated routing (`OpenAerialAI`) consistently wins or ties single models on RGB aerial benchmarks:** `aid` **`0.9890`** (`+0.55 pp` over best single), `eurosat` **`0.9865`** (`+0.39 pp`), `resisc45` **`0.9649`** (`+0.51 pp`), `spatial` **`0.9522`** (`+0.22 pp`).
5. **`ConvNeXt Tiny` was a major RGB surprise:** Ranked **#1 single model** on `eurosat-lora` (`0.9826`) and `eurosat-full` (`0.9817`), and **#1 frozen model** on `spatial-repeat` (`0.8304`).
6. **Hardware efficiency:** Portable resume worked seamlessly across `5× L4` (`2.73 CU/hr`) and `1× A100-SXM4-80GB` (`13.10 CU/hr`).
