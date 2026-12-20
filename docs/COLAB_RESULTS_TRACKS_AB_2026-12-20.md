# Measured Colab Results & Conclusions — Track A & Track B (2026-12-20)

Completed `Track A` (RGB robustness, routing, 24-trial LoRA sweep) and `Track B` (native 13-band Sentinel-2 / 6-band HLS) from commit `829deb0` on `NVIDIA L4` (`BF16`). All cache, checkpoints, track directories, and summaries were backed up and verified in Google Drive (`MyDrive/OpenAerialAI/adaptation-v1/`).

## Environment, Billing & Backup

- **Hardware:** `NVIDIA L4` (High-RAM); disconnected & deleted (`0` active sessions).
- **Compute units:** `523.35` → **`521.42`** (**`1.93` units** observed at `~2.73/hr`).
- **Google Drive backup verified:** `cache/` (`5` files, `365 MB`), `runs/` (`25` files, `139 MB`), `tracks-v1/` (`77` files, `2.72 GB`), `track_A_summary.json`, `track_B_summary.json`.
- **Compact JSON snapshot:** [tracks_AB_2026-12-20_summary.json](../results/tracks_AB_2026-12-20_summary.json)

---

## 1. Track A — RGB Robustness, Routing & LoRA Sweep

### Replay & Routing (`order = [dino, terra, mobile]`, `thresholds = [0.8, 0.6]`)

| Method | Test Acc (`n=900`) | Test NLL | Test `ms`/pass | Fresh Acc (`n=200`) | Fresh NLL | UC Merced Acc (`n=200`) | UC Merced F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `primary` (`dino-lora`) | `0.8889` | `0.3812` | `243ms` | `0.880` | `0.399` | **`0.695`** | **`0.812`** |
| `partial` (`dino-partial`) | `0.8978` | **`0.2956`** | **`172ms`** | **`0.925`** | **`0.178`** | `0.630` | `0.768` |
| `pair` (`dino+terra`) | `0.9044` | `0.3517` | `369ms` | `0.900` | `0.329` | `0.650` | `0.779` |
| `triple` | **`0.9056`** | `0.3177` | `961ms` | `0.880` | `0.296` | `0.545` | `0.660` |
| `cascade` (`900/80/47` test) | `0.9000` | `0.3618` | `294ms` | `0.900` | `0.339` | `0.610` | `0.734` |

### Key External Transfer (UC Merced, `n=200`) & LoRA Sweep Findings

- **LoRA improved DINOv2 cross-sensor generalization:** `dino-lora` (`0.695` Acc / `0.812` F1, `NLL=0.876`) beat `dino-frozen` (`0.625`), `dino-partial` (`0.630`, `p=0.029`), and `dino-full` (`0.665`).
- **MobileNetV3 collapsed on UC Merced under every adaptation** (`0.345–0.445`, `NLL=2.73–4.41`).
- **24-trial LoRA sweep range (3 seeds, `r ∈ {4, 8, 16, 32}`):**
  - **Best overall single model:** **`dino-r16-s20261223`** → **`0.9422` test (`NLL=0.259`)**, **`0.960` fresh (`NLL=0.182`)**, and **`0.775` UC Merced (`0.867` F1!)**.
  - Notice significant **seed variance** on `dino-r16` across the 3 seeds (`test: 0.916–0.942`, `fresh: 0.915–0.960`, `external: 0.605–0.775`).
  - `terra` LoRA peaked at `r=32` (`test: 0.826–0.852`, `fresh: 0.830–0.880`, `external: 0.270–0.435`).

---

## 2. Track B — Native Multispectral (`13`-band Sentinel-2 / `6`-band HLS)

| Variant | Best Ep | Val NLL | `T` | Test Acc (`n=900`) | Test F1 | Test NLL | Fresh Acc (`n=200`) | Fresh F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`terra-lora` (`S2L1C`)** | `11` | **`0.2847`** | `1.0` | **`0.8989`** | **`0.8975`** | **`0.3769`** | **`0.895`** | **`0.8938`** |
| `terra-frozen` (`S2L1C`) | `12` | `0.9839` | `0.25` | `0.8267` | `0.8165` | `0.5272` | `0.825` | `0.8178` |
| `prithvi-lora` (`6` HLS) | `12` | `0.6916` | `1.0` | `0.8000` | `0.7958` | `0.6581` | `0.815` | `0.8148` |
| `prithvi-frozen` (`6` HLS) | `12` | `1.4029` | `0.30` | `0.6389` | `0.6092` | `1.1038` | `0.655` | `0.6296` |
| `cnn-all13` (`13` bands) | `10` | `0.5086` | `1.25` | `0.6989` | `0.6761` | `0.9588` | `0.715` | `0.6987` |
| `cnn-visible` (`RGB` control) | `10` | `0.7220` | `1.25` | `0.6722` | `0.6634` | `1.0286` | `0.685` | `0.6750` |

- `all13_vs_visible` (CNN): **`+8.82 pp` policy** (`p=0.0026`), `+2.67 pp` test (`p=0.180`), `+3.00 pp` fresh (`p=0.512`).
- **Combinations did not beat `terra-lora` alone (`0.8989`):** `terra+prithvi = 0.8978`, `terra+prithvi+cnn = 0.8922`, `terra+cnn = 0.8767`, `prithvi+cnn = 0.8078`.

---

## Direct Recommendation Before Track C (B200)

1. **`TerraMind-tiny S2L1C` (`lora`: `0.8989` test / `0.895` fresh) crushed `Prithvi-EO-2.0-tiny-TL` (`0.8000` / `0.815`) by `+9.9 pp`**, and gained **`+6.1 pp` over RGB `TerraMind-tiny` (`0.8378`)**.
2. **Before allocating a B200 for `DINOv2 + Prithvi-300M` fusion (`Track C`):** seriously consider **replacing (or comparing) `Prithvi-300M` with `TerraMind S2L1C`**, fused with **`DINOv2-Small` LoRA (`r=16`)** — both are dramatically stronger than their Track C/RGB alternatives and run fast on **L4**!
3. Track A's `dino-r16` showed large seed variance (`0.916–0.942` test, `0.605–0.775` external), so Track C should report **multi-seed stability** (or compare against `dino-r16` and `terra-s2l1c-lora` directly).
