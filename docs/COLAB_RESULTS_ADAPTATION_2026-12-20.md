# Measured Colab Results & Conclusions — RGB Adaptation v1 (2026-12-20)

Full execution of `all+full` (`frozen`, `lora`, `partial`, `full` across `dino`, `mobile`, `terra` + DINOv2-anchored conditional cascade) from commit `62282e4` on a single Google Colab `NVIDIA L4` session (`BF16`, `0` active sessions remaining).

## Environment & Billing

- **Hardware:** Google Colab `NVIDIA L4` (High-RAM); runtime disconnected and deleted (`0` active sessions).
- **Pinned runtime:** `terratorch==1.2.5`, `torchgeo==0.8.1`, `timm==1.0.15`, `torch==2.14.1+cu130`.
- **Compute units:** `523.86` → **`523.58`** (**`0.28` units observed** at `~2.73` units/hour quoted). Actual whole-session invoice: **unknown**.
- **Splits (`seed=20261222`, 10-class `EuroSATSpatial`, `64×64`):** identical to Land Cover Suite 1 (`900` test samples).
- **Raw JSON snapshot:** [adaptation_2026-12-20_summary.json](../results/adaptation_2026-12-20_summary.json)

---

## 1. All 12 Adaptation Trials (`n=900`, `10` classes)

Methods marked ⭐ were selected per expert by minimum **validation NLL** (before looking at test).

| Expert | Method | Trainable Encoder | Val NLL | Best Ep | Test Acc | Macro F1 | Test NLL | ECE-10 | Train Time (L4) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dino` | `frozen` | `0` | `0.4931` | `32` | `0.8267` | `0.8210` | `0.4847` | `0.0285` | `5.36s` |
| `dino` | **`lora` ⭐** | **`147,456`** | **`0.2185`** | `6` | `0.8889` | `0.8876` | `0.3812` | `0.0360` | `20.29s` |
| `dino` | **`partial`** | `3,550,464` | `0.2845` | `5` | **`0.8978`** | **`0.8968`** | **`0.2956`** | **`0.0261`** | `11.36s` |
| `dino` | `full` | `22,056,576` | `0.3449` | `7` | `0.8722` | `0.8691` | `0.5046` | `0.0615` | `26.44s` |
| `mobile` | `frozen` | `0` | `0.4835` | `32` | `0.8122` | `0.8084` | `0.5335` | `0.0446` | `5.56s` |
| `mobile` | `lora` | `52,864` | `0.3604` | `8` | `0.8667` | `0.8663` | `0.4634` | `0.0355` | `59.65s` |
| `mobile` | **`partial` ⭐** | `736,488` | **`0.3489`** | `11` | `0.8600` | `0.8560` | `0.4355` | `0.0421` | `38.97s` |
| `mobile` | **`full`** | `1,517,856` | `0.3824` | `10` | **`0.8844`** | **`0.8841`** | **`0.3580`** | **`0.0230`** | `66.77s` |
| `terra` | `frozen` | `0` | `0.9447` | `32` | `0.6833` | `0.6718` | `0.9105` | `0.0538` | `4.01s` |
| `terra` | **`lora`** | **`73,728`** | `0.5023` | `12` | **`0.8378`** | **`0.8360`** | **`0.5080`** | `0.0403` | `13.74s` |
| `terra` | **`partial` ⭐** | `888,960` | **`0.4514`** | `12` | `0.8211` | `0.8188` | `0.5187` | `0.0374` | `8.62s` |
| `terra` | `full` | `5,481,600` | `0.5468` | `12` | `0.8089` | `0.8085` | `0.6167` | **`0.0315`** | `16.12s` |

---

## 2. DINOv2-Anchored Conditional Cascade (`n=900`)

Selected on `policy`: `primary = dino(lora)`, `secondary = terra(partial)`, `threshold = 0.8` (`319/340` policy correct). On test, only **`80 / 900` (`8.9%`)** samples were forwarded to `terra(partial)`.

| Method | Accuracy | Macro F1 | NLL | ECE-10 | Median (s) | Savings vs Pair | Paired vs Primary |
|---|---:|---:|---:|---:|---:|---:|---|
| `primary` (`dino lora`) | `0.8889` | `0.8876` | `0.3812` | `0.0360` | **`0.237s`** | — | — |
| `pair` (`dino lora + terra partial`) | **`0.9044`** | `0.9028` | **`0.3517`** | `0.0558` | `0.362s` | `0.00%` | `+1.56 pp` (`p=0.0201`) |
| **`cascade` (8.9% secondary)** | **`0.9044`** | **`0.9031`** | `0.3651` | **`0.0269`** | **`0.256s`** | **`29.41%`** | **`+1.56 pp` (`p=0.0043`)** |

---

## Key Conclusions

1. **Every expert gained massively from adaptation over frozen heads:**
   - `DINOv2`: `0.8267 → 0.8889` (`lora`, **`+6.22 pp`**) / **`0.8978`** (`partial`, **`+7.11 pp`**, best single-model `NLL=0.2956`).
   - `MobileNetV3`: `0.8122 → 0.8844` (`full`, **`+7.22 pp`**, `ECE=0.0230`).
   - `TerraMind-tiny`: `0.6833 → 0.8378` (`lora`, **`+15.44 pp`** with only `73,728` adapter params!).
2. **LoRA outperformed full fine-tuning on both ViTs with 74×–150× fewer parameters** (`dino`: `0.8889` vs `0.8722`; `terra`: `0.8378` vs `0.8089`). Full fine-tuning overfit on 2,500 examples for both transformers while helping the smaller CNN (`mobile`).
3. **The DINOv2-anchored cascade is the clear system winner:** Forwarding only **`8.9%` (`80/900`)** of scenes to `TerraMind(partial)` **matched the full `pair` exactly (`0.9044` Acc / `0.9031` Macro F1)**, cut latency by **`29.41%`** (`0.256s` vs `0.362s`, only `+7.9%` over `dino` alone), **halved ECE** (`0.0558 → 0.0269`), and beat `dino(lora)` significantly (**`+1.56 pp`, `p = 0.0043`**).
4. **Next high-impact step:** Evaluate these adapted checkpoints on **out-of-domain UC Merced** to verify whether LoRA/partial adaptation preserves `DINOv2`'s strong cross-sensor generalization, and move toward **native multispectral (13-band Sentinel-2) adaptation** given the `+22.0 pp` gain from spectral bands in Land Cover Suite 1.
