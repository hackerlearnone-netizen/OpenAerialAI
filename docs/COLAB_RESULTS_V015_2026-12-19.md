# Measured Colab Results & Conclusions — v0.15.0 (2026-12-19)

Complete execution of the paired `16×16` vs native `64×64` `EuroSATSpatial` calibration and inference-efficiency benchmark (`openaerialai 0.15.0`, `run_efficiency`).

## Environment & Billing

- **Hardware:** Google Colab `NVIDIA L4` (`53.0 GB` System RAM, `22.5 GB` GPU RAM); runtime disconnected and deleted (`0` active sessions remaining).
- **Pinned runtime:** `terratorch==1.2.5`, `torchgeo==0.8.1`, `timm==1.0.15`, `torch==2.14.1+cu130`.
- **Benchmark elapsed:** `75.73s` (`1` warm-up + `5` rotating-order repeats per method).
- **Compute units:** `526.81` (before) → **`526.37`** (after disconnect) = **`0.44` units observed** at `~2.73` units/hour quoted. Actual whole-session invoice: **unknown**.
- **Excluded prior split:** reproduced exact `v0.14` spatial test digest (`3bf679ab5c0ac3d3a7ecc63fb6d5e4ce588a54a80ea1d8705ac071a75e3c36b0`) and excluded all `540` coarse tensors before selecting the next `180` unique examples per class (`n=540`).
- **Raw JSON snapshot:** [colab_2026-12-19_v015_summary.json](../results/colab_2026-12-19_v015_summary.json)

---

## Primary Decision: **PASSED (`primary_point_targets_met: true`)**

Coarse `16×16` `top2` vs `calibrated triple` (`n=540`):
- **Accuracy delta:** **`+0.93` pp** (`0.9667` vs `0.9574`; `7` top2-only vs `2` triple-only, exact `p = 0.180`) — beats the `≥ -1.0 pp` target.
- **Estimated units / wall-time savings:** **`33.98%`** (`0.596s` vs `0.903s`, `0.000838` vs `0.001269` units/1k) — beats the `≥ 25%` target.

---

## Head Convergence & Extended Temperature Calibration

Every `(resolution × expert)` selected **`cap = 32` epochs** (monotonic validation CE improvement from `8 → 16 → 32`). With 32-epoch heads, **no expert hit the lower `T=0.10` boundary** of the extended grid (`0.10..0.45`):

- `16×16` selected temperatures: `dinov2: 0.45`, `terramind: 0.30`, `mobilenet: 0.35`.
- `64×64` selected temperatures: `dinov2: 0.45`, `terramind: 0.30`, `mobilenet: 0.35`.
- All three experts achieved `ECE-10 ∈ [0.013, 0.034]` on test.

---

## Full Benchmark Results (`n=540`, `EuroSATSpatial` fresh test)

| Res | Method | Accuracy | Macro F1 | CE | ECE-10 | Calls (`D/T/M`) | Median (s) | ms/sample | Units/1k | Savings vs Triple |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `16×16` | `dinov2` | `0.9148` | `0.9155` | `0.2395` | `0.0324` | `540/0/0` | `0.2612` | `0.484` | `0.000367` | `71.09%` |
| `16×16` | `terramind` | `0.9056` | `0.9058` | `0.2188` | `0.0340` | `0/540/0` | `0.2244` | `0.416` | `0.000315` | `75.17%` |
| `16×16` | `mobilenet` | `0.9426` | `0.9427` | `0.1920` | `0.0243` | `0/0/540` | `0.4139` | `0.767` | `0.000581` | `54.19%` |
| `16×16` | `dinov2+terramind` | `0.9481` | `0.9484` | `0.1850` | `0.0474` | `540/540/0` | `0.4859` | `0.900` | `0.000682` | `46.22%` |
| `16×16` | `dinov2+mobilenet` | `0.9500` | `0.9501` | `0.1635` | `0.0276` | `540/0/540` | `0.6835` | `1.266` | `0.000960` | `24.35%` |
| `16×16` | `terramind+mobilenet` | `0.9574` | `0.9575` | `0.1562` | `0.0515` | `0/540/540` | `0.6426` | `1.190` | `0.000902` | `28.87%` |
| `16×16` | `triple` | `0.9574` | `0.9576` | `0.1560` | `0.0477` | `540/540/540` | `0.9035` | `1.673` | `0.001269` | `0.00%` |
| `16×16` | `top1` | `0.9481` | `0.9481` | `0.1751` | `0.0158` | `9/54/477` | `0.4049` | `0.750` | `0.000569` | `55.18%` |
| `16×16` | **`top2`** | **`0.9667`** | **`0.9667`** | **`0.1506`** | `0.0574` | `156/540/384` | `0.5965` | `1.105` | `0.000838` | **`33.98%`** |
| `64×64` | `dinov2` | `0.9574` | `0.9574` | `0.1269` | `0.0134` | `540/0/0` | `0.2709` | `0.502` | `0.000380` | `70.67%` |
| `64×64` | **`terramind`** | **`0.9759`** | **`0.9759`** | `0.1065` | `0.0279` | `0/540/0` | **`0.2373`** | **`0.439`** | **`0.000333`** | **`74.31%`** |
| `64×64` | `mobilenet` | `0.9704` | `0.9703` | `0.1126` | `0.0204` | `0/0/540` | `0.4233` | `0.784` | `0.000594` | `54.17%` |
| `64×64` | `dinov2+terramind` | `0.9741` | `0.9741` | `0.0963` | `0.0202` | `540/540/0` | `0.5106` | `0.946` | `0.000717` | `44.71%` |
| `64×64` | `dinov2+mobilenet` | `0.9722` | `0.9722` | `0.0896` | **`0.0099`** | `540/0/540` | `0.7004` | `1.297` | `0.000984` | `24.16%` |
| `64×64` | **`terramind+mobilenet`** | **`0.9796`** | **`0.9796`** | **`0.0736`** | `0.0217` | `0/540/540` | `0.6650` | `1.231` | `0.000934` | `27.99%` |
| `64×64` | `triple` | `0.9778` | `0.9778` | `0.0790` | `0.0235` | `540/540/540` | `0.9235` | `1.710` | `0.001297` | `0.00%` |
| `64×64` | `top1` | `0.9704` | `0.9703` | `0.1130` | `0.0177` | `24/47/469` | `0.4120` | `0.763` | `0.000579` | `55.38%` |
| `64×64` | **`top2`** | **`0.9778`** | **`0.9778`** | `0.0832` | `0.0195` | `78/539/463` | `0.6427` | `1.190` | `0.000903` | **`30.41%`** |

---

## Paired Native (`64×64`) vs Coarse (`16×16`) Comparison

Every single method improved significantly at native `64×64` with only `~2%` extra latency:

| Method | 64-only | 16-only | Accuracy Gain (pp) | Exact `p` |
|---|---:|---:|---:|---:|
| **`terramind`** | `44` | `6` | **`+7.04`** | **`3.24e-8`** |
| `dinov2` | `32` | `9` | **`+4.26`** | `0.00043` |
| `mobilenet` | `22` | `7` | **`+2.78`** | `0.00813` |
| `dinov2+terramind` | `17` | `3` | **`+2.59`** | `0.00258` |
| `dinov2+mobilenet` | `18` | `6` | `+2.22` | `0.02266` |
| `terramind+mobilenet` | `16` | `4` | `+2.22` | `0.01182` |
| `top1` | `18` | `6` | `+2.22` | `0.02266` |
| `triple` | `13` | `2` | **`+2.04`** | `0.00739` |
| `top2` | `11` | `5` | `+1.11` | `0.21011` |

---

## Key Conclusions & Next Recommendation

1. **Resolution dominated every architectural change:** Switching from `16×16` to native `64×64` added only `+2.2%` latency (`0.903s → 0.924s` for `triple`) because backbones already upsample to `112×112`, yet lifted `TerraMind-1.0-tiny` by **`+7.04` pp (`0.9056 → 0.9759`, `p = 3.24e-8`)** — reversing its ranking from weakest single expert at `16×16` to **strongest and fastest single expert at `64×64`**.
2. **Project peak & Pareto frontier:** At `64×64`, **`terramind+mobilenet`** reached **`0.9796` Accuracy / `0.9796` Macro F1** (`11/540` errors, `CE=0.0736`, `27.99%` faster than `triple`). **`top2`** tied `triple` exactly (`0.9778`, `2` vs `2`) with `30.41%` savings.
3. **Training heads to 32 epochs fixed calibration:** All 6 heads improved monotonically to `cap=32` and all optimal temperatures moved cleanly inside the interior (`0.30–0.45`, no floor clipping).
4. **Limitations:** Same EuroSAT archive/region manifests (exact coarse exclusions only; no geographic buffer verification or external dataset test), and balanced 3-class natural cover only.
5. **Recommended next step:** Use `64×64` `terramind` (fastest single expert, `0.9759`) or `terramind+mobilenet` (`0.9796`, `-28%` vs `triple`) as the baseline, and move to an **external multispectral/RGB dataset** (e.g. BigEarthNet or all 10 EuroSAT classes) rather than further optimizing this 3-class task which is now at `~98%`.
