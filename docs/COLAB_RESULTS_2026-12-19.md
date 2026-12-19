# Measured Colab Results & Conclusions (2026-12-19)

First end-to-end execution of OpenAerialAI across CPU, local unit tests, and NVIDIA L4 GPU runtimes on Google Colab. All remote datasets and model weights were downloaded directly onto ephemeral Colab VMs and verified against the pinned checksums. Every GPU runtime was disconnected and deleted immediately after capturing aggregate metrics (`0` active sessions remaining).

## Compute & Environment Summary

- **Hardware:** Google Colab `NVIDIA L4` (`53.0 GB` System RAM, `22.5 GB` GPU RAM) for all GPU experiments; standard CPU runtime for the synthetic smoke test.
- **Pinned runtime verified (`0.11.0`):** `terratorch==1.2.5`, `torchgeo==0.8.1`, `timm==1.0.15` (plus `torch 2.14.1+cu130`, `transformers 5.24.1` observed during setup).
- **Compute units balance:** `527.81` (before GPU runs) → `526.97` (after all runs) — **`~0.84` compute units total** including setup, the failed `torchgeo==0.10.1` run, and cleanup.
- **Shared archive:** `EuroSAT_RGB.zip` (`94,658,721` bytes, `MD5: f46e308c4d50d4bf32fedad2d3d62f3b`, [Zenodo 7711810](https://zenodo.org/records/7711810)).
- **Ordered split digests (`seed=204`, `16×16` coarse input, 180 balanced test samples):**
  - `validation_split_sha256`: `55fcb964b7dcfade7b27531f6b7c2329b9c73f438297f020775aa7108c919e20`
  - `test_split_sha256`: `434d29765fcf7b43f3af270e50e8a8c2fe0cacb901818f2d05dc5da3dc1f3c35`
- **Raw JSON snapshot:** [colab_2026-12-19_summary.json](../results/colab_2026-12-19_summary.json)

---

## 1. Unit Tests & Synthetic CPU Smoke Test

| Run | Environment | Unit Tests | Elapsed | Val Acc / F1 | Test Acc / F1 | Test CE |
|---|---|---|---|---:|---:|---:|
| `0.4.0` local | Windows Python `3.13.14` | `22/22` (`0.219s`) | `0.135s` | `1.000 / 1.000` | `0.992 / 0.992` | `0.634` |
| `0.4.0` Colab | Colab CPU | `22/22` (`0.108s`) | `0.103s` | `1.000 / 1.000` | `0.992 / 0.992` | `0.634` |
| `0.6.0` local | Windows Python `3.13.14` | `24/24` (`0.084s`) | — | — | — | — |
| `0.8.0` local | Windows Python `3.13.14` | `33/33` (`21.429s`) | — | — | — | — |
| `0.11.0` local | Windows Python `3.13.14` | `36/36` (`18.453s`) | — | — | — | — |

The Colab CPU synthetic report matched the local run exactly (40 epochs, majority baseline `0.333`).

---

## 2. Real-Imagery Comparison (EuroSAT RGB, `16×16`, 3 natural cover classes)

All models were evaluated on the exact same balanced 180-sample test split (`60` `Forest`, `60` `HerbaceousVegetation`, `60` `SeaLake`).

| Method | Version | Trainable Params | Accuracy | Macro F1 | Cross-Entropy | `Forest` F1 | `Herb.` F1 | `SeaLake` F1 | Train / Pass Time (L4) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN from scratch (4 ep) | `0.4.0` | 2 conv layers | `0.539` (97/180) | `0.443` | `0.875` | `0.033` | `0.797` | `0.500` | `13.64s` |
| Learned Top-1 Router | `0.11.0` | `21` (gate) | `0.861` (155/180) | `0.862` | `0.422` | `0.806` | `0.940` | `0.840` | `0.366s` sparse pass |
| MobileNetV3-Small | `0.11.0` | `3,075` | `0.867` (156/180) | `0.868` | **`0.417`** | `0.813` | `0.940` | `0.850` | **`2.51s`** (`0.215s` pass) |
| TerraMind-1.0-tiny | `0.11.0` | **`579`** | `0.900` (162/180) | `0.899` | `0.682` | `0.893` | `0.951` | `0.855` | `2.80s` (`0.346s` pass) |
| DINOv2-Small | `0.6.0`/`0.11.0` | `1,155` | `0.906` (163/180) | `0.907` | `0.452` | `0.868` | `0.922` | **`0.931`** | `4.71s` (`0.243s` pass) |
| Fixed Dual (`DINO + Terra`, 50/50) | `0.11.0` | `0` new | `0.917` (165/180) | `0.917` | `0.554` | `0.896` | `0.942` | `0.912` | — |
| **Fixed Triple (1/3 each)** | `0.11.0` | `0` new | **`0.928` (167/180)** | **`0.928`** | `0.499` | **`0.903`** | **`0.975`** | `0.906` | `0.815s` dense pass |

### Confusion Matrices (Test: `[Forest, HerbaceousVegetation, SeaLake]`)

- **CNN baseline (`v0.4.0`):** `[[1, 5, 54], [0, 57, 3], [0, 21, 39]]`
- **DINOv2-Small:** `[[56, 2, 2], [7, 53, 0], [6, 0, 54]]`
- **TerraMind-1.0-tiny:** `[[54, 1, 5], [0, 58, 2], [7, 3, 50]]`
- **MobileNetV3-Small:** `[[50, 1, 9], [5, 55, 0], [8, 1, 51]]`
- **Fixed Dual:** `[[56, 2, 2], [3, 57, 0], [6, 2, 52]]`
- **Fixed Triple:** `[[56, 0, 4], [2, 58, 0], [6, 1, 53]]`
- **Learned Top-1 Router:** `[[50, 1, 9], [5, 55, 0], [9, 1, 50]]`

### Five-Way Deltas (`fixed_triple` minus other)

- vs `DINOv2`: **`+2.22` pp** accuracy / **`+2.10` pp** macro F1
- vs `TerraMind`: **`+2.78` pp** accuracy / **`+2.86` pp** macro F1
- vs `MobileNetV3`: **`+6.11` pp** accuracy / **`+6.03` pp** macro F1
- vs `fixed_dual`: **`+1.11` pp** accuracy / **`+1.12` pp** macro F1

### Learned Top-1 Router Breakdown

- **Test routing counts (`180` samples):** `mobilenet: 164` (`91.1%`), `dinov2: 16` (`8.9%`), `terramind: 0` (`0.0%`).
- **Router minus reference:**
  - vs `mobilenet`: `-0.56` pp acc / `-0.54` pp macro F1
  - vs `terramind`: `-3.89` pp acc / `-3.70` pp macro F1
  - vs `dinov2`: `-4.44` pp acc / `-4.47` pp macro F1
  - vs `fixed_dual`: `-5.56` pp acc / `-5.45` pp macro F1
  - vs `fixed_triple`: `-6.67` pp acc / `-6.57` pp macro F1
- **Compute vs quality trade-off:** sparse pass took `0.366s` (`180` expert-sample calls) vs dense pass `0.815s` (`540` expert-sample calls) — **`2.23×` faster pass**, at a **`-6.67` pp** accuracy penalty.

### Pinned Checksums Verified During `0.11.0` Runs

- **Backbone weights (`SHA256`):**
  - `dinov2`: `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` (`88,249,960` bytes)
  - `terramind`: `e56ea9ebcd4451078b9ca4893d5cd8a89bbee376ae16829c3e7fbbbc76de0eba` (`211,873,402` bytes)
  - `mobilenet`: `46d2c063b18125884c48937afa4c49e18128869e52e8db96df48bf0a4d7ff697` (`10,241,912` bytes)
- **Trained linear heads (`SHA256`):**
  - `dinov2`: `4e0ed9a9bfa32390baf141ec83fd1cb779baf0bbe5de74509db2f40e933370de`
  - `terramind`: `b30019a70232fc7b6042425b515607f278e598e43fed4a51ef407ad9db45fda7`
  - `mobilenet`: `96ac72f138746087a53ec9d53754c69c6c4b854f539c4723f229470adfc94285`

---

## 3. Dependency Issue Caught & Resolved

In the first `0.8.0`/`0.9.0` Colab run, `pip install terratorch==1.2.5` automatically installed `torchgeo==0.10.1`, causing:

```text
File ".../terratorch/models/timm_model_factory.py", line 12, in <module>
  from torchgeo.trainers import utils
ImportError: cannot import name 'utils' from 'torchgeo.trainers'
```

Commit `b0d56bb` (`0.11.0`) pinned `torchgeo==0.8.1` and added `require_terra_runtime()` in `src/openaerialai/environment_runtime.py`. Re-running on a fresh Colab L4 runtime passed with zero errors.

---

## 4. Key Conclusions

1. **Frozen pretrained backbones dramatically outperform the tiny scratch CNN:** moving from the 2-layer scratch CNN (`F1=0.443`, `Forest F1=0.033`) to frozen DINOv2-Small (`F1=0.907`, `Forest F1=0.868`) added **`+46.4` pp Macro F1** with only `1,155` trainable parameters.
2. **Real architectural complementarity:** DINOv2 led on `SeaLake` (`0.931`), TerraMind led on `HerbaceousVegetation` (`0.951`) and `Forest` (`0.893`) with only `579` trainable parameters, and MobileNetV3 was fastest (`2.51s`) and best-calibrated (`CE=0.417`). Combining all three in `fixed_triple` reached **`0.928` Acc / `0.928` Macro F1** (`HerbaceousVegetation F1=0.975`, zero `Forest → Herb` errors).
3. **Why the learned top-1 router collapsed:** the router optimized cross-entropy on 120 examples over **uncalibrated** expert heads (`MobileNetV3 CE=0.417`, `DINOv2 CE=0.452`, `TerraMind CE=0.682`). It rationally collapsed onto the lowest-CE expert (`mobilenet: 164/180`, `dinov2: 16/180`, `terramind: 0/180`) even though DINOv2 and TerraMind were `~3.3–3.9` pp more accurate.
4. **Statistical caution & recommended next steps:**
   - On `n=180` test samples, each image is `0.56` pp, so the `+1.11` pp gain of `fixed_triple` over `fixed_dual` is 2 images — encouraging evidence of diversity, not yet conclusive.
   - Calibrate the three linear heads (e.g. validation-set temperature scaling or longer head convergence) before training any sparse router.
   - Move beyond `16×16` downsampling (test native `64×64`), enlarge the test set, and add a **geographically independent split**.
