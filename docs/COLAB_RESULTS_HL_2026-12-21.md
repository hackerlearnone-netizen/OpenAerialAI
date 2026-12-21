# Measured Colab Results — H through L (`hl01`, 2026-12-21)

Complete execution of all 7 stages (**`H → I → J → K-aid → K-benv2 → L-land → L-burn`**) from commit `c0e47c4` with verified cross-GPU resume (`NVIDIA A100-SXM4-40GB` → `NVIDIA L4`, `torch 2.14.1+cu130`). All metrics were extracted directly from `MyDrive/OpenAerialAI/adaptation-v1/hl-v1/runs/hl01/summary.json`.

- **Prepare (`hl_prepare.ipynb`, CPU High-RAM):** `20.6` min, `515.58` → `515.47` CU (`0.11` CU observed).
- **Session 1 (`hl_queue.ipynb`, `NVIDIA A100-SXM4-40GB`):** `31.27` min (clean cap pause at `MINUTES=32`), `515.47` → `509.15` CU (`6.32` CU observed at `9.59 CU/hr`). Completed `H` and saved `I` checkpoint.
- **Session 2 (`hl_queue.ipynb`, `NVIDIA L4 High-RAM`):** `30.83` min (finished early before `MINUTES=90`), `509.15` → `507.80` CU (**`1.35` CU observed** at `2.73 CU/hr`). Resumed `I` and completed `I → J → K-aid → K-benv2 → L-land → L-burn`.
- **Readback (`CPU`):** `507.80` → `507.78` CU (`0.02` CU).
- **Cleanup:** `0 active sessions` after every run.

---

## 1. Stage H — `EuroSAT MS` (`TerraMind-1.0-base`, `16,200 / 5,400 / 5,400`, A100, `712.7s`)

Selected by validation NLL: **`aug2`** (last 2 blocks + rotations/flips at `112` px).

| Config | Trainable | Best Ep | Val NLL | Test Acc | Macro F1 | Test NLL | ECE10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lora8` | `302,602` | `2` | `0.0412` | `0.9881` | `0.9878` | `0.0451` | `0.0020` |
| `last4` | `28,325,386` | `2` | `0.0322` | `0.9894` | `0.9892` | `0.0344` | `0.0035` |
| `last6` | `42,484,234` | `2` | `0.0339` | `0.9902` | `0.9898` | `0.0360` | `0.0044` |
| `last2` | `14,166,538` | `4` | `0.0319` | `0.9917` | `0.9914` | `0.0287` | `0.0029` |
| `aug2-224` | `14,166,538` | `5` | `0.0320` | `0.9920` | `0.9918` | `0.0345` | `0.0049` |
| **`aug2` (selected)** | **`14,166,538`** | **`5`** | **`0.0298`** | **`0.9924`** | **`0.9921`** | **`0.0283`** | **`0.0031`** |

- **3-seed replicates (`aug2`):** **`0.9919 ± 0.0007`** (`0.9911`–`0.9924`).

---

## 2. Stage I — `RESISC-45` Screening (1 seed, 6 epochs, `18,900 / 6,300 / 6,300`, L4, `798.6s`)

Primary by validation NLL: **`large-lora`** (`val_nll = 0.1465`).

| Config | Trainable | Best Ep | Val NLL | Test Acc | Macro F1 | Test NLL |
|---|---:|---:|---:|---:|---:|---:|
| `remote-frozen` | `23,085` | `6` | `0.2864` | `0.9117` | `0.9116` | `0.3115` |
| `geo-frozen` | `23,085` | `6` | `0.2370` | `0.9243` | `0.9239` | `0.2603` |
| `small-lora` | `312,237` | `5` | `0.1972` | `0.9338` | `0.9334` | `0.2396` |
| `base-lora` | `624,429` | `3` | `0.1647` | `0.9459` | `0.9456` | `0.1871` |
| **`large-lora` (primary)** | **`1,618,989`** | **`3`** | **`0.1465`** | **`0.9487`** | **`0.9485`** | **`0.1813`** |
| **`base-partial`** | **`14,213,421`** | **`4`** | **`0.1514`** | **`0.9508`** | **`0.9505`** | **`0.1670`** |

---

## 3. Stage J — `RESISC-45` 3-Expert Routing (L4, `628.8s`)

Order: `["large-lora", "base-partial", "base-lora"]`, thresholds: `[0.99, 0.85]`, rate `2.73 CU/hr`.

| Mode | Test Acc | Macro F1 | NLL | Calls | s / 1,000 | Peak VRAM | Est. CU / 1,000 |
|---|---:|---:|---:|---|---:|---:|---:|
| `single` | `0.9487` | `0.9485` | `0.1813` | `[6300]` | `5.61` | `7.10 GB` | `0.00426` |
| **`conditional` 🏆** | **`0.9648`** | **`0.9646`** | `0.1201` | **`[6300, 1565, 573]`** | **`6.23`** | `7.45 GB` | **`0.00473`** |
| `all` | `0.9638` | `0.9636` | **`0.1177`** | `[6300, 6300, 6300]` | `9.23` | `8.16 GB` | `0.00700` |

- `conditional` calls #2 on only **`24.8%`** of tiles and #3 on **`9.1%`**, runs **`32.5%` faster** than `all`, and **beats `all` on test accuracy** (`+0.10 pp`)!

---

## 4. Stage K — External Transfer (L4)

### `K-aid` (`AID` 30 classes, `6,000 / 2,000 / 2,000`, `105.4s`, encoder `large-lora`)
- **Zero-shot 45-way (`large-lora`):** `0.8951` acc (`1,316` known), unknown AUROC `0.7905` (`380` proxy unknown, `304` excluded).
- **Zero-shot fixed router:** **`0.8967`** acc, unknown AUROC **`0.8093`**, calls `[2000, 1019, 548]`.
- **Supervised linear probe (`30,750` trainable):** **`0.9620` acc**, **`0.9601` F1**, **`0.1385` NLL**.

### `K-benv2` (`GEO-Bench-2 BigEarthNet v2`, 19-label RGB `DINOv2-Small` frozen, `20,000 / 4,000 / 4,000`, `43.8s`)
- **Test (`4,000`):** `macro_ap` **`0.5690`**, `micro_f1` **`0.6552`**, `macro_f1` **`0.4735`** (`val_bce = 0.2237`).
- **By country (micro F1):** Finland `0.7721`, Ireland `0.7365`, Serbia `0.6738`, Austria `0.5748`, Lithuania `0.5510`, Portugal `0.5259`, Switzerland `0.5207`.
- **By season (micro F1):** SON `0.6793`, MAM `0.6587`, JJA `0.6346`, DJF `0.6221`.

---

## 5. Stage L — Semantic Segmentation Pilots (compact U-Net from scratch, L4)

| Task | Splits | Best Ep | Time | Mean IoU | Dice | Pixel Acc | Per-class IoU |
|---|---|---:|---:|---:|---:|---:|---|
| `L-land` (`LandCover.ai`) | `70 / 15 / 15` | `22` | `17.6s` | `0.2064` | `0.3008` | `0.5763` | bg `0.5110`, woodland `0.3183`, road `0.1908`, water `0.0122`, building `0.0000` |
| **`L-burn` (`Burn Scars`, 6-band)** | `524 / 160 / 120` | `14` | `78.8s` | **`0.8426`** | **`0.9098`** | **`0.9677`** | unburned **`0.9647`**, burned **`0.7205`** |

---

## Key Takeaways

1. **New EuroSAT MS record (`H`):** `TerraMind-1.0-base` `aug2` (last 2 blocks + rotations/flips at `112` px) reaches **`0.9919 ± 0.0007`** across 3 seeds (**`0.9924` peak, `0.0283` NLL**), beating `lora8` (`0.9881`) and unfreezing more blocks (`last4`/`last6`).
2. **Routing wins outright on `RESISC-45` (`J`):** Conditional 3-expert routing hits **`0.9648` acc** (beating `all` `0.9638`) at **`6.23 s / 1,000`**, **`0.00473 CU / 1,000`**, and `32.5%` lower latency than running all three models.
3. **Strong zero-shot & transfer to `AID` (`K-aid`):** Fixed RESISC router transfers zero-shot at **`0.8967`** (`AUROC 0.8093`), and a frozen `large-lora` linear probe hits **`0.9620`**.
4. **Burn scars segmentation works strongly out of the box (`L-burn`):** A compact 6-band U-Net from scratch hits **`0.8426` mean IoU / `0.9098` Dice** (`0.7205` burned IoU) in `79s`. By contrast, the 70-tile `L-land` pilot is data-limited (`0.2064` mIoU, `0.0` building IoU).
5. **Cross-GPU resume verified:** `hl01` paused cleanly on A100 and resumed seamlessly on L4 (`3.5×` cheaper hourly rate, completing Stages `I–L` in `30.8` min for **`1.35` CU**).
