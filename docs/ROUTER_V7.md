# Router V7 experimental family selection

[Inference](../tools/router_v7.py) · [Training and evaluation](../tools/evaluate_router_v7.py) · [V7 aggregate results](../results/router_v7_pilot.json) · [V6 baseline](ROUTER_V6.md)

**Keep adaptive V6 as the default on the current evidence.** V7 learned when to consult a second representation and beat unconditional averaging. On a different region it made more errors and more expert calls than V6 using ten bands alone.

## Scope and routing

V7 handles the two compatible BreizhCrops representations in the [v2 preview](../releases/open-weights-v2/README.md). The ten-band input contains the red and near-infrared channels required to derive NDVI. This permits a genuine decision *before* running a second model. Both branches use the same seven class IDs. They represent the same parcel and time window and do not provide independent sensors. V7 does not identify sensors from arbitrary photographs.

1. [V6](ROUTER_V6.md) validates channel semantics, shapes and sources. Independent streams can run in parallel. Standalone NDVI, Crop, SAR, thermal and LiDAR inputs keep their existing V6 routes. No learned policy is transferred across tasks.
2. With a ten-band parcel, V7 chooses the initial family from the fitted policy. It ranks complete architectures by mean validation performance over seeds 42, 137 and 2026 and deploys the seed 42 checkpoint of each selected architecture. A learned confidence threshold determines whether to try further experts within that family, up to three. Each expert sees only the rows needing it.
3. For each row, the first family's predicted class and confidence determine the expected value of adding the other family. A zero weight skips it. Positive weights schedule only those rows. A weight of one replaces the first prediction. Intermediate weights blend both probability vectors. Each output includes the actual expert IDs, secondary share, probabilities, acceptance and label. Abstentions carry a null label.
4. A separate NDVI input sharing a parcel ID with the ten-band stream must match its derived representation within an absolute tolerance of 0.000005. Paired rows appear once under `multi`. Unmatched NDVI rows retain their independent output. Include season as well as parcel in IDs.

## Reproduce locally

The repository contains code, historical validation summaries and aggregate measurements. The 100-file v2 bundle and the fitted V7 policy remain private pending [review and explicit owner approval](DATA_GOVERNANCE.md#publication). No raw inputs, individual predictions or model tensors are included in this commit.

Use the v2 dependencies and the private folders below. The CPU inputs are from Kaggle runs Sensors14–17, 06–08 and 09–13 respectively. Provide their original directories, including matching file names and checksums.

| Folder | Required inputs |
|---|---|
| sensors1417-data | ready.json and multi/validation.safetensors plus multi/test.safetensors |
| sensors68-data | breizh/train.safetensors and breizh/validation.safetensors |
| sensors913-data | ready.json and multi/train.safetensors plus multi/validation.safetensors |
| V2_ROOT | Extracted v2 weights directory's parent with all referenced complete checkpoints |

From the repository root, the commands below print aggregate JSON. The second command fits a local policy in the ignored artifacts directory and freezes it before reading the test tensors. The test region was previously examined during V6 development.

```sh
python tools/evaluate_router_v6.py sensors1417-data sensors68-data sensors913-data V2_ROOT
python tools/evaluate_router_v7.py sensors1417-data sensors68-data sensors913-data V2_ROOT
python tools/router_v7.py request.json --bundle V2_ROOT --policy artifacts/router-v7/policy.json --workers 2
```

For this request, `parcels.npy` is a float32 batch with shape 2 × 10 × 25 in the processed BreizhCrops L2A scale. Dates are days 1, 16, …, 361. Use exactly the band order shown. File paths are relative to the request file.

```json
{
  "streams": [
    {
      "path": "parcels.npy",
      "channels": "B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12",
      "source": "BreizhCrops",
      "ids": ["parcel-A-2017", "parcel-B-2017"]
    }
  ]
}
```

## Experiment design

We used real [processed BreizhCrops](https://huggingface.co/datasets/sokhymera/breizhcrops/tree/499dcbac64d7b96f6db89ae6804952f363b835d1) inputs. See [attribution](../releases/open-weights-v2/NOTICE). The [Sensors14 regional experts](SENSORS1417.md) trained on FRH01 and FRH02. Their FRH03 validation data already influenced expert selection. The Sensors08 NDVI series came from a different split. We verified label and NDVI alignment against Sensors13 and excluded exact ten-band matches to Sensors08 training and validation. This removed 716 of 24,727 FRH03 parcels and 568 of 23,656 FRH04 parcels. The remaining two regions had no identical ten-band rows across them. This cannot rule out near duplicates or spatial correlation.

We partitioned FRH03 by class using RNG seed 7. The 12,004 fitting rows estimate conditional mixing weights in 35 groups defined by top class and confidence boundaries 0.50, 0.70, 0.85 and 0.95. The estimate minimizes squared error with ridge penalty 5. Groups with fewer than 40 rows or contribution below 0.05 skip the second family. We require estimated squared-error improvement above 0.0025.

On 6,001 selection rows we compared two family orders, six within-family thresholds and three modes (single, conditional or equal). The objective is macro F1 minus 0.0025 per additional expert call, breaking ties toward fewer calls. Another 6,006 rows set the lowest threshold on a 0.01 grid from 0.50 to 1.00 achieving at least 90% accuracy with at least 20% coverage. If none qualifies the policy abstains on every row. This is a validation target, not a statistical guarantee.

## FRH04 results

All 23,088 parcels are scored before abstention. Counts measure row-level expert evaluations and exclude preprocessing. No latency or cost saving is inferred.

| Method | Accuracy | Macro F1 | Calls per parcel |
|---|---:|---:|---:|
| V6 adaptive ten bands | 83.57% | 77.80% | 1.635 |
| V6 equal average with NDVI | 81.31% | 75.58% | 2.635 |
| V7 learned routing | 83.22% | 77.07% | 1.906 |

The selected policy started with NDVI. It used only that representation on 2,163 parcels and consulted the ten-band TCN on 20,925. It blended 16,894 predictions and replaced the initial prediction on 4,031. V7 corrected 454 V6 errors and introduced 536 others. Class 8 recall increased from 58.99% to 61.65%, while class 5 recall fell from 33.42% to 27.59%.

V7 accepted 19,191 parcels (83.12%) with 89.83% accuracy and 81.50% macro F1. The 90% validation target did not carry over. At the same count the most confident V6 predictions reached 90.34% accuracy and 81.83% macro F1. This matched-count comparison is retrospective and covers different subsets. Class 5 had only 377 test parcels and 45.36% coverage. Examine rare-class performance on a fresh region before considering promotion.
