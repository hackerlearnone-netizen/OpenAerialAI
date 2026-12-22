# Router V8 and December run review

## [Router V8](../results/router_v8_pilot.json)

Keep V6 as the reference. V8 is an opt-in BreizhCrops experiment. Other streams retain V6 routing. Each ten-band parcel starts with the multispectral cascade. Uncertain rows may also call the NDVI expert. The router tries 60 combinations of early exit, blending and class-frequency correction. Half of the filtered 24,011 FRH03 validation rows estimates class frequencies. The other half selects macro F1 minus 0.0025 per call, rejecting candidates that lose more than two recall points in any class versus V6 on that half. Acceptance uses 0.75 on adjusted scores.

| FRH04, 23,088 parcels | Macro F1 | Accuracy | Recall for code 5 | Calls per parcel |
|---|---:|---:|---:|---:|
| V6 multi | 77.80% | 83.57% | 33.42% | 1.635 |
| V8 | 77.47% | 83.16% | 35.54% | 1.655 |

V8 consulted NDVI on 7,454 rows. Accepted coverage fell from 69.40% to 67.80%. V8 beats [V7](../results/router_v7_pilot.json) on overall macro F1 but falls short of V6 at slightly higher cost. FRH04 has informed prior experiments. Confirm any future promotion in another region. This evaluates parcel classification only.

With the V6 environment, run the following locally on CPU. Replace the input directories with private Sensors14–17, 06–08, 09–13 outputs and the verified V2 bundle in that order. Omit --prepare and --bundle to reuse a trusted matching cache. The pilot reused local V6/V7 probability files without embedded hashes. Newly prepared caches include the expert hashes.

```sh
python tools/router_v8.py --cache artifacts/router8 --prepare MULTI ARCHIVE ORIGINAL --bundle BUNDLE
python tools/router_v8.py --request request.json --bundle BUNDLE --policy artifacts/router8/v8-private.json
```

Keep caches, requests, predictions and policy files private. No public model release is authorized.

## [Maps04](../results/maps04_summary.json)

Against [Maps23](../results/maps23_summary.json), land mIoU rose from 81.89% to 82.46% and road IoU from 61.45% to 62.84%. Retain land epoch 5 for further checks. Drone epoch 4 regressed from 12.76% to 12.33% mAP and from 25.30% to 24.31% AP50. Keep Maps23 as the detection reference. [Vision10–12](VISION1012.md) investigates scale and false positives on a different crop protocol.

## [Champions01](../results/champions01_summary.json)

27 aggregate rows across 12 groups with seeds 42, 137 and 2026. Compare mean accuracy only against individual entries from the same group.

| Group | OpenAerialAI | Best reported individual |
|---|---:|---:|
| RESISC45 | 96.53% | 95.87% |
| EuroSAT | 98.87% | 98.45% |
| Spatial MS13 | 93.19% | 92.89% |
| Spatial RGB | 93.74% | 93.63% |

AID, MS13, MS6, spatial MS6 and UC Merced tie the single reported individual. Retain the simpler path where equivalent. BigEarthNet v2, burn and land have only individual entries. Small mean gains with three seeds do not establish superiority beyond these splits. See [protocol](CHAMPIONS.md). Both imported summaries are metrics exports. They cannot verify original checkpoints or independent run completion.
