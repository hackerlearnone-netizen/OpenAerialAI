# Router V6 experimental multi-family inference

[Router](../tools/router_v6.py) · [Validation shortlists](../tools/route_prepared.py) · [Pilot metrics](../results/router_v6_pilot.json)

The first stage selects experts for prepared inputs. Each incoming stream specifies a channel convention and a list of unique string IDs. Provide one batch per representation. The router checks compatibility with the [v2 manifest](../releases/open-weights-v2/manifest.json), selects up to three complete experts for each supported representation and evaluates them in validation order. Missing or contradictory metadata stops the request. A reliable source and correct preparation are required. The router cannot infer modality from arbitrary images, register scenes or verify that an ID represents the same parcel across streams.

## Run locally

Use the v2 Python environment and a private extracted v2 folder containing weights. The router reads inference code from this checkout. No downloads, uploads or training occur. Paths in the JSON file are relative to its directory. Arrays are batched numeric NPY files in the [v2 input conventions](../releases/open-weights-v2/README.md).

```json
{
  "streams": [
    {"path": "radar.npy", "channels": "VV,VH", "ids": ["scene-1", "scene-2"]},
    {"path": "thermal.npy", "channels": "gray8", "ids": ["scene-1", "scene-2"]}
  ]
}
```

```sh
python tools/router_v6.py request.json --bundle PATH_TO_V2 --workers 2
```

For local planning without weights run `python tools/route_prepared.py radar.npy --channels VV,VH`. Two independent outputs are retained for radar and thermal, even for identical IDs. The scores describe different tasks. Thermal presence is multi-label. It provides no boxes.

| channels | source | format | validation protocol |
|---|---|---|---|
| VV,VH | EuroSAT-SAR | 2 × 64 × 64 | Sensors07 geographic accuracy |
| gray8 | HIT-UAV | 1 × 256 × 320 | Sensors04 minimum validation loss |
| NDVI | Crop | 1 × 46 | Sensors13 macro F1 |
| NDVI | BreizhCrops | 1 × 46 | Sensors08 accuracy |
| B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12 | BreizhCrops | 10 × 25 | Sensors14 regional macro F1 |
| dx,dy,dz,radius_scaled,height_scaled | 3DEP | 5 × 96 | Sensors16 macro F1 |

For NDVI, set the JSON field `source` to Crop or BreizhCrops explicitly. The other inputs have unique channel and shape combinations. Unsupported streams, including ordinary RGB, fail validation. Multiple streams can run concurrently with `--workers`. Its default is one. In a family, `--limit` caps expert calls per row at one, two or three (default three). The shortlist ranks architectures by mean validation performance across 42, 137 and 2026 within a fixed protocol and uses seed 42 for inference. Frozen heads requiring external encoders are excluded.

The first model scores the full batch. Each subsequent model handles only rows still uncertain. Predictions are averaged over the models actually called per row. Confidence is the largest softmax score, or the smallest binary decision confidence across thermal labels. The experimental `--threshold` default is 0.75 and has not been calibrated across sensors. Treat rows with `accepted=false` as abstentions. No distribution-shift detector has been validated here.

## Optional combination

For a ten-band parcel stream, add `--derive-ndvi --fuse`. The first flag derives a 46-step series from B8 and B4 at 25 dates using the Sensors08 interpolation. The second averages the two seven-class probability vectors with equal family weights. These representations share a source. They are correlated. If supplying two prepared streams instead, omit derivation and use consistent parcel IDs including observation season. Fusion uses only the intersection, verifies label order and abstains if leaders disagree or either result is uncertain. Separate outputs remain available.

## FRH04 pilot

Run `python tools/evaluate_router_v6.py PATH_TO_SENSORS1417_DATA PATH_TO_SENSORS68_DATA PATH_TO_SENSORS913_DATA PATH_TO_V2` with the verified private CPU exports. The evaluation checks the original training and validation representations for the NDVI expert against Sensors13 ten-band inputs and labels. It removes 568 exact ten-band overlaps from 23,656 FRH04 examples. There are 23,088 remaining parcels. This filter does not rule out near duplicates or prove geographical independence of the NDVI training data. The region was used in previous studies. This is an exploratory comparison on one split and one seed.

| Method | Accuracy | Macro F1 | Mean expert calls |
|---|---:|---:|---:|
| Ten-band TCN | 83.21% | 76.78% | 1 |
| Always average three ten-band experts | 83.57% | 77.79% | 3 |
| Adaptive ten-band experts | 83.57% | 77.80% | 1.635 |
| NDVI Transformer | 59.10% | 55.29% | 1 |
| Equal family average | 81.31% | 75.58% | 2.635 |

The table scores every row including abstentions. Adaptive routing used about 45.5% fewer row-level calls than always using three, with nearly identical scores. Runtime savings were not measured. Keep fusion opt-in. On accepted rows alone, adaptive routing covered 69.40% with 95.68% accuracy. Combined agreement covered only 27.71% with 98.70% accuracy. At the same count of 6,397 most confident ten-band rows, accuracy was 99.80% and seven-class macro F1 was 57.01%, compared with 70.66% for agreement. These subsets contain different examples. The matched count is a retrospective diagnostic. Test class coverage and thresholds independently before deployment.
