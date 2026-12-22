# Router V9 and Model Registry V2

[Vision13, 16 and 17 run guide](VISION131617.md)

The goal is coverage of diverse sensor types. V9 dispatches by declared channel order, shape, source and task compatibility. It groups independent results under the scene ID. It does not infer sensor identity from pixels, georegister scenes or blend unrelated label spaces. V6 remains the default sensor cascade. V8 remains a parcel experiment.

## Private registry

Run from the repository root with src and experiments on PYTHONPATH. Use torch, torchvision, safetensors and the existing sensor environment. Keep all files under ignored artifacts. Read only trusted local run outputs. Replace uppercase placeholders with paths and omit missing optional groups.

```sh
python tools/model_registry_v2.py --bundle SENSOR_BUNDLE --vision VISION1012_OUTPUT VISION131617_OUTPUT --vision3 VISION3_OUTPUT --land MAPS23_LAND_BEST
python tools/router_v9.py request.json --bank BASE_DIRECTORY --out artifacts/scene-review
```

The first command verifies the sensor shortlist against the V2 manifest. Detector inputs are complete private GPU output directories with weights.json, fit metadata and all epochs. Registry V2 checks those digests, records parent and selected epoch and shortlists up to three detectors by Vision3 validation small AP50. The router uses the top one. Test scores are excluded from selection. Local hashes check consistency with the trusted run exports. Rebuild after moving files. The default registry is `artifacts/registry-v2.json`. The new Kaggle queue also writes a standalone detector-only registry. Pass its path to `--registry` with the output tree intact.

Maps23 land and Vision3b change/difference and fusion/gated use the historical digests. Maps04 metrics alone cannot verify a local checkpoint. The base directory for RGB detection contains the pinned Faster R-CNN COCO initialization from the CPU bank. Land also needs the pinned Maps ResNet18 initialization. Sensor-only requests omit --bank. Registry files contain local paths and remain private.

## Inputs and outputs

Use a JSON request with paths relative to it, NCHW arrays and unique IDs per stream. An example for a private RGB image batch follows.

```json
{"streams":[{"channels":"R,G,B","path":"rgb.npy","ids":["site-1"]}]}
```

| Input | How it runs |
|---|---|
| Byte RGB, R,G,B | Available land cover and detection together. Optional tasks array selects land or detection. Land gives masks and area fractions. Detection uses sliding windows above 768 pixels on the long side, with one-based labels and original pixel coordinates. |
| R1,G1,B1,R2,G2,B2 | Change masks on aligned byte RGB pairs at 512 square |
| VV,VH,B4,B3,B2,B8 | Flood masks on aligned Vision3 SAR and optical grids at 512 square. SAR dB clipped to [-35,5] then scaled to [0,1]. Optical reflectance divided by 10000 and clipped to [0,1]. |
| VV,VH or gray8 | Prepared EuroSAT-SAR or thermal classification inputs |
| NDVI | Prepared crop or BreizhCrops time series. Declare the correct source. |
| B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12 | Prepared multi-band BreizhCrops series |
| dx,dy,dz,radius_scaled,height_scaled | Prepared LiDAR point features |

Both paired modes require `"aligned":true`. The caller must check registration and valid pixels. Use the exact sensor shapes and sources in the private registry. Use the same ID across streams only for the same entity. The output directory must be new. Keep scenes.json, masks and all weights private. Sensor scores and detection confidences are model outputs. They do not establish reliability on an unseen instrument.

## Extending coverage

For a new instrument define its units, channel order, geometry, normalization and quality checks before registering experts. Add a compatible input adapter, a validation protocol, a verified checkpoint and rejection tests for wrong layouts. Hyperspectral cubes, raw point clouds, depth maps and arbitrary radar polarizations still require dedicated adapters and evaluation. A recognized sensor alone does not imply all tasks are supported. RGB scene classification with a separate scene classifier remains future work.
