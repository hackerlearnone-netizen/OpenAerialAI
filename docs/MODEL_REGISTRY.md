# Model registry

For public weights, use the [Open Weights v2 manifest](../releases/open-weights-v2/manifest.json) and [download instructions](../releases/open-weights-v2/README.md). The historical catalog records private training origins. The release manifest determines which exact files are available publicly.

The [release review](WEIGHT_RELEASE.md) covers this catalog plus Sensors09, Vision3b and Vision4b. Join the [review table](../results/weight_release_review.csv) on reference and SHA-256. A matching digest establishes file identity only.

The [public catalog](../results/model_registry.json) lists 190 private checkpoint references from ten published Sensors and Maps reports. Each entry links to the original report by repository path and identifies the study, task, digest and available aggregate test metrics. These are references, not downloadable weights. Some studies retain an earlier checkpoint. The count does not imply 190 distinct models. Raw scores from different splits or metrics should never be used as a common ranking. Build it with `python tools/build_sensor_registry.py`.

The [Sensors18–22 queue](SENSORS1822.md) produces a separate private `registry.json` alongside its trained files. It includes all 45 selected experts, validation leaders by task, epoch, training configuration, data and code identifiers, labels, preprocessing statistics and 15 per-seed Router V5 policies. The highest validation checkpoint is a candidate for review. No model is automatically approved for production. Only use a registry from a trusted run.

## Load a specialist and its router

Make `src` and `experiments` available on the Python path. Use the same source revision and the matching private output folders. Inputs below are tensors prepared by the CPU stage, before channel normalization. The registry loader verifies the selected model SHA-256, constructs the architecture, applies the recorded normalization and returns a model in evaluation mode.

```python
from pathlib import Path
import torch
from hl.data import load
from openaerialai.tracks.prepare import read
from sensors1822.registry import restore, predict_router

bank = Path("sensors1822-data")
out = Path("sensors1822-kaggle")
task = "sar"
info = load(bank / "ready.json")["tasks"][task]
x, y = read(bank / task, "test", info["files"]["test"])
leader = load(out / "registry.json")["validation_leaders"][task]
net = restore(out, leader)
with torch.no_grad():
    logits = net(x[:4])
probability, accepted = predict_router(
    out, "42/sar", x[:4], info["domains"]["test"][:4]
)
usable = accepted & (y[:4] != 255)
```

For classification, probabilities have shape batch by classes. For radar maps, the last two dimensions are height and width. Pass one source name per example. Unseen names use the pooled calibration policy. The example applies the reference validity mask for evaluation. For new imagery the caller must provide equivalent preprocessing and missing-data handling. The loader supports this generation of models only. Historical checkpoints require their original architectures and preparation code.
