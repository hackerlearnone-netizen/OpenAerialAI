# Vision4 on Kaggle

[CPU preparation](../notebooks/kaggle_vision4_prepare.ipynb) · [Dual T4 queue](../notebooks/kaggle_vision4_queue.ipynb)

## Private execution

1. Import the preparation notebook with CPU and Internet enabled. It is independent of Vision3, Maps and Sensors. Review rights, privacy, provider quota and settings before setting `REVIEWED = True`. Run all. The default window is 180 minutes. Allow space for the 6.79 GB UAVDT image ZIP, annotations, scene tiles, weights and extracted crops. Download requests originate on Kaggle. The archives are removed after successful preparation.
2. Save the entire private output. Confirm `vision4-data/ready.json` exists before allocating GPUs. The CPU step checks hashes, saves each processed sequence, and attempts byte-range resume of interrupted downloads. A server that ignores ranges causes a full download restart.
3. Import the queue notebook with T4 x2. Attach the matching CPU output. Internet can be off. After reviewing the settings set `REVIEWED = True` and run all. Workers handle the following jobs independently. Each dependency runs on the same worker as its consumer.

| Lane | Automatic order |
| --- | --- |
| 0 | Search average → Re-ID GeM → appearance tracking → search dual → motion tracking |
| 1 | Re-ID average → hybrid tracking → search GeM → Re-ID dual |

4. The GPU default is 90 minutes per invocation. Both limits are cooperative. Disk operations, verification and checkpoints can extend the elapsed time. A single invocation may not finish all jobs. End idle sessions manually.
5. Interrupt once and wait for the pause messages. Rerun in place, or save all private output files before ending the session. In a new session attach the paused output for the same step in addition to the usual inputs and set `RESUME_FROM_PRIVATE_OUTPUT = True`. Keep the notebook version and training environment fixed. Only restore your own files. A hard shutdown may lose unsaved work. Training saves trainable weights, the best state, optimizer, RNG, example order and offset on cooperative pause and approximately every three minutes between updates. Feature extraction and scoring can restart. Completed jobs are verified and skipped.
6. Save all of `vision4-kaggle` privately. Check both lane records and `summary.json` and `weights.json`. Nine jobs with six epochs each yield 54 complete epoch snapshots and nine selected snapshots. The tracking heads depend on their recorded Re-ID encoders for appearance features. Keep these together with the CPU bank. Share reviewed aggregate metrics only.

## Pilot definitions

**Visual Search** measures same-class aerial scene retrieval on UC Merced. After resizing to 160 × 160 RGB, keep the first exact match within each class in seeded order and discard all copies of tiles shared by different classes. Reserve the last 40 distinct images per class for validation and test (20 each). The remainder, up to 60 per class, is used for training. Each evaluation split contains 210 queries and 210 gallery entries. The 21 classes are shared. This does not measure exact location matching.

**Vehicle Re-ID** measures within-video retrieval on UAVDT. Each eligible labeled vehicle track yields a first observation as query and three crops from at least 20 original frames later as gallery positives. IDs are scoped to each sequence. Other gallery tracks provide distractors. Crops use labeled boxes. This tests a short time gap under the same camera. Similarity alone cannot verify a vehicle's identity across cameras.

Both retrieval families adapt ResNet18 layer 4 and a 128-dimensional projection with cosine classification and a batch-hard ranking loss. The three pooling variants are average, generalized mean and concatenated average plus maximum. The galleries are disjoint from queries. Select on validation mAP, report test mAP and Rank-1 and Rank-5. The test `index.safetensors` stores embeddings, labels, gallery and query row numbers, top matches and cosine scores. Use `source_row` to address the CPU scene manifest. For Re-ID the columns of `sequence_frame_crop` are the numeric sequence code, original frame and crop row. Format the code as `M{code:04d}`.

**Tracking** learns adjacent-frame associations from labeled training tracks. Motion uses displacement, relative size and overlap. Appearance uses cosine similarity and embedding differences from the GeM Re-ID encoder. Hybrid combines geometry with the average-pooling encoder. The matching rule uses one-to-one assignment with a 0.5 score threshold. A missed observation can break a track. Validation and test use the archived FRCNN detections at confidence 0.5 or higher. Track IDs are temporary and local to one clip. Test frame IDs, boxes and assignments are in `tracks.json`. Select on validation IDF1. Report global one-to-one trajectory IDF1, ID precision and ID recall with box IoU of at least 0.5. No official ignore-region adjustment is made.

**UAVDT split** uses groups M02 and M06 for validation and M08, M10 and M13 for test, taking sequences with archived detections. Training uses only other groups without archived detections. Read every third frame from the central window of up to 240 frames per clip. Boxes smaller than three pixels on either axis are excluded. Data are split by sequence group before learning. These are exploratory protocols with one seed (42), without claims of official benchmark ranking or performance on new cameras.

## Query an existing index

Run with the repository's `src` and `experiments` on the Python path and the saved private directories available. This example looks up a new scene. For Re-ID use a cropped vehicle image, change the family to `reid` and use side 96.

```python
from pathlib import Path
from PIL import Image
import torch
from safetensors.torch import load_file
from hl.data import load
from vision4.data import rgb
from vision4.retrieval import Encoder, lookup

bank, out = Path("vision4-data"), Path("vision4-kaggle")
family, side = "search", 160
kind = load(out / "summary.json")[family]["selected"]
folder = out / family / kind
net = Encoder(bank, kind, load(folder / "fit.json")["config"]["classes"])
net.load_state_dict(load_file(str(folder / "best.safetensors")))
net.eval()
index = load_file(str(folder / "index.safetensors"))
g = index["gallery"]
with Image.open("query.jpg") as image, torch.no_grad():
    query = net(torch.from_numpy(rgb(image, side).copy())[None])
    ids, scores = lookup(query, index["embedding"][g], 5)
key = "source_row" if family == "search" else "sequence_frame_crop"
print(index[key][g[ids[0]]], scores[0])
```

## Sources and rights

Review [UC Merced Land Use](https://huggingface.co/datasets/torchgeo/ucmerced/tree/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a), [UAVDT benchmark and detection files](https://huggingface.co/datasets/vanthanh/UAVDT-Benchmark-M/tree/ad1cfbe161c183cfdee26f6c42c6fff6552a54dc) and [Torchvision ResNet18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth). Archive and model digests are pinned. Private Kaggle processing, training and downstream release rights require review. Do not redistribute footage, vehicle crops, indexes, trajectories or checkpoints without appropriate rights.

Rebuild the pair with `python tools/build_kaggle_vision4.py`. Run focused tests with `python -m pytest tests/test_vision4.py`.
