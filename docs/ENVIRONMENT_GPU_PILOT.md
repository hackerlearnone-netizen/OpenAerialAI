# First real-imagery environmental GPU pilot — awaiting approval

This is a small environmental classification baseline, not a general aerial
image interpretation or object-location model. It does not extend the
original synthetic smoke test's scope or launch it automatically.

## Source and rights

- EuroSAT RGB, author-published version v2, DOI 10.5281/zenodo.7711810:
  https://zenodo.org/records/7711810
- Published file: EuroSAT_RGB.zip (94.7 MB per record), MD5
  f46e308c4d50d4bf32fedad2d3d62f3b. The MD5 is a file identity check, not a
  cryptographic proof of trust. Use only the author-published release.
- Patrick Helber, Benjamin Bischke, Andreas Dengel, Damian Borth.
  EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land
  Cover Classification, IEEE JSTARS (2019).
- Author repository explicitly states MIT for the dataset:
  https://github.com/phelber/EuroSAT
- Underlying Copernicus Sentinel data terms also apply:
  https://cds.climate.copernicus.eu/licences/ec-sentinel
- Confirm the exact license text, source years and attribution obligations
  before training or sharing derived material. No source archive, image,
  model weight or third-party data is bundled. A license finding is not a
  completed legal or data-use approval. No external images are fetched by
  the notebook.

## Fixed experiment

| Parameter | Value |
|---|---|
| Allowed classes | Forest, HerbaceousVegetation, SeaLake |
| Input | Original EuroSAT RGB only; selected images reduced to coarse 16 x 16 RGB views |
| Train, validation, test | 900, 180, 180 |
| Device | A single NVIDIA L4 or A100 in Colab, no CPU fallback |
| Model | Small convolutional scene classifier trained from scratch |
| Epoch limit | 4 |
| Time allowance | 240 seconds, checked between steps; not a hard interruption guarantee |
| Output | Own weights, epoch history, metrics, and run metadata |
| Downloads and uploads | None by the training code |
| Pretrained models | None |

Exact byte duplicates among the selected images are rejected across splits.
The internal hold-out is not a geography-separated independent evaluation.
No method is provided for raw/georeferenced or higher-resolution imagery,
other object classes, detection, or arbitrary images. No results, accuracy,
throughput or actual compute-unit charges have been measured.

## Before executing (separate approval required)

1. Review this specific proposal and the author-published license and
   Copernicus notice. Obtain explicit owner approval for this one experiment.
2. In Colab choose an L4 or A100 runtime; check actual GPU availability,
   compute-unit balance and the expected resource consumption in the UI.
3. Privately upload the trusted current repository ZIP and the original
   EuroSAT_RGB.zip obtained from the primary source. No secret tokens.
4. Open the GPU notebook. Its approval fields are blank by default. Fill
   them only after approval and set actual file paths. Dependencies are
   PyTorch and Pillow from the Colab runtime; no automatic installation,
   download or fallback. If absent or incompatible, stop and review.
5. Run the approved cells deliberately. After completion or interruption,
   review result files and Colab usage. Never resubmit automatically.

## Saving and interruptions

The code saves its own best and most recent completed-epoch weights
(`best.pt`, `last.pt`) and `history.json` after each completed epoch.
Results live in a new directory under the configured output root.
`/content` is temporary. If a persistent personal Drive directory has
already been mounted intentionally by the owner, the output root can be
changed to it before running. The notebook does not mount, sync or publish
anything on its own. This pilot does not resume automatically; a new run or
continuation will require separate review and approval. Treat checkpoint
files as trusted local artifacts; never load an unknown checkpoint.

Colab Pro+ documents continuous/background execution up to 24 hours,
subject to available compute units. Pro does not guarantee background
completion or a specific GPU. Kaggle committed notebook versions and Modal
detached jobs are alternatives for later reviewed work; the current GPU
pilot is Colab-specific and is neither scheduled nor detached.

References:
- https://research.google.com/colaboratory/faq.html
- https://www.kaggle.com/docs/notebooks
- https://modal.com/docs/cli/latest/run
- https://docs.pytorch.org/docs/stable/notes/cuda
