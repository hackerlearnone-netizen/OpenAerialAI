# Portable first training — v0.11.0

All four original CPU launch paths use the same fixed synthetic classifier in
`src/openaerialai/synthetic_training.py`. These CPU routes do not implement real-image training or GPU acceleration. A separate [Colab environment GPU pilot](ENVIRONMENT_GPU_PILOT.md) is available only after its own approval. A completed test proves the training/reporting
path, not remote-sensing accuracy. No launch path has been executed yet.

| Environment | Entry point | Requirements | Output |
|---|---|---|---|
| Colab | [notebook](../notebooks/colab_first_training.ipynb) | CPU runtime; trusted repo ZIP or unpacked source | /content/artifacts |
| Kaggle | [notebook](../notebooks/kaggle_first_training.ipynb) | CPU notebook; private trusted source ZIP/input | /kaggle/working/artifacts |
| Local | openaerialai-local | Python 3.11+, local installation | artifacts/ |
| Modal | openaerialai-modal | Optional SDK 1.7.0; authorized Modal workspace | artifacts/ |

## Recommended first environment

Use a standard CPU runtime in Colab or Kaggle, where you already have access.
There is no GPU code in this specific experiment. Avoid using a GPU runtime
or consuming the separate Modal credits unnecessarily. Colab/Kaggle
availability, session lifetimes and billing are governed by their own rules;
the notebook does not promise free or unlimited service. The Modal
proposal remains available unchanged for an independently approved run.

A different sign-in email for Modal does not affect the project. Billing and
provider authorization remain with the user's intended workspace. Never
commit tokens or paste credentials in a notebook.

## Private source and results

Download the repository ZIP yourself from the private GitHub repository.
For Colab, open the notebook and use the Files pane to upload the trusted ZIP.
For Kaggle, keep the notebook and attached source input private. Set the actual
source path in the settings cell. The notebooks import the package directly
from a ZIP or source directory; no GitHub token, clone, package download, or
external training data is required. Review code before executing.

Both notebooks start with the approval and approval reference blank. Filling
the inputs is appropriate only after actual project-owner approval. Do not
run all cells automatically or rerun a failed experiment without asking.
The notebooks never upload artifacts; manually download their JSON reports
before the temporary session expires.

## Outputs

Each chosen provider creates a new run directory, with a proposal, report,
and status. The report uses the same schema, fixed data splits and training
algorithm across providers. Only the execution metadata differs. The mock
test inputs are artificial non-spatial summaries.

## References

- Colab FAQ: https://research.google.com/colaboratory/faq.html
- Kaggle Notebooks: https://www.kaggle.com/docs/notebooks
- Modal proposal and cost assumptions: [FIRST_TRAINING.md](FIRST_TRAINING.md)

Future real-data or GPU experiments need their own source review, cost
proposal and explicit approval. Neither provider-specific login credentials
nor automated deployment is part of this repository.
