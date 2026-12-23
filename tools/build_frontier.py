"""Regenerate four private, self-contained notebooks."""

import json

from build_colab_renew2 import build as colab
from build_kaggle_renew2 import build as kaggle
from build_studies import ROOT

if __name__ == "__main__":
    for train, stage in [(False, "prepare"), (True, "queue")]:
        for prefix, nb in [
            ("kaggle_renew36", kaggle(train, "renew36")),
            ("sensors28_36", colab(train, True)),
        ]:
            (ROOT / "notebooks" / f"{prefix}_{stage}.ipynb").write_text(
                json.dumps(nb, indent=1) + "\n", encoding="utf8"
            )
