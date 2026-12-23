"""Build standalone private Kaggle jobs."""

import json

from build_kaggle_renew2 import ROOT, build

if __name__ == "__main__":
    for train, stage in [(False, "prepare"), (True, "queue")]:
        nb = build(train, "renew711")
        (ROOT / "notebooks" / f"kaggle_renew711_{stage}.ipynb").write_text(
            json.dumps(nb, indent=1) + "\n", encoding="utf8"
        )
