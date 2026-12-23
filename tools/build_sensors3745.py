"""Generate the private Sensors37–45 notebooks without updating older notebooks."""

import json

from build_colab_renew2 import ROOT, build

if __name__ == "__main__":
    for train, stage in [(False, "prepare"), (True, "queue")]:
        (ROOT / "notebooks" / f"sensors37_45_{stage}.ipynb").write_text(
            json.dumps(build(train, frontier=True, advanced=True), indent=1) + "\n",
            encoding="utf8",
        )
