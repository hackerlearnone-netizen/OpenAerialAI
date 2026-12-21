"""Generate the Sensors CPU and GPU Colab notebooks."""

import json

from build_dg import ROOT, build

if __name__ == "__main__":
    for train, name in ((False, "prepare"), (True, "queue")):
        (ROOT / "notebooks" / f"sensors_{name}.ipynb").write_text(
            json.dumps(build(train, sensors=True), indent=1) + "\n", encoding="utf-8"
        )
