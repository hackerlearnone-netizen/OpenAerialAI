"""Generate the Maps CPU and GPU Colab notebooks."""

import json

from build_dg import ROOT, build

if __name__ == "__main__":
    for train, name in ((False, "prepare"), (True, "queue")):
        (ROOT / "notebooks" / f"maps23_{name}.ipynb").write_text(
            json.dumps(build(train, maps23=True), indent=1) + "\n", encoding="utf-8"
        )
