"""Generate self-contained notebooks from the same source snapshot."""

import json

from build_dg import ROOT, build

if __name__ == "__main__":
    for train, name in ((False, "prepare"), (True, "queue")):
        (ROOT / "notebooks" / f"arena_{name}.ipynb").write_text(
            json.dumps(build(train, arena=True), indent=1) + "\n", encoding="utf-8"
        )
