"""Rebuild both H-L notebooks without altering prior snapshots."""

import json

from build_dg import ROOT, build

if __name__ == "__main__":
    for train, name in ((False, "prepare"), (True, "queue")):
        (ROOT / "notebooks" / f"hl_{name}.ipynb").write_text(
            json.dumps(build(train, hl=True), indent=1) + "\n", encoding="utf-8"
        )
