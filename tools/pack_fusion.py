"""Bundle only Vision3 private fusion parents and pinned public input receipts."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def pack(cpu, gpu, output):
    ready = json.loads((cpu / "ready.json").read_bytes())
    receipts = {k: v for k, v in ready["receipts"].items() if "sen1floods11" in k}
    if len(receipts) != 1296:
        raise ValueError("Expected the full Vision3 Sen1Floods11 receipt")
    data = {"sources.json": json.dumps(receipts, sort_keys=True).encode()}
    for name in ("gated", "sar", "optical"):
        folder = gpu / "fusion" / name
        blob = (folder / "best.safetensors").read_bytes()
        if (
            hashlib.sha256(blob).hexdigest()
            != json.loads((folder / "fit.json").read_bytes())["sha"]
        ):
            raise ValueError("Changed checkpoint " + name)
        data[name + ".safetensors"] = blob
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", ZIP_DEFLATED) as z:
        for key, blob in data.items():
            z.writestr(key, blob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("gpu", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/fsp-private/fusion-private.zip")
    )
    args = parser.parse_args()
    pack(args.cpu, args.gpu, args.output)
