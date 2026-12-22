"""Build a deterministic v1 archive from reviewed safetensors only."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "openaerialai-open-weights-v1"
SOURCE = ROOT / "releases/open-weights-v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def approved():
    with (ROOT / "results/weight_release_review.csv").open(encoding="utf8", newline="") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if row["release_review"] == "candidate" and row["local_sha256"] == "matched"
            and row["base_family"] == "own" and row["training_source"] in ("EuroSAT-SAR", "HIT-UAV", "Crop")
        ]
    if Counter(r["training_source"] for r in rows) != {"EuroSAT-SAR": 12, "HIT-UAV": 15, "Crop": 15}:
        raise ValueError("Unexpected v1 selection")
    return {r["reference"]: r for r in rows}


def build(inputs, output):
    records = json.loads((SOURCE / "manifest.json").read_text(encoding="utf8"))["models"]
    selected = approved()
    if set(selected) != set(records):
        raise ValueError("Manifest differs from v1 review")
    files = {"LICENSE": (ROOT / "LICENSE").read_bytes(), "models.py": (ROOT / "experiments/sensors/models.py").read_bytes()}
    for name in ("README.md", "NOTICE", "manifest.json", "inference.py", "requirements.txt"):
        files[name] = (SOURCE / name).read_bytes()
    for path in (SOURCE / "licenses").iterdir():
        if path.suffix in (".txt", ".pdf"):
            files["licenses/" + path.name] = path.read_bytes()
    wanted = {r["sha256"] for r in selected.values()}
    matched = {}
    for folder in inputs:
        for path in folder.rglob("*.safetensors"):
            if path.stat().st_size > 5_000_000:
                continue
            data = path.read_bytes()
            digest = sha(data)
            if digest in wanted:
                matched[digest] = data
    for key, row in selected.items():
        item = records[key]
        if item["sha256"] != row["sha256"] or item["file"] != "weights/" + key + ".safetensors":
            raise ValueError(key)
        if row["sha256"] not in matched:
            raise FileNotFoundError(key)
        files[item["file"]] = matched[row["sha256"]]
    for name, data in files.items():
        if not name.endswith((".safetensors", ".pdf")):
            files[name] = data.replace(b"\r\n", b"\n")
    files["SHA256SUMS"] = "".join(f"{sha(files[n])}  {n}\n" for n in sorted(files)).encode()
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output) as stage:
        archive = Path(stage) / (NAME + ".zip")
        with zipfile.ZipFile(archive, "w") as z:
            for name, data in sorted(files.items()):
                z.writestr(zipfile.ZipInfo(NAME + "/" + name), data, compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(archive) as z:
            z.extractall(stage)
        subprocess.run([sys.executable, "inference.py", "--check"], cwd=Path(stage) / NAME, check=True)
        digest = sha(archive.read_bytes())
        archive.replace(output / archive.name)
        (output / (archive.name + ".sha256")).write_bytes(f"{digest}  {archive.name}\n".encode())
        print(digest, archive.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/ow1/dist")
    args = parser.parse_args()
    build(args.inputs, args.output)
