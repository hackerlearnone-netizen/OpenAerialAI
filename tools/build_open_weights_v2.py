"""Build v2 from private output folders or a previously extracted v2 ZIP."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "openaerialai-open-weights-v2"
SOURCE = ROOT / "releases/open-weights-v2"
DOCS = ["inference.py", "models.py", "requirements.txt", "README.md", "NOTICE", "manifest.json"]
LICENSES = ["CC-BY-4.0.txt", "CC0-1.0.txt", "Copernicus-Sentinel.pdf", "MIT-EuroSAT.txt", "MIT.txt"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def approved():
    with (ROOT / "results/weight_release_review.csv").open(encoding="utf8", newline="") as stream:
        rows = {r["reference"]: r for r in csv.DictReader(stream) if r["release_review"] in ("candidate", "head")}
    records = json.loads((SOURCE / "manifest.json").read_text(encoding="utf8"))["models"]
    if set(rows) != set(records) or len({r["sha256"] for r in records.values()}) != 100:
        raise ValueError("Unexpected selection")
    for key, r in records.items():
        if r["file"] != "weights/" + key + ".safetensors" or ".." in key:
            raise ValueError(key)
        if r["sha256"] != rows[key]["sha256"] or r["head_only"] != (rows[key]["release_review"] == "head"):
            raise ValueError(key)
    return records


def build(inputs, output):
    records = approved()
    wanted = {r["sha256"]: r["file"] for r in records.values()}
    sizes = {r["bytes"] for r in records.values()}
    paths = {}
    for folder in inputs:
        for p in folder.rglob("*.safetensors"):
            if p.name != "best.safetensors" and "weights" not in p.parts:
                continue
            if p.stat().st_size in sizes:
                sha = digest(p)
                if sha in wanted:
                    paths[wanted[sha]] = p
    if len(paths) != 100:
        raise ValueError(sorted(set(wanted.values()) - set(paths)))
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        archive = stage / (NAME + ".zip")
        paths["LICENSE"] = ROOT / "LICENSE"
        for name in DOCS + ["licenses/" + f for f in LICENSES]:
            paths[name] = SOURCE / name
        sums = []
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for name, path in sorted(paths.items()):
                data = path.read_bytes()
                if path.suffix not in (".pdf", ".safetensors"):
                    data = data.replace(b"\r\n", b"\n")
                sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
                z.writestr(NAME + "/" + name, data)
            z.writestr(NAME + "/SHA256SUMS", "".join(sums))
        with zipfile.ZipFile(archive) as z:
            z.extractall(stage)
        for line in sums:
            sha, name = line.rstrip().split("  ", 1)
            if digest(stage / NAME / name) != sha:
                raise ValueError(name)
        subprocess.run([sys.executable, "inference.py", "--check"], cwd=stage / NAME, check=True)
        sha = digest(archive)
        shutil.move(str(archive), str(output / archive.name))
        (output / (archive.name + ".sha256")).write_bytes(f"{sha}  {archive.name}\n".encode())
        print(sha, archive.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/ow2/dist")
    args = parser.parse_args()
    build(args.inputs, args.output)
