"""Generate self-contained CPU and GPU Colab notebooks for the flagship panels."""

import base64
import hashlib
import json
import textwrap

from build_studies import ROOT, notebook, snapshot

LAUNCH = (
    """
import base64
import hashlib
import os
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
import tempfile
import venv

if not Path("/content").is_dir():
    raise RuntimeError("Open in Google Colab")
if SOURCE_AND_WEIGHT_REVIEW is not True:
    raise RuntimeError("Review benchmark data and weight sources, then set SOURCE_AND_WEIGHT_REVIEW = True")
import torch
if torch.cuda.is_available() != TRAIN:
    raise RuntimeError("GPU queue requires L4/A100; use a CPU runtime for preparation")
if TRAIN and not torch.cuda.is_bf16_supported():
    raise RuntimeError("Select an L4 or A100 with BF16 support")

from google.colab import drive
drive.mount("/content/drive")
root = Path(DRIVE_ROOT)
if not root.is_absolute() or not root.is_relative_to(Path("/content/drive/MyDrive")):
    raise ValueError("Use a private absolute path under /content/drive/MyDrive")
if TRACK not in PINS_BY_TRACK:
    raise ValueError("Select torchgeo or geobench2")
if TRACK == "torchgeo" and sys.version_info < (3, 12):
    raise RuntimeError("geo-eval-harness 0.5.0 needs a Colab Python 3.12+ runtime")
PINS = PINS_BY_TRACK[TRACK]

"""
    + (ROOT / "tools/flagship_launch.py").read_text(encoding="utf-8")
    + """
def execute(log):
"""
    + textwrap.indent(
        """env_dir = Path("/content/openaerialai-flagship-official-env") / TRACK
python = env_dir / "bin/python"
if not python.exists():
    venv.EnvBuilder(system_site_packages=True, with_pip=False).create(env_dir)
versions = {name: version(name) for name in ("torch", "torchvision")}
with tempfile.TemporaryDirectory(prefix="flagship-", dir="/content") as scratch:
    scratch = Path(scratch)
    constraints = scratch / "constraints.txt"
    constraints.write_text("".join(f"{name}=={v}\\n" for name, v in versions.items()), encoding="utf-8")
    subprocess.run([str(python), "-m", "pip", "install", "-q", "--disable-pip-version-check",
                    "--constraint", str(constraints), *PINS], check=True)
    probe = "from importlib.metadata import version; print(version('torch'), version('torchvision'))"
    installed = subprocess.check_output([str(python), "-c", probe], text=True).split()
    if installed != list(versions.values()):
        raise RuntimeError("Dependency setup changed the Colab PyTorch runtime")
    raw = base64.b64decode(PAYLOAD)
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise RuntimeError("Notebook source snapshot is damaged")
    code = scratch / "flagship.zip"
    code.write_bytes(raw)
    pause = scratch / "pause"
    env = dict(os.environ, PYTHONPATH=str(code), HL_PAUSE=str(pause), PYTHONUNBUFFERED="1")
    stage = "evaluate" if TRAIN else "prepare"
    command = [str(python), "-m", "flagship.official", stage, "--root", str(root), "--local", str(scratch),
               "--source", SOURCE, "--track", TRACK, "--minutes", str(MINUTES)]
    if TRAIN:
        command += ["--run-id", RUN_ID]
    print("Private output:", root, flush=True)
    run_logged(command, env, scratch, pause, log)
""",
        "    ",
    )
    + """
launch_logged(root, TRACK, "evaluate" if TRAIN else "prepare", RUN_ID if TRAIN else None, execute)
"""
)


def build(train, raw):
    common = """DRIVE_ROOT = "/content/drive/MyDrive/OpenAerialAI/flagship-v1" # @param {type:"string"}
TRACK = "torchgeo" # @param ["torchgeo", "geobench2"]
SOURCE_AND_WEIGHT_REVIEW = False # @param {type:"boolean"}
"""
    if train:
        intro = (
            "# OpenAerialAI flagship | Official benchmarks on GPU\n"
            "Select L4 or A100 and use the same Drive and TRACK as CPU preparation. "
            "TorchGeo runs the official EuroSAT RGB linear probe. GEO-Bench-2 runs Burn Scars "
            "validation HPO and five test repeats. Only the project models run on GPU. "
            "Published scores are read from pinned CSV tables. Resume with the same settings.\n"
        )
        settings = (
            common
            + """RUN_ID = "flagship-official01" # @param {type:"string"}
MINUTES = 75 # @param {type:"integer"}
"""
        )
    else:
        intro = (
            "# OpenAerialAI flagship | Official benchmark preparation on CPU\n"
            "Select CPU. Review the sources in docs/FLAGSHIP_RUN_HE.md. "
            "Run once with TRACK=torchgeo and once with TRACK=geobench2. "
            "Wait for `Official benchmark preparation complete` before the matching GPU run.\n"
        )
        settings = common + 'MINUTES = 120 # @param {type:"integer"}\n'
    pins = {
        "torchgeo": ["geo-eval-harness==0.5.0", "transformers==5.24.1"],
        "geobench2": (
            ["terratorch[geobenchv2]==1.2.17"] if train else ["safetensors==0.8.0"]
        ),
    }
    payload = "\n".join(
        f"    {line!r}" for line in textwrap.wrap(base64.b64encode(raw).decode(), 120)
    )
    code = f"TRAIN = {train!r}\nPINS_BY_TRACK = {pins!r}\nSOURCE = {hashlib.sha256(raw).hexdigest()!r}\n"
    return notebook(
        intro,
        "# @title Private settings\n" + settings,
        code + f"PAYLOAD = (\n{payload}\n)\n" + LAUNCH,
    )


if __name__ == "__main__":
    raw = snapshot(
        [ROOT / "src", ROOT / "experiments"], extra=("hl", "arena", "flagship")
    )
    for train, name in ((False, "prepare"), (True, "queue")):
        path = ROOT / "notebooks" / f"flagship_{name}.ipynb"
        path.write_text(
            json.dumps(build(train, raw), indent=1) + "\n", encoding="utf-8"
        )
