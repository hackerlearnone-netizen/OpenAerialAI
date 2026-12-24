"""Build private Kaggle CPU and TPU notebooks from one immutable snapshot."""

import base64
import hashlib
import json
import textwrap

from build_studies import ROOT, notebook, snapshot

PACKAGES = [
    "torch==2.8.0+cpu",
    "torchvision==0.23.0+cpu",
    "torch-xla[tpu]==2.8.0",
    "terratorch[geobenchv2]==1.2.17",
    "safetensors",
    "numpy<2.4",
    "transformers<5",
    "timm==1.0.22",
    "kornia",
    "pyarrow",
]
LAUNCH = r"""
import base64, hashlib, os, shutil, subprocess, sys, tempfile
from pathlib import Path

if not PRIVATE_AND_REVIEWED or not Path("/kaggle/working").is_dir():
    raise RuntimeError("Use a private Kaggle notebook, review data and weights and confirm settings")
if TRAIN:
    if MODE not in ("champions","full") or WORKERS not in (1,2) or not 5<=MINUTES<=600:
        raise ValueError("Invalid mode, workers, or time")
    (Path("/kaggle/working")/("burn-tpu-"+MODE)/"PAUSE").unlink(missing_ok=True)
    if not (list(Path("/dev").glob("accel[0-9]*")) or list(Path("/dev/vfio").glob("[0-9]*"))):
        raise RuntimeError("Select a local Kaggle TPU VM")
elif list(Path("/dev").glob("accel[0-9]*")) or Path("/dev/nvidia0").exists() or list(Path("/dev/vfio").glob("[0-9]*")):
    raise RuntimeError("Select CPU for preparation")

with tempfile.TemporaryDirectory(prefix="burn-tpu-") as temp:
    scratch=Path(temp)
    code=scratch/"source.zip"
    raw=base64.b64decode(PAYLOAD)
    if hashlib.sha256(raw).hexdigest()!=SOURCE:
        raise ValueError("Damaged notebook")
    code.write_bytes(raw)
    uv=shutil.which("uv")
    if not uv:
        subprocess.run([sys.executable,"-m","pip","install","--target",temp,"uv==0.11.19"],check=True)
        uv=str(scratch/"bin/uv")
    venv=scratch/"env"
    subprocess.run([uv,"venv","--python","3.12",str(venv)],check=True)
    python=str(venv/"bin/python")
    deps=PACKAGES if TRAIN else [PACKAGES[0],PACKAGES[1],"pyarrow","safetensors","numpy","pillow","scikit-learn","tifffile","requests","rasterio"]
    subprocess.run([uv,"pip","install","--python",python,"--index","https://download.pytorch.org/whl/cpu",
                    "--index-strategy","unsafe-best-match",*deps],check=True)
    env=dict(os.environ,PYTHONPATH=str(code),PYTHONUNBUFFERED="1",OMP_NUM_THREADS="1",
             HF_HUB_OFFLINE="1",WANDB_MODE="disabled",NO_ALBUMENTATIONS_UPDATE="1")
    if TRAIN:
        expr=f"from burn_tpu import queue; queue({SOURCE!r},{MODE!r},{MINUTES!r},{WORKERS!r},{RESUME!r})"
    else:
        expr=f"from burn_tpu import prepare,WORK,Path; prepare(WORK/'burn-tpu-cpu',Path({temp!r}),{SOURCE!r})"
    child=subprocess.Popen([python,"-u","-c",expr],env=env,start_new_session=True,
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    def stream():
        for line in child.stdout:
            print(line,end="",flush=True)
        return child.wait()
    try:
        status=stream()
    except KeyboardInterrupt:
        if TRAIN:
            folder=Path("/kaggle/working")/("burn-tpu-"+MODE)
            folder.mkdir(exist_ok=True)
            (folder/"PAUSE").touch()
            print("Waiting for safe checkpoint. Do not stop again.",flush=True)
            status=stream()
        else:
            child.terminate()
            child.wait()
            raise
    if status:
        raise RuntimeError(f"Private worker exited {status}. See traceback above.")
"""


def build(train, raw):
    intro = (
        "# GEO-Bench-2 Burn Scars • Private Kaggle "
        + ("TPU" if train else "CPU")
        + "\nInternet on. See docs/BURN_TPU_HE.md. Keep every output version private. "
    )
    settings = "PRIVATE_AND_REVIEWED = False\n"
    if train:
        intro += "Attach CPU output. For champions attach both Atlas checkpoints. For resume attach only the latest training part plus the original inputs. Save output after every pause."
        settings += 'MODE = "champions"  # evaluation only. Choose "full" for 16 trials + 5 repeats\nWORKERS = 2\nMINUTES = 240\nRESUME = False\n'
    else:
        intro += (
            "Select CPU. Save the completed preparation as private notebook output."
        )
    payload = "\n".join(
        f"    {line!r}" for line in textwrap.wrap(base64.b64encode(raw).decode(), 120)
    )
    code = f"TRAIN = {train!r}\nSOURCE = {hashlib.sha256(raw).hexdigest()!r}\nPACKAGES = {PACKAGES!r}\nPAYLOAD = (\n{payload}\n)\n"
    return notebook(intro, settings, code + LAUNCH)


if __name__ == "__main__":
    raw = snapshot(
        [ROOT / "src", ROOT / "experiments"],
        extra=("hl", "arena", "flagship", "burn_tpu"),
    )
    for train, name in ((False, "prepare"), (True, "queue")):
        (ROOT / "notebooks" / f"kaggle_burn_tpu_{name}.ipynb").write_text(
            json.dumps(build(train, raw), indent=1) + "\n", encoding="utf8"
        )
