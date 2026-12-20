"""Generate two self-contained Colab notebooks. Run from this repository with Python 3.11+."""
import base64
import hashlib
import io
import json
from pathlib import Path
import textwrap
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]

CPU = '''# @title 1. Prepare a private Drive cache on CPU only
APPROVED_ACTION = "" # @param {type:"string"}
SOURCE_AND_WEIGHT_REVIEW = False # @param {type:"boolean"}
'''
GPU = '''# @title 1. Select a single GPU and a reviewed experiment
PLAN = "dino" # @param ["dino","duo","all","mobile","terra"]
INCLUDE_FULL = False # @param {type:"boolean"}
GPU = "L4" # @param ["L4","T4","A100","G4","H100","B200"]
RUN_ID = "rgb01" # @param {type:"string"}
MINUTES = 60 # @param {type:"integer"}
UNITS_PER_HOUR = 0.0 # @param {type:"number"}
AVAILABLE_UNITS = 0.0 # @param {type:"number"}
APPROVED_UNITS = 0.0 # @param {type:"number"}
APPROVED_ACTION = "" # @param {type:"string"}
SOURCE_AND_WEIGHT_REVIEW = False # @param {type:"boolean"}
DISCONNECT_AFTER = True # @param {type:"boolean"}
'''
START = '''# @title 2. Verify and run once
import base64, hashlib, json, math, os, re, subprocess, sys, tempfile, time, zipfile
from importlib.metadata import version
from pathlib import Path
started = time.monotonic()
'''
VERIFY = '''if SOURCE_AND_WEIGHT_REVIEW is not True:
    raise PermissionError("Review the sources, dependencies, storage and exact experiment first.")
if TRAIN:
    if PLAN not in ("dino","duo","all","mobile","terra") or type(INCLUDE_FULL) is not bool:
        raise ValueError("Choose a listed plan.")
    if APPROVED_ACTION != PLAN + ("+full" if INCLUDE_FULL else ""):
        raise PermissionError("Enter the exact approved plan and +full if selected.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", RUN_ID):
        raise ValueError("Use a short letters/digits/hyphen/underscore run ID.")
    if type(MINUTES) is not int or not 5 <= MINUTES <= 105:
        raise ValueError("Allow 5 to 105 minutes from starting this cell.")
    if (any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0
            for v in (UNITS_PER_HOUR, AVAILABLE_UNITS, APPROVED_UNITS))
            or not UNITS_PER_HOUR*MINUTES/60 <= APPROVED_UNITS <= AVAILABLE_UNITS):
        raise ValueError("Check your live balance, rate and approved allowance.")
    if GPU == "B200" and not DISCONNECT_AFTER:
        raise ValueError("Keep automatic disconnect enabled for the B200 window.")
elif APPROVED_ACTION != "prepare":
    raise PermissionError("Enter prepare after review.")
if not Path("/content").is_dir() or sys.version_info < (3,11):
    raise RuntimeError("Use a fresh Colab Python 3.11+ runtime.")
import torch
if TRAIN:
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Choose a single accelerator.")
    print("Allocated device", torch.cuda.get_device_name(0))
elif torch.cuda.is_available():
    raise RuntimeError("Switch to CPU before preparing the cache.")
deadline = started + (MINUTES*60 if TRAIN else 3600)
def remaining():
    left = deadline-time.monotonic()
    if left < 1:
        raise TimeoutError("Time budget exhausted.")
    return left
'''
BODY = '''from google.colab import drive, runtime
def execute():
    work = Path(tempfile.mkdtemp(prefix="adapt-", dir="/content"))
    source = work / "source.zip"
    source.write_bytes(base64.b64decode(PAYLOAD, validate=True))
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("Damaged source snapshot.")
    env = {k:v for k,v in os.environ.items() if not k.startswith("PIP_")}
    env.update(PYTHONPATH=str(source), PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled",
               PIP_CONFIG_FILE=os.devnull, HF_HUB_DISABLE_TELEMETRY="1")
    if TRAIN:
        sys.path.insert(0, str(source))
        from openaerialai.adaptation import gpu_matches
        if not gpu_matches(GPU, torch.cuda.get_device_name(0)):
            raise RuntimeError("Allocated GPU differs from the reviewed choice.")
    drive.mount("/content/drive")
    root = Path("/content/drive/MyDrive/OpenAerialAI/adaptation-v1")
    if TRAIN and not (root/"cache/ready.json").is_file():
        raise RuntimeError("Run the CPU notebook and let Drive finish syncing first.")
    if not TRAIN and (root/"cache/ready.json").is_file():
        print("Existing cache found. No new downloads.", root)
        return
    versions = {n:version(n) for n in ("torch","torchvision")}
    constraints = work / "cuda.txt"
    constraints.write_text("".join(f"{n}=={v}\\n" for n,v in versions.items()))
    venv = work/"venv"
    python = str(venv/"bin/python")
    def run(cmd, **kwargs):
        subprocess.run(cmd, env=env, check=True, timeout=remaining(), **kwargs)
    run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)])
    run([python, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-input",
         "--index-url", "https://pypi.org/simple", "--constraint", str(constraints), *PINS])
    args = dict(root=str(root), scratch=str(work/"local"), deadline=deadline-25,
                approval=APPROVED_ACTION, versions=versions)
    if TRAIN:
        args.update(plan=PLAN, include_full=INCLUDE_FULL, run_id=RUN_ID, expected_gpu=GPU)
    print("Private output folder", root, flush=True)
    run([python, "-c", CHILD], input=json.dumps(args), text=True)
try:
    execute()
finally:
    try:
        if Path("/content/drive/MyDrive").is_dir():
            drive.flush_and_unmount()
    finally:
        print("Elapsed minutes", round((time.monotonic()-started)/60, 2), flush=True)
        if TRAIN and DISCONNECT_AFTER:
            runtime.unassign()
'''
CHILD = '''from pathlib import Path
from importlib.metadata import version
import json, sys
args = json.load(sys.stdin)
expected = args.pop("versions")
if any(version(k) != v for k,v in {**expected, "transformers":"5.24.1", "safetensors":"0.8.0"}.items()):
    raise RuntimeError("Unexpected runtime.")
for field in ("root","scratch"):
    args[field] = Path(args[field])
if "plan" in args:
    from openaerialai.adaptation.train import train
    train(**args)
else:
    from openaerialai.adaptation.cache import prepare
    prepare(**args)
'''


def build(train):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for f in sorted((ROOT/"src/openaerialai").rglob("*.py")):
            name = f.relative_to(ROOT/"src").as_posix()
            z.writestr(zipfile.ZipInfo(name), f.read_text(encoding="utf-8").encode(), compress_type=zipfile.ZIP_DEFLATED)
    raw = data.getvalue()
    pins = tomllib.loads((ROOT/"pyproject.toml").read_text())["project"]["optional-dependencies"]["colab"]
    payload = textwrap.wrap(base64.b64encode(raw).decode(), 120)
    code = START + f"TRAIN = {train}\n" + VERIFY
    code += f"PINS = {pins!r}\nSOURCE_SHA = '{hashlib.sha256(raw).hexdigest()}'\nCHILD = {CHILD!r}\n"
    code += "PAYLOAD = (\n" + "".join(f'    "{line}"\n' for line in payload) + ")\n" + BODY
    title = ("# 2 · GPU adaptation | Start with L4\\nUse a dedicated runtime. Read docs/ADAPTATION.md. "
             "After review type the PLAN name in APPROVED_ACTION, adding +full when selected. "
             "Enter the actual rate, balance and approved units. Run both cells. Completed trials persist "
             "on Drive. By default this session disconnects on success or error. Verify termination manually."
             if train else "# 1 · CPU preparation | No GPU\\nRead docs/ADAPTATION.md. After review, enter prepare "
             "in APPROVED_ACTION. Run both cells. Allow access to your private Drive. This stores fixed RGB "
             "tiles and the three verified weights under MyDrive/OpenAerialAI/adaptation-v1/cache. "
             "Wait for successful completion before switching runtimes.").replace("\\n", "\n")
    cells = []
    for i, s in enumerate([title, GPU if train else CPU, code]):
        cell = dict(cell_type="code" if i else "markdown", id=f"adapt-{i}", source=s.splitlines(True), metadata={})
        if i:
            compile(s, "adaptation", "exec")
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)
    return dict(nbformat=4, nbformat_minor=5, cells=cells, metadata=dict(
        kernelspec={"name":"python3","display_name":"Python 3"}))


if __name__ == "__main__":
    for train, filename in enumerate(["01_prepare_cpu", "02_train_gpu"]):
        path = ROOT / "notebooks" / f"adapt_{filename}.ipynb"
        path.write_text(json.dumps(build(bool(train)), indent=1)+"\n", encoding="utf-8")
