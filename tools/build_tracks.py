"""Bundle immutable sources into CPU, independent L4, pilot and B200 Colab jobs."""

import base64
import hashlib
import io
import json
import textwrap
import tomllib
import zipfile

from build_adaptation import ROOT, START, VERIFY, BODY

JOBS = {
    "prepare": (
        "CPU",
        100,
        "Choose AB for the two L4 jobs. ABC also prepares the larger C cache. Type prepare- followed by the selected scope.",
    ),
    "A": (
        "L4",
        90,
        "RGB replay, combinations, conditional routing and optional LoRA sweep. Type A-sweep or A-replay.",
    ),
    "B": ("L4", 75, "Train three spectral experts and a matched visible CNN control. Type B."),
    "C_pilot": (
        "L4",
        30,
        "Check the full fusion pipeline using 12 steps. Pilot updates are discarded. Type C_pilot.",
    ),
    "C_large": (
        "B200",
        105,
        "Only after a matching L4 pilot and explicit new approval. Type C_large. Check time left before launch.",
    ),
}
SETTINGS = """APPROVED_ACTION = "" # @param {type:"string"}
SOURCE_AND_WEIGHT_REVIEW = False # @param {type:"boolean"}
"""
BUDGET = """RUN_ID = "study01" # @param {type:"string"}
UNITS_PER_HOUR = 0.0 # @param {type:"number"}
AVAILABLE_UNITS = 0.0 # @param {type:"number"}
APPROVED_UNITS = 0.0 # @param {type:"number"}
"""
GUARD = """if SOURCE_AND_WEIGHT_REVIEW is not True:
    raise PermissionError("Review the sources, Drive storage and exact mode first.")
if JOB == "prepare":
    if SCOPE not in ("A","B","AB","ABC","C"):
        raise ValueError("Invalid selection.")
    expected = "prepare-"+SCOPE
elif JOB == "A":
    expected = "A-sweep" if SWEEP else "A-replay"
else:
    expected = JOB
if APPROVED_ACTION != expected:
    raise PermissionError("Confirm the displayed experiment in a private copy.")
if TRAIN:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}",RUN_ID):
        raise ValueError("Invalid run ID.")
    if type(MINUTES) is not int or not 5 <= MINUTES <= 105:
        raise ValueError("Set a budget of 5 to 105 minutes.")
    if (any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0
            for v in (UNITS_PER_HOUR,AVAILABLE_UNITS,APPROVED_UNITS))
            or not UNITS_PER_HOUR*MINUTES/60 <= APPROVED_UNITS <= AVAILABLE_UNITS):
        raise ValueError("Review your live rate, total allowance and balance.")
"""
CHILD = """from pathlib import Path
from importlib.metadata import version
import json,sys
a = json.load(sys.stdin)
expected = a.pop("versions")
if any(version(k)!=v for k,v in {**expected,"transformers":"5.24.1","safetensors":"0.8.0"}.items()):
    raise RuntimeError("Unexpected runtime.")
from openaerialai.environment_runtime import require_terra_runtime
require_terra_runtime()
a["root"], a["local"] = Path(a["root"]), Path(a["local"])
job = a.pop("job")
if job == "prepare":
    from openaerialai.tracks.prepare import prepare
    prepare(**a)
elif job == "A":
    from openaerialai.tracks.rgb import run_a
    run_a(**a)
elif job == "B":
    from openaerialai.tracks.spectral import run_b
    run_b(**a)
else:
    from openaerialai.tracks.fusion import run_c
    run_c(**a, pilot=job=="C_pilot")
"""
READY = """    root = Path("/content/drive/MyDrive/OpenAerialAI/adaptation-v1")
    if not (root/"cache/ready.json").is_file():
        raise RuntimeError("Mount the same Drive as the original RGB adaptation cache.")
    if TRAIN and not (root/"tracks-v1/data"/(JOB[0]+".json")).is_file():
        raise RuntimeError("Missing prepared inputs for this track.")
    if JOB == "C_large" and not (root/"tracks-v1/C"/RUN_ID/"pilot.json").is_file():
        raise RuntimeError("Complete the L4 pilot using this RUN_ID first.")
"""
ARGS = """    args = dict(root=str(root),local=str(work/"local"),deadline=deadline-35,versions=versions,job=JOB)
    if TRAIN:
        args.update(run_id=RUN_ID)
    else:
        args.update(scope=SCOPE)
    if JOB == "A":
        args.update(rgb_run=RGB_RUN,sweep=SWEEP)
    print("Private storage",root/"tracks-v1",flush=True)
"""


def build(job):
    gpu, minutes, hint = JOBS[job]
    settings = "# @title 1. Review the exact job before authorizing\n"
    if gpu != "CPU":
        settings += BUDGET + f'MINUTES = {minutes} # @param {{type:"integer"}}\n'
    if job == "A":
        settings += 'RGB_RUN = "auto" # @param {type:"string"}\nSWEEP = True # @param {type:"boolean"}\n'
    if job == "prepare":
        settings += 'SCOPE = "AB" # @param ["AB","ABC","A","B","C"]\n'
    settings += SETTINGS
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for f in sorted((ROOT / "src/openaerialai").rglob("*.py")):
            name = f.relative_to(ROOT / "src").as_posix()
            z.writestr(
                zipfile.ZipInfo(name),
                f.read_text(encoding="utf-8").encode(),
                compress_type=zipfile.ZIP_DEFLATED,
            )
    raw = buf.getvalue()
    pins = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"][
        "colab"
    ]
    if job == "prepare":
        pins.append("rasterio==1.5.2")
    code = START + f"JOB={job!r}\nGPU={gpu!r}\nTRAIN=GPU!='CPU'\nDISCONNECT_AFTER=True\n"
    code += GUARD + VERIFY[VERIFY.index('if not Path("/content")') :].replace("else 3600", "else 6000")
    code += f"PINS={pins!r}\nSOURCE_SHA={hashlib.sha256(raw).hexdigest()!r}\nCHILD={CHILD!r}\n"
    code += (
        "PAYLOAD=(\n"
        + "".join(f'    "{line}"\n' for line in textwrap.wrap(base64.b64encode(raw).decode(), 120))
        + ")\n"
    )
    code += BODY[: BODY.index("    root = Path")] + READY
    code += BODY[BODY.index("    versions =") : BODY.index("    args = dict")] + ARGS
    code += BODY[BODY.index('    run([python, "-c", CHILD]') :]
    intro = f"# OpenAerialAI · {job} · {gpu}\n{hint}\n\nRead docs/TRACKS.md. Use a fresh dedicated runtime and your original private Drive. Run both cells. GPU jobs request disconnection after the execution cell. Check active sessions manually."
    cells = []
    for i, text in enumerate((intro, settings, code)):
        cell = dict(
            cell_type="code" if i else "markdown",
            id=f"track-{i}",
            source=text.splitlines(True),
            metadata={},
        )
        if i:
            compile(text, "track", "exec")
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)
    return dict(
        nbformat=4,
        nbformat_minor=5,
        cells=cells,
        metadata=dict(kernelspec={"name": "python3", "display_name": "Python 3"}),
    )


if __name__ == "__main__":
    for job in JOBS:
        (ROOT / "notebooks" / f"track_{job}.ipynb").write_text(
            json.dumps(build(job), indent=1) + "\n", encoding="utf-8"
        )
