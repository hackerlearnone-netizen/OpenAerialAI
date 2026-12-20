"""Reproducible self-contained CPU and L4 notebooks. No B200 launcher."""

import base64
import hashlib
import io
import json
import textwrap
import tomllib
import zipfile

from build_adaptation import BODY, ROOT, START, VERIFY
from build_tracks import BUDGET, CHILD, GUARD, SETTINGS

JOBS = {
    "prepare": (
        100,
        "Choose three for the parallel studies. three+public also prepares the public benchmarks. Type prepare- followed by the scope.",
    ),
    "stability": (95, "Thirty independent DINOv2 trials. Type stability."),
    "fusion": (
        85,
        "Restore the three RGB rank-16 models and TerraMind S2 from Tracks A/B. Type fusion.",
    ),
    "screen": (95, "Screen TerraMind Base and Prithvi 300M. Type screen."),
    "benchmark": (
        100,
        "Run the full public split for one task. Type benchmark- followed by the task name. No prior adapted weights.",
    ),
}
RUN_IDS = """A_RUN = "auto" # @param {type:"string"}
B_RUN = "auto" # @param {type:"string"}
"""
ENTRY = (
    CHILD[: CHILD.index("job = a.pop")]
    + """from openaerialai_studies import run
run(**a)
"""
)
READY = """    root = Path("/content/drive/MyDrive/OpenAerialAI/adaptation-v1")
    if not (root/"cache/ready.json").is_file():
        raise RuntimeError("Use the original Drive containing adaptation-v1/cache.")
    if JOB == "screen" and not (root/"studies-v2/weights/ready.json").is_file():
        raise RuntimeError("Finish CPU screening preparation first.")
    if JOB == "benchmark" and not (root/"studies-v2/public"/(TASK+".json")).is_file():
        raise RuntimeError("Prepare the public data on CPU first.")
"""
ARGS = """    args=dict(job=JOB,root=str(root),local=str(work/"local"),deadline=deadline-35,versions=versions,source=SOURCE_SHA)
    if TRAIN:
        args.update(run_id=RUN_ID)
    else:
        args.update(scope=SCOPE)
    if JOB in ("prepare","fusion"):
        args.update(a=A_RUN,b=B_RUN)
    if JOB=="benchmark":
        args.update(task=TASK)
    print("Private output under",root/"studies-v2"/JOB,flush=True)
"""
CHECK = """if SOURCE_AND_WEIGHT_REVIEW is not True:
    raise PermissionError("Review sources, terms, budget and selected job.")
expected = JOB
if JOB=="prepare":
    expected += "-"+SCOPE
if JOB=="benchmark":
    expected += "-"+TASK
""" + GUARD[GUARD.index("if APPROVED_ACTION != expected") :]


def build(job):
    minutes, hint = JOBS[job]
    settings = "# @title 1. Private execution settings\n"
    if job == "prepare":
        settings += 'SCOPE = "three" # @param ["three","three+public","public","screen"]\n'
    else:
        settings += BUDGET + f'MINUTES = {minutes} # @param {{type:"integer"}}\n'
    if job in ("prepare", "fusion"):
        settings += RUN_IDS
    if job == "benchmark":
        settings += 'TASK = "ucmerced" # @param ["ucmerced","eurosat"]\n'
    settings += SETTINGS
    raw = snapshot([ROOT / "src"])
    pins = colab_pins()
    code = (
        START
        + f"JOB={job!r}\nTRAIN=JOB!='prepare'\nGPU='L4' if TRAIN else 'CPU'\nDISCONNECT_AFTER=True\n"
    )
    code += CHECK + VERIFY[VERIFY.index('if not Path("/content")') :].replace("else 3600", "else 6000")
    code += launcher(raw, pins, ENTRY, READY, ARGS)
    intro = f"# OpenAerialAI · {job} · {'CPU' if job == 'prepare' else 'L4'}\n{hint}\n\nRead docs/STUDIES_V2.md. Run both cells in order in a fresh private runtime. Verify your budget. Jobs share read-only inputs in Drive. Each L4 session requests automatic disconnection after execution."
    return notebook(intro, settings, code)


def snapshot(roots, extra=()):
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as z:
        for root in roots:
            packages = ["openaerialai*"] if root.name == "src" else ["dg", *extra]
            for src in sorted(f for package in packages for f in root.glob(package + "/**/*.py")):
                z.writestr(
                    zipfile.ZipInfo(src.relative_to(root).as_posix()),
                    src.read_text(encoding="utf-8").encode(),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
    return payload.getvalue()


def colab_pins():
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"][
        "colab"
    ]


def launcher(raw, pins, entry, ready, args, *, bootstrap=None):
    setup = BODY[BODY.index("    versions =") : BODY.index("    args = dict")]
    if bootstrap is not None:
        start = setup.index('    run([sys.executable, "-m", "venv"')
        end = setup.index('    run([python, "-m", "pip"')
        setup = setup[:start] + bootstrap + setup[end:]
    code = f"PINS={pins!r}\nSOURCE_SHA={hashlib.sha256(raw).hexdigest()!r}\nCHILD={entry!r}\n"
    code += (
        "PAYLOAD=(\n"
        + "".join(f'    "{line}"\n' for line in textwrap.wrap(base64.b64encode(raw).decode(), 120))
        + ")\n"
    )
    code += (
        BODY[: BODY.index("    root = Path")]
        + ready
        + setup
        + args
        + BODY[BODY.index('    run([python, "-c", CHILD]') :]
    )
    return code


def notebook(intro, settings, code):
    cells = []
    for i, value in enumerate((intro, settings, code)):
        cell = dict(
            cell_type="code" if i else "markdown",
            id=f"study-{i}",
            source=value.splitlines(True),
            metadata={},
        )
        if i:
            compile(value, "study", "exec")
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
        (ROOT / "notebooks" / f"study_{job}.ipynb").write_text(
            json.dumps(build(job), indent=1) + "\n", encoding="utf-8"
        )
