"""Bundle the CPU preparation and the single-runtime D-G L4 queue."""

import json

from build_studies import (
    BUDGET,
    ENTRY,
    GUARD,
    READY,
    ROOT,
    SETTINGS,
    START,
    VERIFY,
    colab_pins,
    launcher,
    notebook,
    snapshot,
)

BOOTSTRAP = """    import shutil
    uv = shutil.which("uv")
    if not uv and Path("/usr/local/bin/uv").is_file():
        uv = "/usr/local/bin/uv"
    if uv:
        print("Creating environment with uv and the runtime Python", flush=True)
        run([uv, "venv", "--python", sys.executable, "--system-site-packages", "--seed", str(venv)])
    else:
        # Colab may ship pip in system site-packages but omit ensurepip.
        print("Creating environment with system pip and no ensurepip", flush=True)
        run([sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", str(venv)])
    run([python, "-c", "import sys, pip; assert sys.prefix != sys.base_prefix; print('Environment ready', sys.executable, pip.__version__)"])
"""


PAUSABLE = """    # Use a separate process group so a single cell interrupt can request a safe save.
    marker = work / "pause"
    request = work / "request.json"
    request.write_text(json.dumps(args))
    with request.open() as stdin:
        run_logged([python, "-u", "-c", CHILD], env, stdin, marker, run_dir, remaining)
"""


def build(train, *, hl=False, arena=False, maps=False, maps23=False, maps04=False, sensors=False, champions=False):
    maps23 = maps23 or maps04
    maps = maps or maps23
    hl = hl or arena or maps or sensors or champions
    series = "champions" if champions else "sensors" if sensors else "maps" if maps else "arena" if arena else "H-L" if hl else "D-G"
    if maps23:
        series = "maps04" if maps04 else "maps23"
    job = series if train else "prepare"
    action = series if train else "prepare-" + series
    intro = f"""# OpenAerialAI · {"D → E → F → G on one L4" if train else "CPU preparation for D through G"}
[Run guide and data terms](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/DG.md).
Use a fresh private session and review the sources. Enter `{action}` in APPROVED_ACTION.
"""
    settings = "# @title 1. Private settings\n"
    if hl:
        intro = (
            intro.replace("D → E → F → G", "H → I → J → K → L")
            .replace("D through G", "H through L")
            .replace("DG.md", "HL.md")
        )
    if train:
        intro += "Enter live units/hour, available balance and an allowance covering the time cap. Resume with the same RUN_ID. Automatic disconnect requested at the end."
        settings += BUDGET.replace("study01", "dg01") + 'MINUTES = 300 # @param {type:"integer"}\n'
    else:
        intro += "Use the original Drive. Allow at least 10 GB free. Wait for Ready for D through G and Drive sync."
    settings += SETTINGS
    if hl:
        intro = intro.replace("10 GB", "15 GB").replace("Ready for D through G", "Ready for H through L")
        settings = settings.replace("dg01", "hl01").replace("MINUTES = 300", "MINUTES = 90")
        if train:
            intro = (
                intro.replace("one L4", "one L4 or A100")
                + " Press Stop once and wait for Drive sync. Reopen with the same RUN_ID on either GPU. Maximum 90 minutes per session."
            )
    code = START + f"JOB={job!r}\nTRAIN={train!r}\nGPU='L4' if TRAIN else 'CPU'\nDISCONNECT_AFTER=True\n"
    code += f"""if SOURCE_AND_WEIGHT_REVIEW is not True:
    raise PermissionError("Review terms and settings first.")
expected={action!r}
"""
    code += GUARD[GUARD.index("if APPROVED_ACTION != expected") :].replace("105", "90" if hl else "600")
    code += VERIFY[VERIFY.index('if not Path("/content")') :].replace("else 3600", "else 10800")
    pins = colab_pins() + ([] if train else ["pyarrow>=18"])
    ready = (
        READY[: READY.index('    if JOB == "screen"')]
        + """    if TRAIN and not (root/"dg-v1/data/ready.json").is_file():
        raise RuntimeError("Complete dg_prepare on CPU first.")
"""
    )
    args = """    args=dict(job=JOB,root=str(root),local=str(work/"local"),deadline=deadline-60,versions=versions,source=SOURCE_SHA)
    if TRAIN:
        args.update(run_id=RUN_ID)
        print("Private results",root/"dg-v1"/"runs"/RUN_ID,flush=True)
"""
    if hl:
        ready = ready.replace("dg-v1", "hl-v1").replace("dg_prepare", "hl_prepare")
        args = args.replace("dg-v1", "hl-v1").replace(
            "run_id=RUN_ID", "run_id=RUN_ID,rate=UNITS_PER_HOUR"
        )
        pins = pins + ["open_clip_torch==2.32.0", "scikit-learn>=1.5"]
    if arena:
        intro = (
            intro.replace("H → I → J → K → L", "Benchmark queue")
            .replace("H through L", "Arena")
            .replace("HL.md", "ARENA.md")
            .replace("15 GB", "25 GB")
        )
        ready = ready.replace("hl-v1/data/ready.json", "arena-v1/ready.json").replace(
            "hl_prepare", "arena_prepare"
        )
        args = args.replace("hl-v1", "arena-v1").replace(
            "rate=UNITS_PER_HOUR", "rate=UNITS_PER_HOUR,profile=PROFILE"
        )
        if train:
            args = args.replace(
                "deadline-60",
                'deadline-(min(240, (deadline-started)/4) if PROFILE in ("smart","all","full") else 60)',
            )
            args = args.replace(
                '/"runs"/RUN_ID', '/("smart-runs" if PROFILE=="smart" else "runs")/RUN_ID'
            )
            intro += " Smart shares an estimated 80 CU limit across Smart IDs on this Drive. Use a single session at a time. Recheck your live rate on every launch."
            ready += """    if PROFILE == "smart":
        global deadline, reservation
        bank = root/"arena-v1"
        path = bank/"smart-budget.json"
        token, deadline = reserve_budget(path,RUN_ID,torch.cuda.get_device_name(0),UNITS_PER_HOUR,started,MINUTES,time.monotonic())
        reservation = (path,token)
        progress = bank/"smart-runs"/RUN_ID/"progress.json"
        if progress.exists() and json.loads(progress.read_text()).get("complete"):
            print("Smart already completed",RUN_ID)
            return
"""
            settings = (
                settings.replace("hl01", "smart02")
                + 'PROFILE = "smart" # @param ["smart","screen","repeat","lora","full","all"]\n'
            )
    if maps:
        intro = (
            intro.replace("H → I → J → K → L", "Segmentation and object detection")
            .replace("H through L", "Maps")
            .replace("HL.md", "MAPS.md")
            .replace("15 GB", "20 GB")
        )
        intro += " Maps has a separate per-session allowance. It does not use the Smart budget."
        settings = settings.replace("hl01", "maps01")
        ready = ready.replace("hl-v1", "maps-v1").replace("hl_prepare", "maps_prepare")
        args = args.replace("hl-v1", "maps-v1").replace(
            "deadline-60", "deadline-min(150, MINUTES*15)" if train else "deadline-60"
        )
        pins += ["pycocotools==2.0.11"]
        if not train:
            pins += ["rasterio>=1.4.3"]
    if maps23:
        intro = (intro.replace("Segmentation and object detection", "Maps02 then Maps03")
                 .replace("for Maps", "for Maps23").replace("MAPS.md", "MAPS23.md")
                 .replace("20 GB", "10 GB"))
        intro += " Requires the original Maps01 Drive run and data."
        settings = settings.replace("maps01", "maps23")
        ready = ready.replace("maps-v1", "maps23-v1").replace("maps_prepare", "maps23_prepare")
        args = args.replace("maps-v1", "maps23-v1").replace("min(150,", "min(240,")
        if not train:
            args += '    run_dir = root/"maps23-v1"/"data"\n'
    if maps04:
        intro = (intro.replace("Maps02 then Maps03", "Maps04 detection then land mapping")
                 .replace("Maps23", "Maps04").replace("MAPS23.md", "MAPS04.md")
                 .replace("original Maps01 Drive run and data", "Maps01 data and completed Maps23 run and data"))
        settings = settings.replace("maps23", "maps04")
        ready = ready.replace("maps23", "maps04")
        args = args.replace("maps23", "maps04")
    if champions:
        intro = (
            intro.replace("H → I → J → K → L", "Router V2 → Champions")
            .replace("H through L", "Router V2 and Champions")
            .replace("HL.md", "CHAMPIONS.md")
            .replace("15 GB", "35 GB")
            .replace("either GPU", "any supported GPU")
        )
        intro += " Requires completed smart02 on this Drive. Separate session allowance. Retains best weights."
        settings = settings.replace("hl01", "champions01")
        ready = ready.replace("hl-v1", "champions-v1").replace("hl_prepare", "champions_prepare")
        args = args.replace("hl-v1", "champions-v1")
        if train:
            args = args.replace("deadline-60", "deadline-min(240, MINUTES*15)")
        else:
            args += '    run_dir = root/"champions-v1"/"data"\n'
    entry = ENTRY
    if sensors:
        # These models train from scratch without the TerraMind runtime.
        entry = """from importlib.metadata import version
from pathlib import Path
import json, sys
a = json.load(sys.stdin)
if any(version(k) != v for k, v in a.pop("versions").items()):
    raise RuntimeError("Runtime Torch or torchvision changed during setup.")
a["root"], a["local"] = Path(a["root"]), Path(a["local"])
from sensors import run
run(**a)
"""
        intro = (
            intro.replace("H → I → J → K → L", "SAR → thermal → temporal")
            .replace("H through L", "Sensors")
            .replace("HL.md", "SENSORS.md")
            .replace("15 GB", "3 GB")
            .replace("either GPU", "any supported GPU")
        )
        intro += " Independent pilot. No Smart budget or previous data cache required."
        settings = settings.replace("hl01", "sensors01")
        ready = READY.splitlines(keepends=True)[0] + """    if TRAIN and not (root/"sensors-v1/data/ready.json").is_file():
        raise RuntimeError("Complete sensors_prepare on CPU first.")
"""
        args = args.replace("hl-v1", "sensors-v1")
        if train:
            args = args.replace("deadline-60", "deadline-min(120, MINUTES*15)")
        pins = ["safetensors==0.8.0", "pillow>=10", "scikit-learn>=1.5", "numpy>=1.26"]
        if not train:
            pins += ["rasterio>=1.4.3"]
            args += '    run_dir = root/"sensors-v1"/"data"\n'
    if (hl and train) or sensors or champions or maps23:
        code += (ROOT / "tools" / "colab_child.py").read_text(encoding="utf-8") + "\n"
        args = args.replace('print("Private results",root/', 'run_dir = root/').replace(
            '/RUN_ID,flush=True)', '/RUN_ID\n        print("Private results",run_dir,flush=True)'
        )
    code += launcher(
        snapshot(
            [ROOT / "src", ROOT / "experiments"],
            extra=("hl", "arena", "champions")
            if champions
            else ("hl", "arena", "sensors")
            if sensors
            else ("hl", "arena", "maps", "maps23", "maps04")
            if maps04
            else ("hl", "arena", "maps", "maps23")
            if maps23
            else ("hl", "arena", "maps")
            if maps
            else ("hl", "arena")
            if arena
            else ("hl",)
            if hl
            else (),
        ),
        pins,
        entry.replace(
            "from openaerialai_studies import run",
            "from champions import run"
            if champions
            else "from maps04 import run"
            if maps04
            else "from maps23 import run"
            if maps23
            else "from maps import run"
            if maps
            else "from arena import run"
            if arena
            else "from hl import run"
            if hl
            else "from dg import run",
        ),
        ready,
        args,
        bootstrap=BOOTSTRAP,
    )
    if hl and train:
        devices = "('L4','A100','G4')" if champions or arena or maps or sensors else "('L4','A100')"
        if maps23:
            devices = "('L4','A100')"
        elif champions or arena or maps or sensors:
            intro = intro.replace("one L4 or A100", "one L4, A100 or G4")
        code = code.replace("GPU='L4' if TRAIN else 'CPU'", f"GPU={devices}")
        code = code.replace(
            "if not gpu_matches(GPU, torch.cuda.get_device_name(0)):",
            "if not any(gpu_matches(k, torch.cuda.get_device_name(0)) for k in GPU):",
        )
    if (hl and train) or sensors or champions or maps23:
        code = code.replace(
            '    run([python, "-c", CHILD], input=json.dumps(args), text=True)\n', PAUSABLE
        )
    if arena and train:
        budget = (ROOT / "tools" / "arena_budget.py").read_text(encoding="utf-8")
        code = code.replace("def execute():", budget + "\nreservation = None\ndef execute():")
        code = code.replace(
            "    execute()\nfinally:",
            """    try:
        execute()
    finally:
        if reservation:
            settle_budget(*reservation,time.monotonic()-started)
finally:""",
        )
    return notebook(intro, settings, code)


if __name__ == "__main__":
    for train, name in ((False, "prepare"), (True, "queue")):
        (ROOT / "notebooks" / f"dg_{name}.ipynb").write_text(
            json.dumps(build(train), indent=1) + "\n", encoding="utf-8"
        )
