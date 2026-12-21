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
        child = subprocess.Popen([python, "-c", CHILD], env=dict(env, HL_PAUSE=str(marker)),
                                 stdin=stdin, start_new_session=True)
        try:
            try:
                status = child.wait(timeout=remaining())
            except KeyboardInterrupt:
                marker.touch()
                print("Pause requested. Wait for checkpoint and Drive sync.", flush=True)
                status = child.wait(timeout=remaining())
            if status:
                raise subprocess.CalledProcessError(status, child.args)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
"""


def build(train, *, hl=False, arena=False, maps=False):
    hl = hl or arena or maps
    series = "maps" if maps else "arena" if arena else "H-L" if hl else "D-G"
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
    code += launcher(
        snapshot(
            [ROOT / "src", ROOT / "experiments"],
            extra=("hl", "arena", "maps")
            if maps
            else ("hl", "arena")
            if arena
            else ("hl",)
            if hl
            else (),
        ),
        pins,
        ENTRY.replace(
            "from openaerialai_studies import run",
            "from maps import run"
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
        code = code.replace("GPU='L4' if TRAIN else 'CPU'", "GPU=('L4','A100')")
        code = code.replace(
            "if not gpu_matches(GPU, torch.cuda.get_device_name(0)):",
            "if not any(gpu_matches(k, torch.cuda.get_device_name(0)) for k in GPU):",
        )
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
