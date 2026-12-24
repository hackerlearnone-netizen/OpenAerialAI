"""Use the exact Auto01 model archive with a separate research driver."""

import hashlib
import json

from build_auto_e2e import ROOT, make, snapshot


def build(train):
    raw = snapshot(
        [ROOT / "src", ROOT / "experiments"],
        extra=("hl", "arena", "flagship", "burn_tpu", "auto_e2e"),
    )
    if (
        hashlib.sha256(raw).hexdigest()
        != "b88944b4d1d8ef538a9901d13f74c56d79264b0328b78950da4b20bb76825efd"
    ):
        raise ValueError("Changed Auto01")
    nb = make(train, raw)
    cells = nb["cells"]
    cells[0]["source"] = [
        "# Followup01 • Private research only\n",
        "See docs/FOLLOWUP01_HE.md. "
        + (
            "L4/A100/G4 after Auto01 Public Test and followup01_prepare. Stop once, wait for Paused, disconnect manually."
            if train
            else "CPU with Champions01 and dg-v1. Auto01 preparation can run separately. Verify source and weight terms first."
        ),
    ]
    cells[1]["source"] = [s for s in cells[1]["source"] if "CU_PER_HOUR" not in s] + [
        'LANE = "both" # @param ["both", "ms", "resisc45"]\n'
    ]
    driver = (ROOT / "experiments/auto_followup.py").read_text(encoding="utf8")
    code = (
        "".join(cells[-1]["source"])
        .replace('TRACK = "auto01"', 'TRACK = "followup01"')
        .replace('RUN_ID = "auto01"', 'RUN_ID = "followup01"')
    )
    code = code.replace("PINS = [", 'PINS = ["pyarrow>=18", ', 1)
    first = code.index("if TRAIN and not (root/")
    last = code.index(
        '    raise FileNotFoundError("Complete auto01_prepare on CPU first")', first
    )
    code = (
        code[:first]
        + """print("Private Drive root:", root)
if LANE not in ("both","ms","resisc45"):
    raise ValueError("Invalid lane")
if TRAIN:
    for name, step in [("plan.json","auto01_prepare on CPU"),("locked.json","auto01_public_test on GPU")]:
        required = root/"auto-v1/runs/auto01"/name
        if not required.is_file():
            raise FileNotFoundError(f"Missing {required}. Check Google account, DRIVE_ROOT and Drive sync before running {step}.")
    for lane in (("ms","resisc45") if LANE=="both" else [LANE]):
        if not (root/"auto-v1/runs/followup01"/lane/"ready.json").is_file():
            raise ValueError("Complete followup01_prepare for "+lane)
else:
    for required in (root/"champions-v1/data/ready.json",root/"champions-v1/runs/champions01/identity.json",root/"dg-v1/data"):
        if not required.exists():
            raise FileNotFoundError(f"Missing {required}. Check Google account, DRIVE_ROOT and Drive sync.")
    print("Independent CPU preparation. Auto01 plan and lock are only required for the GPU queue.")
"""
        + code[code.index("\n", last) :]
    )
    start = code.index("        command = [")
    code = (
        code[:start]
        + f"""        if TRAIN:
            subprocess.run([str(python),"-m","pip","install","-q","--ignore-installed","--no-deps","geo-eval-harness==0.5.0"],check=True)
        driver=scratch/"auto_followup.py"
        driver.write_text({driver!r},encoding="utf8")
        command=[str(python),str(driver),stage,str(root),SOURCE,str(MINUTES),"{hashlib.sha256(driver.encode()).hexdigest()}",LANE]
"""
        + code[code.index('        print("Private output:') :]
    )
    compile(code, "followup01", "exec")
    cells[-1]["source"] = code.splitlines(True)
    return nb


if __name__ == "__main__":
    for train, stage in ((False, "prepare"), (True, "queue")):
        (ROOT / "notebooks" / f"followup01_{stage}.ipynb").write_text(
            json.dumps(build(train), indent=1) + "\n", encoding="utf8"
        )
