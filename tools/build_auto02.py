"""Build matching private Auto02 Colab notebooks."""

import hashlib
import json

from build_auto_e2e import ROOT, make, snapshot


def build(train):
    roots = [ROOT / "src", ROOT / "experiments"]
    packages = ("hl", "arena", "flagship", "burn_tpu", "auto_e2e")
    if (
        hashlib.sha256(snapshot(roots, extra=packages)).hexdigest()
        != "b88944b4d1d8ef538a9901d13f74c56d79264b0328b78950da4b20bb76825efd"
    ):
        raise ValueError("Auto01 snapshot changed")
    raw = snapshot(roots, extra=(*packages, "auto02"))
    nb = make(train, raw)
    cells = nb["cells"]
    cells[0]["source"] = [
        "# Auto02 • Private RGB validation and generalization\n",
        "See docs/NEXT_RELEASE_HE.md. Use the same Drive. "
        + (
            "L4/A100/G4. Stop once and wait for Paused. Disconnect manually."
            if train
            else "CPU after Auto01 Public Test."
        ),
    ]
    cells[1]["source"] = [s for s in cells[1]["source"] if "CU_PER_HOUR" not in s] + [
        "BUILD_PRIVATE_RC = False  # GPU only, optional, needs extra Drive space\n"
    ]
    code = (
        "".join(cells[-1]["source"])
        .replace('TRACK = "auto01"', 'TRACK = "auto02"')
        .replace('RUN_ID = "auto01"', 'RUN_ID = "auto02"')
    )
    pre = code.index("if TRAIN and not (root/")
    code = (
        code[:pre]
        + """if not (root/"auto-v1/runs/auto01/locked.json").is_file():
    raise ValueError("Complete Auto01 Public Test first")
if TRAIN and not (root/"auto-v1/runs/auto02/ready.json").is_file():
    raise ValueError("Run auto02_prepare on CPU first")
if TRAIN:
    print("Device",torch.cuda.get_device_name(),flush=True)
if type(BUILD_PRIVATE_RC) is not bool or not 5<=MINUTES<=360:
    raise ValueError("Check settings")
"""
        + code[code.index('"""Standard-library helpers') :]
    )
    code = (
        code[: code.index("        command = [")]
        + """        command = [str(python),"-m","auto02",stage,str(root),str(code),str(MINUTES),str(BUILD_PRIVATE_RC)]
"""
        + code[code.index('        print("Private output:') :]
    )
    compile(code, "auto02", "exec")
    cells[-1]["source"] = code.splitlines(True)
    return nb


if __name__ == "__main__":
    for train, stage in [(False, "prepare"), (True, "queue")]:
        (ROOT / f"notebooks/auto02_{stage}.ipynb").write_text(
            json.dumps(build(train), indent=1) + "\n", encoding="utf8"
        )
