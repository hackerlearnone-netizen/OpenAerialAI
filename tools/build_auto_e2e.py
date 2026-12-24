"""Embed one immutable source snapshot in the Auto01 CPU/GPU notebooks."""

import base64
import hashlib
import json
import textwrap

from build_flagship import LAUNCH, ROOT
from build_studies import notebook, snapshot

PINS = [
    "terratorch==1.2.5",
    "torchgeo==0.8.1",
    "timm==1.0.15",
    "transformers==5.24.1",
    "safetensors==0.8.0",
    "lightning==2.6.0",
    "segmentation-models-pytorch==0.5.0",
    "pillow>=10",
    "packaging>=23",
    "open_clip_torch==2.32.0",
    "scikit-learn>=1.5",
]


def make(train, raw):
    title = "# OpenAerialAI Auto01 • Private mixed benchmark\nRead docs/AUTO01_HE.md. "
    title += (
        "L4/A100. Interrupt once and wait for Paused. Disconnect manually."
        if train
        else "CPU. Check the existing Champions01 and Atlas artifacts."
    )
    settings = """DRIVE_ROOT = "/content/drive/MyDrive/OpenAerialAI/adaptation-v1"
SOURCE_AND_WEIGHT_REVIEW = False
MINUTES = 90
CU_PER_HOUR = 0.0  # Optional GPU hourly rate, zero disables estimates
"""
    payload = "\n".join(
        f"    {line!r}" for line in textwrap.wrap(base64.b64encode(raw).decode(), 120)
    )
    code = f"TRAIN = {train!r}\nSOURCE = {hashlib.sha256(raw).hexdigest()!r}\nPINS = {PINS!r}\nPAYLOAD = (\n{payload}\n)\n"
    code += LAUNCH[: LAUNCH.index("if TRACK not in")]
    code += """
TRACK = "auto01"
RUN_ID = "auto01"
if TRAIN and not (root/"auto-v1/runs/auto01/plan.json").exists():
    raise FileNotFoundError("Complete auto01_prepare on CPU first")
"""
    code += LAUNCH[
        LAUNCH.index("PINS = PINS_BY_TRACK[TRACK]")
        + len("PINS = PINS_BY_TRACK[TRACK]") : LAUNCH.index("def check_rgb_inputs")
    ]
    code += LAUNCH[
        LAUNCH.index("def run_logged") : LAUNCH.index("        command = [")
    ].replace(
        '            if track == "torchgeo" and stage == "evaluate":\n                check_rgb_inputs(root)\n',
        "",
    )
    code += """        command = [str(python), "-m", "auto_e2e", stage, str(root), SOURCE, str(MINUTES), str(CU_PER_HOUR)]
"""
    code += LAUNCH[LAUNCH.index('        print("Private output:') :]
    return notebook(title, settings, code)


if __name__ == "__main__":
    raw = snapshot(
        [ROOT / "src", ROOT / "experiments"],
        extra=("hl", "arena", "flagship", "burn_tpu", "auto_e2e"),
    )
    for train, stage in ((False, "prepare"), (True, "queue")):
        (ROOT / "notebooks" / f"auto01_{stage}.ipynb").write_text(
            json.dumps(make(train, raw), indent=1) + "\n", encoding="utf8"
        )
