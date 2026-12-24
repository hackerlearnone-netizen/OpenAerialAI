"""Create private Colab notebooks from a single verified source snapshot."""

import json

from build_flagship import LAUNCH, ROOT, build, snapshot


def make(train, raw):
    nb = build(train, raw)
    nb["cells"][0]["source"] = [
        "# Smart02 / Champions01 • EuroSAT RGB supervised audit\n",
        "Read docs/SMART_RGB_HE.md. Uses existing private checkpoints only. ",
        "L4/A100. Fits only linear probes. Stop once and wait for Paused. Disconnect manually."
        if train
        else "CPU. Verify the TorchGeo split, saved experts and policies before allocating GPU.",
    ]
    settings = """DRIVE_ROOT = "/content/drive/MyDrive/OpenAerialAI/flagship-v1"
SOURCE_AND_WEIGHT_REVIEW = False
MINUTES = 90
TRACK = "smart-rgb"
RUN_ID = "smart-rgb01"
"""
    nb["cells"][1]["source"] = settings.splitlines(True)
    code = "".join(nb["cells"][-1]["source"])
    assert code.endswith(LAUNCH)
    prefix = code[: -len(LAUNCH)]
    start = LAUNCH.index("if TRACK not in")
    end = LAUNCH.index("def check_rgb_inputs")
    imports = LAUNCH[
        LAUNCH.index("PINS = PINS_BY_TRACK[TRACK]")
        + len("PINS = PINS_BY_TRACK[TRACK]") : end
    ]
    launch = (
        LAUNCH[:start]
        + """if TRACK != "smart-rgb" or RUN_ID != "smart-rgb01" or sys.version_info < (3,12):
    raise ValueError("Use Smart RGB defaults and Python 3.12+")
if not (root/"torchgeo-eurosat-ready.json").exists():
    raise FileNotFoundError("Use the existing Flagship TorchGeo CPU preparation")
if TRAIN and not (root/"runs"/RUN_ID/"ready.json").exists():
    raise FileNotFoundError("Run smart_rgb_prepare first")
PINS = [*PINS_BY_TRACK["torchgeo"], "torchgeo==0.10.1","timm==1.0.22"]
"""
        + imports
        + LAUNCH[LAUNCH.index("def run_logged") :]
    )
    launch = launch.replace(
        '            if track == "torchgeo" and stage == "evaluate":\n                check_rgb_inputs(root)\n',
        "",
    )
    launch = (
        launch[: launch.index("        command = [")]
        + """        command = [str(python), "-m", "smart_rgb", stage, str(root), SOURCE, str(MINUTES)]
"""
        + launch[launch.index('        print("Private output:') :]
    )
    compile(prefix + launch, "smart_rgb", "exec")
    nb["cells"][-1]["source"] = (prefix + launch).splitlines(True)
    return nb


if __name__ == "__main__":
    raw = snapshot(
        [ROOT / "src", ROOT / "experiments"],
        extra=("hl", "arena", "flagship", "champions", "rgb99", "smart_rgb"),
    )
    for train, stage in ((False, "prepare"), (True, "queue")):
        (ROOT / "notebooks" / f"smart_rgb_{stage}.ipynb").write_text(
            json.dumps(make(train, raw), indent=1) + "\n", encoding="utf8"
        )
