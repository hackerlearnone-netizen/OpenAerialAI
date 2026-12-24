"""Build an isolated RGB02 queue using the original Colab launcher and version pins."""

import json

from build_flagship import LAUNCH, ROOT, build, snapshot


def notebook(train, raw):
    nb = build(train, raw)
    nb["cells"][0]["source"] = [
        "# OpenAerialAI Flagship RGB02 | EuroSAT RGB 99% target\n",
        "Private run. Requires completed RGB01 in the same Drive. See docs/FLAGSHIP_RGB02_HE.md. ",
        "Select L4/A100 after CPU preparation. Interrupt once to pause, wait for saving and disconnect manually."
        if train
        else "Select CPU. Wait for Ready for Flagship RGB02 and Drive sync. Disconnect manually.",
    ]
    settings = "".join(nb["cells"][1]["source"])
    settings = (
        settings.replace(
            'TRACK = "torchgeo" # @param ["torchgeo", "geobench2"]',
            'TRACK = "torchgeo"',
        )
        .replace("flagship-official01", "flagship-rgb02")
        .replace("MINUTES = 75", "MINUTES = 90")
        .replace("MINUTES = 120", "MINUTES = 180")
    )
    nb["cells"][1]["source"] = settings.splitlines(True)
    code = "".join(nb["cells"][-1]["source"])
    assert code.endswith(LAUNCH)
    launch = LAUNCH.replace(
        "if TRACK not in PINS_BY_TRACK:", 'if TRACK != "torchgeo":'
    ).replace("Select torchgeo or geobench2", "Use torchgeo for RGB02")
    start = launch.index("        command = [")
    stop = launch.index("        if TRAIN:", start)
    launch = (
        launch[:start]
        + """        command = [str(python), "-m", "rgb99", stage, "--root", str(root),
                   "--source", SOURCE, "--minutes", str(MINUTES)]
"""
        + launch[stop:]
    )
    launch = launch.replace(
        "PINS = PINS_BY_TRACK[TRACK]",
        """PINS = PINS_BY_TRACK[TRACK]
if not (root / "runs/flagship-official01/torchgeo/rgb-adaptation/best.safetensors").is_file():
    raise FileNotFoundError("RGB02 requires the private RGB01 winner in its original Drive folder")
if TRAIN and not (root / "rgb02-data" / SOURCE / "ready.json").is_file():
    raise FileNotFoundError("Run the matching RGB02 CPU notebook first")""",
    )
    code = code[: -len(LAUNCH)] + launch
    compile(code, "rgb02", "exec")
    nb["cells"][-1]["source"] = code.splitlines(True)
    return nb


if __name__ == "__main__":
    raw = snapshot(
        [ROOT / "src", ROOT / "experiments"], extra=("hl", "arena", "flagship", "rgb99")
    )
    for train, name in ((False, "prepare"), (True, "queue")):
        (ROOT / "notebooks" / f"flagship_rgb02_{name}.ipynb").write_text(
            json.dumps(notebook(train, raw), indent=1) + "\n", encoding="utf8"
        )
