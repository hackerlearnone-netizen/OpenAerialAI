"""Build offline-code Colab notebooks with a shared estimated CU ledger."""

import base64
import hashlib
import json
import textwrap

from build_studies import ROOT, notebook


def build(train, frontier=False, advanced=False, sequence=False, routing=False):
    import io
    import zipfile

    from build_studies import snapshot

    raw = snapshot(
        [ROOT / "src", ROOT / "experiments"],
        extra=(
            "hl",
            "arena",
            "sensors",
            "sensors02",
            "maps",
            "sensors34",
            "sensors68",
            "sensors913",
            "sensors1417",
            "vision3",
            "sensorsnext",
            "renew",
            "renew2",
            *(("frontier",) if frontier else ()),
            *(("sensors3745",) if advanced else ()),
            *(("sensors4654",) if sequence else ()),
            *(("sensors5562",) if routing else ()),
        ),
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(buf, "w") as dst:
        for item in src.infolist():
            if item.filename in ("vision3/data.py", "sensorsnext/data.py"):
                continue
            data = src.read(item)
            if item.filename == "vision3/__init__.py":
                data = data.replace(b"from .data import prepare as prepare", b"")
            dst.writestr(item, data)
    raw = buf.getvalue()
    budget = (
        (ROOT / "tools/arena_budget.py")
        .read_text()
        .replace("CAP_CU = 80.0", "CAP_CU = 60.0")
        .replace("Smart", "Sensors")
        .replace("/ 80 CU", "/ 60 CU")
        .replace("80 - total", "60 - total")
    )
    settings = """REVIEWED = False
TASKS = ["air", "sim"]
# Match the ordered task list in both notebooks.
MINUTES = 90
CU_PER_HOUR = None  # GPU only. Enter the current rate from Resources.
"""
    if frontier:
        settings = settings.replace('["air", "sim"]', str(list(range(28, 37))))
    if advanced:
        settings = settings.replace(str(list(range(28, 37))), str(list(range(37, 46))))
    code = (
        budget
        + "\nTRAIN="
        + repr(train)
        + "\nSOURCE="
        + repr(hashlib.sha256(raw).hexdigest())
        + "\nPAYLOAD=(\n"
    )
    code += (
        "".join(
            '    "' + line + '"\n'
            for line in textwrap.wrap(base64.b64encode(raw).decode(), 120)
        )
        + ")\n"
    )
    runner = (ROOT / "tools/colab_renew2.py").read_text()
    if frontier:
        runner = (
            runner.replace(
                "from renew2 import prepare", "from frontier.data import prepare"
            )
            .replace("from renew2 import trial", "from frontier.sensors import trial")
            .replace('{"air", "sim"}', "set(range(28,37))")
            .replace("renew2-v1", "sensors2836-v1")
        )
        runner = runner.replace(
            "        drive.mount(",
            '        if 36 in TASKS and (TASKS[-1]!=36 or len(TASKS)<2):\n            raise ValueError("Router must follow one or more training tasks")\n        if not TRAIN:\n            subprocess.check_call([sys.executable,"-m","pip","install","-q","rasterio>=1.4,<2","laspy>=2.5,<3"])\n        drive.mount(',
        )
        if advanced:
            runner = (
                runner.replace(
                    "frontier.data import prepare", "sensors3745 import prepare"
                )
                .replace("frontier.sensors import trial", "sensors3745 import trial")
                .replace("sensors2836-v1", "sensors3745-v1")
                .replace("range(28,37)", "range(37,46)")
                .replace(
                    "if 36 in TASKS and (TASKS[-1]!=36 or len(TASKS)<2):",
                    "if TASKS!=sorted(TASKS) or TASKS[0]>=44 or (45 in TASKS and 44 not in TASKS):",
                )
                .replace(
                    "Router must follow one or more training tasks",
                    "Sort task IDs, select a training task and include 44 before 45",
                )
            )
            runner = runner.replace("digest(bank/name)", "digest(bank.parents[2]/name)")
            return notebook(
                "# Sensors37–45 | Private "
                + ("L4/A100 queue" if train else "CPU preparation")
                + " | [Run guide](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/SENSORS37_45.md)",
                settings,
                code + runner,
            )
        return notebook(
            "# Sensors28–36 | Private "
            + ("L4/A100 queue" if train else "CPU preparation")
            + " | [Run guide](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/FRONTIER.md)",
            settings,
            code + runner,
        )
    code += runner
    return notebook(
        "# Vehicle tracking and Re-ID | Private "
        + ("L4/A100 queue" if train else "CPU preparation")
        + " | [Guide](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/RETRAIN2.md)",
        settings,
        code,
    )


if __name__ == "__main__":
    for train, mode in ((False, "prepare"), (True, "queue")):
        (ROOT / "notebooks" / f"renew2_{mode}.ipynb").write_text(
            json.dumps(build(train), indent=1) + "\n", encoding="utf8"
        )
