"""Build the paired Colab notebooks using the Maps04 launcher."""

import base64
import hashlib
import json
import textwrap

from build_dg import ROOT, build, snapshot


def pair(train):
    nb = build(train, maps04=True)
    cells = nb["cells"]
    title = "GPU queue on L4 or A100" if train else "CPU preparation"
    action = "atlas" if train else "prepare-atlas"
    cells[0]["source"] = [
        f"# Maps05-07 and Champions02-03 | {title}\n",
        "[Run guide and sources](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/ATLAS.md)\n",
        f"Use the original private Drive. Review the inputs and enter `{action}` in APPROVED_ACTION. Keep all outputs private.\n",
        "Resume with the same RUN_ID. Run one session at a time."
        if train
        else "Wait for Ready for Atlas and Drive sync before using the GPU queue.",
    ]
    raw = snapshot(
        [ROOT / "src", ROOT / "experiments"],
        extra=("hl", "arena", "maps", "maps23", "maps04", "atlas"),
    )
    code = "".join(cells[-1]["source"]).replace("maps04", "atlas")
    cells[1]["source"] = [l.replace("maps04", "atlas") for l in cells[1]["source"]]
    start = code.index("SOURCE_SHA=")
    child = code.index("CHILD=", start)
    stop = code.index("\n)\n", code.index("PAYLOAD=(", child))
    lines = textwrap.wrap(base64.b64encode(raw).decode(), 120)
    code = (
        code[:start]
        + f"SOURCE_SHA={hashlib.sha256(raw).hexdigest()!r}\n"
        + code[child : code.index("PAYLOAD=(", child)]
        + "PAYLOAD=(\n"
        + "\n".join(f'    "{line}"' for line in lines)
        + code[stop:]
    )
    cells[-1]["source"] = code.splitlines(True)
    for cell in cells[1:]:
        compile("".join(cell["source"]), "colab", "exec")
    return nb


if __name__ == "__main__":
    for train, name in ((False, "prepare"), (True, "queue")):
        (ROOT / "notebooks" / f"atlas_{name}.ipynb").write_text(
            json.dumps(pair(train), indent=1) + "\n", encoding="utf8"
        )
