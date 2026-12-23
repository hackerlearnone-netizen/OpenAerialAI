"""Extend the frozen V17 archive with the V18 private routing experiment."""

import ast
import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(stage):
    nb = json.loads((ROOT / f"notebooks/sensors63_70_{stage}.ipynb").read_bytes())
    cells = nb["cells"]
    cells[0]["source"] = [
        "# Private Sensors71-72 and Router V18 | " + stage + " | See docs/ROUTER_V18.md"
    ]
    cells[1]["source"] = [
        l.replace(str(list(range(63, 71))), "[71, 72]") for l in cells[1]["source"]
    ]
    code = "".join(cells[-1]["source"])
    args = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in ast.parse(code).body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "") in ("PAYLOAD", "SOURCE")
    }
    raw = base64.b64decode(args["PAYLOAD"], validate=True)
    if hashlib.sha256(raw).hexdigest() != args["SOURCE"]:
        raise ValueError("Invalid V17 archive")
    buf = io.BytesIO(raw)
    with zipfile.ZipFile(buf, "a") as z:
        z.writestr(
            zipfile.ZipInfo("sensors7172.py"),
            (ROOT / "experiments/sensors7172.py").read_text(encoding="utf8"),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    raw = buf.getvalue()
    payload = "".join(
        f'    "{line}"\n' for line in textwrap.wrap(base64.b64encode(raw).decode(), 120)
    )
    code = (
        code[: code.index("SOURCE=")]
        + f"SOURCE={hashlib.sha256(raw).hexdigest()!r}\nPAYLOAD=(\n"
        + payload.rstrip()
        + code[code.index("\n)\n", code.index("PAYLOAD=(")) :]
    )
    code = (
        code.replace("sensors6370", "sensors7172")
        .replace("range(63,71)", "range(71,73)")
        .replace("63 through 70", "71 through 72")
    )
    compile(code, stage, "exec")
    cells[-1]["source"] = code.splitlines(True)
    return nb


if __name__ == "__main__":
    for stage in ("prepare", "queue"):
        (ROOT / f"notebooks/sensors71_72_{stage}.ipynb").write_text(
            json.dumps(build(stage), indent=1) + "\n", encoding="utf8"
        )
