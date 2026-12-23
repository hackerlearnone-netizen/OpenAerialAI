"""Extend pinned, previously tested Colab and Kaggle runtime archives."""

import ast
import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(kaggle, train):
    stage = "queue" if train else "prepare"
    name = "kaggle_renew1819_queue" if kaggle else "sensors55_62_" + stage
    nb = json.loads((ROOT / "notebooks" / (name + ".ipynb")).read_bytes())
    cells = nb["cells"]
    code = "".join(cells[-1]["source"])
    fields = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in ast.parse(code).body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "")
        in ("SOURCE", "PAYLOAD", "VERSION", "RUNNER", "WORKER")
    }
    raw = base64.b64decode(fields["PAYLOAD"], validate=True)
    extra = (fields["RUNNER"] + fields["VERSION"]).encode() if kaggle else b""
    if hashlib.sha256(raw + extra).hexdigest() != fields["SOURCE"]:
        raise ValueError("Changed reference archive")
    src = "renew2427.py" if kaggle else "sensors6370/__init__.py"
    buffer = io.BytesIO(raw)
    with zipfile.ZipFile(buffer, "a") as z:
        z.writestr(
            zipfile.ZipInfo(src),
            (ROOT / "experiments" / src).read_text(encoding="utf8"),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    raw = buffer.getvalue()
    suffix = code[code.index("\n)\n", code.index("PAYLOAD=(")) :]
    prefix = code[: code.index("SOURCE=")]
    if kaggle:
        cells[0]["source"] = [
            "# Private Renew24-27 | " + stage + " | See docs/RENEW2427.md"
        ]
        prefix = prefix.replace("renew1819", "renew2427").replace(
            "MODE='queue'", f"MODE='{stage}'"
        )
        runner = """import sys,time,torch
from hl.checkpoint import Pause
from renew2427 import prepare,run
try:
    if sys.argv[2]=='prepare':
        if torch.cuda.is_available(): raise ValueError("Select CPU")
        prepare(sys.argv[3],time.monotonic()+int(sys.argv[4])*60)
    else:
        run(sys.argv[3],int(sys.argv[4]),sys.argv[5]=='True')
except Pause:
    print("Paused. Preserve all private files and resume.")
"""
        extra = (runner + "renew2427").encode()
        prefix += f"RUNNER={runner!r}\n"
        suffix = suffix.replace("Renew18-19", "Renew24-27")
    else:
        cells[0]["source"] = [
            "# Private Sensors63-70 and Router V17 | "
            + stage
            + " | See docs/SENSORS63_70.md"
        ]
        cells[1]["source"] = [
            line.replace(str(list(range(55, 63))), str(list(range(63, 71))))
            for line in cells[1]["source"]
        ]
        worker = fields["WORKER"]
        worker = worker[worker.index("import sys,json,torch,os") :].replace(
            "sensors5562", "sensors6370"
        )
        if train:
            worker = (
                worker[: worker.index('        panels=scores["62"]')]
                + '        write(out/"summary.json",scores)\n'
                + worker[worker.index('        print("Complete.') :]
            )
        start = suffix.index('WORKER = """')
        stop = suffix.index('"""', start + 12) + 3
        suffix = suffix[:start] + f"WORKER = {worker!r}" + suffix[stop:]
        suffix = (
            suffix.replace("sensors5562", "sensors6370")
            .replace("range(55,63)", "range(63,71)")
            .replace("55 through 62", "63 through 70")
        )
    sha = hashlib.sha256(raw + extra).hexdigest()
    lines = "".join(
        f'    "{l}"\n' for l in textwrap.wrap(base64.b64encode(raw).decode(), 120)
    )
    code = prefix + f"SOURCE={sha!r}\nPAYLOAD=(\n" + lines.rstrip() + suffix
    compile(code, name, "exec")
    cells[-1]["source"] = code.splitlines(True)
    return nb


if __name__ == "__main__":
    for kaggle, key in [(True, "kaggle_renew2427"), (False, "sensors63_70")]:
        for train, stage in [(True, "queue"), (False, "prepare")]:
            (ROOT / "notebooks" / f"{key}_{stage}.ipynb").write_text(
                json.dumps(build(kaggle, train), indent=1) + "\n", encoding="utf8"
            )
