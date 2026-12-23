"""Extend the frozen Renew12-17 dependencies with one private queue."""

import ast
import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    nb = json.loads((ROOT / "notebooks/kaggle_renew1217_queue.ipynb").read_bytes())
    nb["cells"][0]["source"] = [
        "# Private Renew18-19 | Paired image retention | Dual T4"
    ]
    code = "".join(nb["cells"][-1]["source"])
    args = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in ast.parse(code).body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "")
        in {"PAYLOAD", "RUNNER", "VERSION", "SOURCE"}
    }
    raw = base64.b64decode(args["PAYLOAD"], validate=True)
    if (
        hashlib.sha256(
            raw + args["RUNNER"].encode() + args["VERSION"].encode()
        ).hexdigest()
        != args["SOURCE"]
    ):
        raise ValueError("Invalid parent archive")
    buf = io.BytesIO(raw)
    with zipfile.ZipFile(buf, "a") as archive:
        archive.writestr(
            zipfile.ZipInfo("renew1819.py"),
            (ROOT / "experiments/renew1819.py").read_text(encoding="utf8"),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    raw = buf.getvalue()
    runner = args["RUNNER"].replace("renew1217.run", "renew1819")
    sha = hashlib.sha256(raw + runner.encode() + b"renew1819").hexdigest()
    lines = textwrap.wrap(base64.b64encode(raw).decode(), 120)
    payload = "".join(f'    "{line}"\n' for line in lines)
    code = (
        code[: code.index("SOURCE=")].replace("renew1217", "renew1819")
        + f"SOURCE={sha!r}\nRUNNER={runner!r}\nPAYLOAD=(\n{payload})\n"
        + code[code.index("with tempfile.TemporaryDirectory()") :].replace(
            "Vehicle evaluation", "Renew18-19"
        )
    )
    compile(code, "queue", "exec")
    nb["cells"][-1]["source"] = code.splitlines(True)
    return nb


if __name__ == "__main__":
    (ROOT / "notebooks/kaggle_renew1819_queue.ipynb").write_text(
        json.dumps(build(), indent=1) + "\n", encoding="utf8"
    )
