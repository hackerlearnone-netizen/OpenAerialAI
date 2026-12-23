"""Extend the frozen Renew20-23 dependencies with one private queue."""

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
    nb = json.loads((ROOT / "notebooks/kaggle_renew2023_queue.ipynb").read_bytes())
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
            zipfile.ZipInfo("renew2831.py"),
            (ROOT / "experiments/renew2831.py").read_text(encoding="utf8"),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    raw = buf.getvalue()
    template = json.loads(
        (ROOT / "notebooks" / f"kaggle_renew2427_{stage}.ipynb").read_bytes()
    )
    template["cells"][0]["source"] = [
        f"# Private Renew28-31 and Retrieval C/D | {stage} | See docs/RENEW2831.md"
    ]
    code = "".join(template["cells"][-1]["source"])
    prefix = (
        code[: code.index("SOURCE=")]
        .replace("renew2427", "renew2831")
        .replace("int(sys.argv[4])*60)", "int(sys.argv[4])*60,sys.argv[5]==str(True))")
    )
    runner = ast.literal_eval(
        next(
            n.value
            for n in ast.parse(prefix).body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "RUNNER"
        )
    )
    sha = hashlib.sha256(raw + runner.encode() + b"renew2831").hexdigest()
    lines = textwrap.wrap(base64.b64encode(raw).decode(), 120)
    payload = "".join(f'    "{line}"\n' for line in lines)
    code = (
        prefix
        + f"SOURCE={sha!r}\nPAYLOAD=(\n{payload})\n"
        + code[code.index("with tempfile.TemporaryDirectory()") :].replace(
            "Renew24-27", "Renew28-31"
        )
    )
    compile(code, stage, "exec")
    template["cells"][-1]["source"] = code.splitlines(True)
    return template


if __name__ == "__main__":
    for stage in ("prepare", "queue"):
        (ROOT / "notebooks" / f"kaggle_renew2831_{stage}.ipynb").write_text(
            json.dumps(build(stage), indent=1) + "\n", encoding="utf8"
        )
