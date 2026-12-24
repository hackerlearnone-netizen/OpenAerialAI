"""Extend the frozen Renew32-35 dependencies with one private queue."""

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
    nb = json.loads((ROOT / "notebooks/kaggle_renew3235_queue.ipynb").read_bytes())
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
        tree = ast.parse((ROOT / "experiments/visarena.py").read_text(encoding="utf8"))
        geometry = "import torch\nfrom maps.data import pixels\nfrom PIL import Image\nfrom torchvision.ops import batched_nms\n"
        for node in tree.body:
            if (
                isinstance(node, ast.FunctionDef)
                and node.name in {"views", "frame", "group"}
            ) or (
                isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]) in {"(W, H)", "GROUPS"}
            ):
                geometry += ast.unparse(node) + "\n"
        archive.writestr(zipfile.ZipInfo("arena_geometry.py"), geometry)
        archive.writestr(
            zipfile.ZipInfo("renew3641.py"),
            (ROOT / "experiments/renew3641.py").read_text(encoding="utf8"),
            compress_type=zipfile.ZIP_DEFLATED,
        )
        archive.writestr(
            zipfile.ZipInfo("moe2024.py"),
            (ROOT / "experiments/moe2024.py").read_text(encoding="utf8"),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    raw = buf.getvalue()
    template = json.loads(
        (ROOT / "notebooks" / f"kaggle_renew2427_{stage}.ipynb").read_bytes()
    )
    template["cells"][0]["source"] = [
        f"# Private MoE V20-24 and Renew39 replay | {stage} | See docs/MOE_V20_24.md"
    ]
    code = "".join(template["cells"][-1]["source"])
    prefix = (
        code[: code.index("SOURCE=")]
        .replace("renew2427", "moe2024")
        .replace("int(sys.argv[4])*60)", "int(sys.argv[4])*60,sys.argv[5]==str(True))")
    )
    runner = ast.literal_eval(
        next(
            n.value
            for n in ast.parse(prefix).body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "RUNNER"
        )
    )
    sha = hashlib.sha256(raw + runner.encode() + b"moe2024").hexdigest()
    lines = textwrap.wrap(base64.b64encode(raw).decode(), 120)
    payload = "".join(f'    "{line}"\n' for line in lines)
    code = (
        prefix
        + f"SOURCE={sha!r}\nPAYLOAD=(\n{payload})\n"
        + code[code.index("with tempfile.TemporaryDirectory()") :].replace(
            "Renew24-27", "MoE V20-24"
        )
    )
    compile(code, stage, "exec")
    template["cells"][-1]["source"] = code.splitlines(True)
    return template


if __name__ == "__main__":
    for stage in ("prepare", "queue"):
        (ROOT / "notebooks" / f"kaggle_moe2024_{stage}.ipynb").write_text(
            json.dumps(build(stage), indent=1) + "\n", encoding="utf8"
        )
