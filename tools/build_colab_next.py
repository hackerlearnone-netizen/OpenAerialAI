"""Extend the frozen V18 archive with the V19 private routing experiment."""

import ast
import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sensors(stage):
    nb = json.loads((ROOT / f"notebooks/sensors71_72_{stage}.ipynb").read_bytes())
    cells = nb["cells"]
    cells[0]["source"] = [
        "# Private Sensors73-75 and Router V19 | " + stage + " | See docs/COLAB_NEXT.md"
    ]
    cells[1]["source"] = [
        l.replace("[71, 72]", "[73, 74, 75]") for l in cells[1]["source"]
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
        raise ValueError("Invalid V18 archive")
    buf = io.BytesIO(raw)
    with zipfile.ZipFile(buf, "a") as z:
        z.writestr(
            zipfile.ZipInfo("sensors7375.py"),
            (ROOT / "experiments/sensors7375.py").read_text(encoding="utf8"),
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
        code.replace("sensors7172", "sensors7375")
        .replace("range(71,73)", "range(73,76)")
        .replace("71 through 72", "73 through 75")
    )
    compile(code, stage, "exec")
    cells[-1]["source"] = code.splitlines(True)
    return nb


def detection(stage):
    import build_visarena as parent

    with zipfile.ZipFile(io.BytesIO(parent.payload())) as z:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as out:
            for name in z.namelist():
                if name == "visarena.py":
                    tree = ast.parse(z.read(name))
                    tree.body = [
                        n
                        for n in tree.body
                        if isinstance(n, (ast.Import, ast.ImportFrom))
                        or isinstance(n, ast.Assign)
                        and ast.unparse(n.targets[0]) in {"(W, H)", "DOMAINS", "GROUPS"}
                        or isinstance(n, ast.FunctionDef)
                        and n.name
                        in {"frame", "group", "views", "evaluate", "benchmark"}
                    ]
                    content = ast.unparse(tree).encode()
                else:
                    content = z.read(name)
                out.writestr(
                    zipfile.ZipInfo(name), content, compress_type=zipfile.ZIP_DEFLATED
                )
            out.writestr(
                zipfile.ZipInfo("audit_visarena.py"),
                (ROOT / "tools/audit_visarena.py")
                .read_text(encoding="utf8")
                .split("def audit(")[0],
            )
            for name, path in [
                ("paired_water", "fsp/paired"),
                ("colab_transfer", "colab_transfer"),
            ]:
                out.writestr(
                    zipfile.ZipInfo(name + ".py"),
                    (ROOT / "experiments" / (path + ".py")).read_text(encoding="utf8"),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
    raw = buf.getvalue()
    nb = json.loads((ROOT / f"notebooks/visarena_{stage}.ipynb").read_bytes())
    cells = nb["cells"]
    cells[0]["source"] = [
        "# Private Colab transfer or Fusion02 | " + stage + " | See docs/COLAB_NEXT.md"
    ]
    cells[1]["source"] = [
        line.replace('"references"', '"detection"')
        for line in cells[1]["source"]
        if "RESUME_FROM" not in line
    ]
    code = "".join(cells[-1]["source"]).split("SOURCE=")[0]
    data = "".join(
        f'    "{line}"\n' for line in textwrap.wrap(base64.b64encode(raw).decode(), 120)
    )
    launch = (
        parent.LAUNCH.replace(
            "('open','references','all')",
            "('transfer','foundation','fusion','detection','all')",
        )
        .replace("VISDRONE_ARENA", "COLAB_NEXT")
        .replace("visarena-v1", "colab-next-v1")
        .replace("'visarena',str(root)", "'colab_transfer',str(root)")
        .replace("str(RESUME_FROM_PRIVATE_OUTPUT)", "'False'")
    )
    launch = (
        launch[: launch.index("            if PLAN!=")]
        + launch[launch.index("            subprocess.run") :]
    )
    code += f"SOURCE={hashlib.sha256(raw).hexdigest()!r}\nPAYLOAD=(\n{data})\n" + launch
    compile(code, stage, "exec")
    cells[-1]["source"] = code.splitlines(True)
    return nb


if __name__ == "__main__":
    for stage in ("prepare", "queue"):
        for name, fn in [("sensors73_75", sensors), ("colab_next", detection)]:
            (ROOT / f"notebooks/{name}_{stage}.ipynb").write_text(
                json.dumps(fn(stage), indent=1) + "\n", encoding="utf8"
            )
