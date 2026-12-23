"""Build the paired Colab notebooks using the Maps04 launcher."""

import ast
import base64
import hashlib
import json
import textwrap

from build_dg import ROOT, build, snapshot


def pair(train):
    nb = build(train, maps04=True)
    cells = nb["cells"]
    title = "GPU queue on L4 or A100" if train else "CPU preparation"
    action = "fsp" if train else "prepare-fsp"
    cells[0]["source"] = [
        f"# Fusion and Spatial | {title}\n",
        "[Run guide and sources](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/FSP.md)\n",
        f"Use the original private Drive. Review the inputs and enter `{action}` in APPROVED_ACTION. Keep all outputs private.\n",
        "Resume with the same RUN_ID. Run one session at a time."
        if train
        else "Wait for Ready for Fusion and Spatial and Drive sync before using the GPU queue.",
    ]
    raw = snapshot(
        [ROOT / "src", ROOT / "experiments"],
        extra=("hl", "arena", "fsp"),
    )
    code = "".join(cells[-1]["source"]).replace("maps04", "fsp")
    cells[1]["source"] = [l.replace("maps04", "fsp") for l in cells[1]["source"]]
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
    if not train:
        line = '    drive.mount("/content/drive")'
        prompt = """    from google.colab import files
    private=Path("/content/drive/MyDrive/OpenAerialAI/adaptation-v1/fsp-v1/data/fusion-private.zip")
    def valid_bundle(path):
        try:
            with zipfile.ZipFile(path) as z:
                return all(z.getinfo(key).file_size < 3000000 and hashlib.sha256(z.read(key)).hexdigest()==sha for key,sha in BUNDLE_HASHES.items())
        except (KeyError,OSError,zipfile.BadZipFile):
            return False
    if not valid_bundle(private):
        print("Select fusion-private.zip from artifacts/fsp-private. Keep it private.",flush=True)
        selected=files.upload()
        if len(selected)!=1:
            raise ValueError("Select the single private zip")
        raw=next(iter(selected.values()))
        if len(raw)>6_000_000:
            raise ValueError("Unexpected zip size")
        private.parent.mkdir(exist_ok=True,parents=True)
        tmp=private.with_suffix(".tmp")
        tmp.write_bytes(raw)
        if not valid_bundle(tmp):
            raise ValueError("Use the original private Vision3 zip.")
        tmp.replace(private)
"""
        data = ast.parse((ROOT / "experiments/fsp/data.py").read_text(encoding="utf8"))
        hashes = next(
            ast.literal_eval(n.value)
            for n in data.body
            if isinstance(n, ast.Assign)
            and getattr(n.targets[0], "id", "") == "PRIVATE"
        )
        prompt = "    BUNDLE_HASHES=" + repr(hashes) + "\n" + prompt
        if line not in code:
            raise ValueError("No Drive mount")
        code = code.replace(line, line + "\n" + prompt)
    cells[-1]["source"] = code.splitlines(True)
    for cell in cells[1:]:
        compile("".join(cell["source"]), "colab", "exec")
    return nb


if __name__ == "__main__":
    for train, name in ((False, "prepare"), (True, "queue")):
        (ROOT / "notebooks" / f"fsp_{name}.ipynb").write_text(
            json.dumps(pair(train), indent=1) + "\n", encoding="utf8"
        )
