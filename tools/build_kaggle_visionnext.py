"""Build a standalone dual T4 continuation notebook."""

import base64
import hashlib
import json
import textwrap

from build_studies import ROOT, notebook, snapshot


def build(train):
    version = "visionnext"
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
            "vision1012",
            "vision131617",
            "visionnext",
        ),
    )

    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(buf, "w") as dst:
        for item in src.infolist():
            if item.filename == "vision3/data.py":
                continue
            data = src.read(item)
            if item.filename == "vision3/__init__.py":
                data = data.replace(b"from .data import prepare as prepare", b"")
            dst.writestr(item, data)
    raw = buf.getvalue()
    runner = (ROOT / "tools/kaggle_visionnext.py").read_text(encoding="utf8")
    sha = hashlib.sha256(raw + runner.encode() + version.encode()).hexdigest()
    mode = "queue" if train else "prepare"
    title = "# Vision14/15/18/19 | Private detector comparison | " + (
        "T4 x2. Attach the matching private CPU output. Save training outputs privately."
        if train
        else "CPU. Attach Vision131617 CPU and completed Vision1012 + Vision131617 GPU outputs and save the output privately."
    )

    title += " [Run guide](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/VISIONNEXT.md)"
    settings = "REVIEWED = False\n" + (
        "MINUTES = 90\nRESUME_FROM_PRIVATE_OUTPUT = False\n"
        if train
        else "MINUTES = 180\nRESUME_FROM_PRIVATE_OUTPUT = False\n"
    )
    code = f"VERSION={version!r}\nMODE={mode!r}\n"
    code += """import base64,hashlib,os,sys,tempfile,subprocess,signal
from pathlib import Path
if REVIEWED is not True:
    raise PermissionError("Review dataset and model terms and settings.")
if type(MINUTES) is not int or not 5 <= MINUTES <= 360:
    raise ValueError("Choose 5 to 360 minutes.")
if not Path("/kaggle/working").is_dir():
    raise RuntimeError("Use a private Kaggle notebook.")
"""
    code += f"SOURCE={sha!r}\nRUNNER={runner!r}\nPAYLOAD=(\n"
    code += (
        "".join(
            f'    "{line}"\n'
            for line in textwrap.wrap(base64.b64encode(raw).decode(), 120)
        )
        + ")\n"
    )
    code += """
with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)
    raw=base64.b64decode(PAYLOAD,validate=True)
    if hashlib.sha256(raw+RUNNER.encode()+VERSION.encode()).hexdigest()!=SOURCE:
        raise ValueError("Notebook payload mismatch")
    archive=folder/"src.zip"
    archive.write_bytes(raw)
    script=folder/"run.py"
    script.write_text(RUNNER)
    env=dict(os.environ,PYTHONPATH=str(archive),PYTHONUNBUFFERED="1",OMP_NUM_THREADS="2")
    args=[sys.executable,"-u",str(script),VERSION,MODE,SOURCE,str(MINUTES),str(RESUME_FROM_PRIVATE_OUTPUT)]
    proc=subprocess.Popen(args,env=env,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    def stream():
        for line in proc.stdout:
            print(line,end="",flush=True)
        return proc.wait()
    try:
        status=stream()
    except KeyboardInterrupt:
        print("Waiting for both workers to save. Do not interrupt again.",flush=True)
        proc.send_signal(signal.SIGINT)
        status=stream()
    if status:
        raise RuntimeError(f"Vision14/15/18/19 exited with status {status}")
"""
    return notebook(title, settings, code)


if __name__ == "__main__":
    for train, mode in [(False, "prepare"), (True, "queue")]:
        (ROOT / "notebooks" / f"kaggle_visionnext_{mode}.ipynb").write_text(
            json.dumps(build(train), indent=1) + "\n", encoding="utf8"
        )
