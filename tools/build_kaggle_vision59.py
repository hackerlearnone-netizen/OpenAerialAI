"""Build a standalone dual T4 continuation notebook."""

import base64
import hashlib
import io
import json
import textwrap
import zipfile

from build_studies import ROOT, notebook, snapshot


def build(train):
    version = "vision59"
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
            "vision4",
            "vision59",
        ),
    )

    # Limit the dependency on Vision4 to its pure model and metric modules.
    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(buf, "w") as dst:
        for item in src.infolist():
            name = item.filename
            if name.startswith("vision4/") and name not in (
                "vision4/retrieval.py",
                "vision4/tracking.py",
                "vision4/__init__.py",
            ):
                continue
            dst.writestr(item, b"" if name == "vision4/__init__.py" else src.read(item))
    raw = buf.getvalue()

    def record(name):
        return json.loads((ROOT / f"results/{name}_summary.json").read_text())

    v = record("vision4")
    refs = dict(
        cpu=v["cpu_sha"],
        vehicle=v["weights"]["reid/dual/best.safetensors"],
        thermal={
            k.split("/")[0]: val
            for k, val in record("sensors09")["weights"].items()
            if k.endswith("/best.safetensors")
        },
    )
    runner = (ROOT / "tools/kaggle_vision59.py").read_text(encoding="utf8")
    runner = runner.replace("REFS = None", "REFS = " + repr(refs))
    sha = hashlib.sha256(raw + runner.encode() + version.encode()).hexdigest()
    mode = "queue" if train else "prepare"
    title = "# Vision5-9 | Search, cross-camera Re-ID, tracking, thermal and integration | " + (
        "T4 x2. Attach the matching private CPU output. Save training outputs privately."
        if train
        else "CPU. Enable Internet. Attach Vision4b CPU + GPU, Sensors09 thermal GPU and VeRi. Vision3 GPU optional."
    )

    title += (
        " [Run guide](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/VISION59.md)"
    )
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
        "".join(f'    "{line}"\n' for line in textwrap.wrap(base64.b64encode(raw).decode(), 120)) + ")\n"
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
        raise RuntimeError(f"Vision5-9 exited with status {status}")
"""
    return notebook(title, settings, code)


if __name__ == "__main__":
    for train, mode in [(False, "prepare"), (True, "queue")]:
        (ROOT / "notebooks" / f"kaggle_vision59_{mode}.ipynb").write_text(
            json.dumps(build(train), indent=1) + "\n", encoding="utf8"
        )
