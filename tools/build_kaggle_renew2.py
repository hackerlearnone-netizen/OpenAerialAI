"""Build a standalone dual T4 continuation notebook."""

import base64
import hashlib
import json
import textwrap

from build_studies import ROOT, notebook, snapshot


def build(train, version="renew2"):
    latest = version == "renew711"
    frontier = version == "renew36" or latest
    e2e = version == "vehicle_e2e" or frontier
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
            "sensorsnext",
            "renew",
            "renew2",
            *(("vehicle_e2e",) if e2e else ()),
            *(("frontier",) if frontier else ()),
            *(("renew711",) if latest else ()),
        ),
    )

    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(buf, "w") as dst:
        for item in src.infolist():
            if item.filename in ("vision3/data.py", "sensorsnext/data.py"):
                continue
            data = src.read(item)
            if item.filename == "vision3/__init__.py":
                data = data.replace(b"from .data import prepare as prepare", b"")
            dst.writestr(item, data)
    raw = buf.getvalue()
    runner = (ROOT / "tools/kaggle_renew2.py").read_text(encoding="utf8")
    if e2e:
        runner = "import sys\nfrom vehicle_e2e.run import run\n_,_,mode,source,minutes,resume=sys.argv\nrun(source,mode,int(minutes),resume=='True')\n"
    if frontier:
        runner = runner.replace("vehicle_e2e.run", "frontier.detection")
    if latest:
        runner = runner.replace("frontier.detection", "renew711.run")
    sha = hashlib.sha256(raw + runner.encode() + version.encode()).hexdigest()
    mode = "queue" if train else "prepare"
    title = "# TUFSeg and UEIKAP | Independent initialization | " + (
        "T4 x2. Attach the matching private CPU output. Save training outputs privately."
        if train
        else "CPU. Enable Internet. Save the output privately."
    )

    title += " [Run guide](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/RETRAIN2.md)"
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
        raise RuntimeError(f"TUFSeg and UEIKAP exited with status {status}")
"""
    if e2e:
        title = (
            "# Vehicle tracking | Private "
            + (
                "GPU queue. Attach CPU output and private Renew detector output."
                if train
                else "CPU preparation. Enable Internet."
            )
            + " [Guide](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/VEHICLE_E2E.md)"
        )
        code = (
            code.replace("TUFSeg and UEIKAP", "Vehicle evaluation")
            .replace("both workers", "the worker")
            .replace(
                'OMP_NUM_THREADS="2"', 'OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1"'
            )
        )
    if frontier:
        title = (
            "# Renew3–6 and Vehicle E2E V2 | Private "
            + ("T4 x2 queue" if train else "CPU audit")
            + " | [Run guide](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/FRONTIER.md)"
        )
    if latest:
        title = (
            "# Renew7–11 | Vehicle E2E V3 and Router V12 | Private "
            + ("T4 x2" if train else "CPU preparation with Internet")
            + " | [Inputs and run guide](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/RENEW711.md)"
        )
    return notebook(title, settings, code)


if __name__ == "__main__":
    for train, mode in [(False, "prepare"), (True, "queue")]:
        (ROOT / "notebooks" / f"kaggle_renew2_{mode}.ipynb").write_text(
            json.dumps(build(train), indent=1) + "\n", encoding="utf8"
        )
