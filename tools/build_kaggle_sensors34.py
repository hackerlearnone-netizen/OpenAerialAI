"""Build a standalone dual T4 continuation notebook."""

import base64
import hashlib
import json
import textwrap

from build_studies import ROOT, notebook, snapshot


def build(version, train):
    raw = snapshot(
        [ROOT / "src", ROOT / "experiments"],
        extra=("hl", "arena", "sensors", "sensors02", "maps", "sensors34"),
    )
    record = json.loads((ROOT / "results/sensors02_summary.json").read_text())
    record["cpu"] = json.loads((ROOT / "results/sensors01_summary.json").read_text())["identity"][
        "ready"
    ]
    record = json.dumps(record if version == "04" else {})
    runner = (ROOT / "tools/kaggle_sensors34.py").read_text(encoding="utf8")
    sha = hashlib.sha256(raw + runner.encode() + record.encode() + version.encode()).hexdigest()
    mode = "queue" if train else "prepare"
    title = f"# Sensors{version} | " + (
        "T4 x2. Attach the matching private CPU output. Save training outputs privately."
        if train
        else "CPU. Enable Internet and save the output privately."
    )
    if not train and version == "04":
        title += " Attach both Sensors01 CPU output and Sensors02 training output."
    title += " [Run guide](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/SENSORS34.md)"
    settings = "REVIEWED = False\n" + (
        "MINUTES = 90\nRESUME_FROM_PRIVATE_OUTPUT = False\n" if train else ""
    )
    code = f"VERSION={version!r}\nMODE={mode!r}\n"
    if not train:
        code += "MINUTES=180\nRESUME_FROM_PRIVATE_OUTPUT=False\n"
    code += """import base64,hashlib,os,sys,tempfile,subprocess,signal
from pathlib import Path
if REVIEWED is not True:
    raise PermissionError("Review dataset and model terms and attach your private outputs.")
if type(MINUTES) is not int or not 5 <= MINUTES <= 360:
    raise ValueError("Choose 5 to 360 minutes.")
if not Path("/kaggle/working").is_dir():
    raise RuntimeError("Use a private Kaggle notebook.")
"""
    if not train and version == "03":
        code += 'subprocess.check_call([sys.executable,"-m","pip","install","-q","--no-deps","laspy==2.7.0","lazrs==0.9.0"])\n'
    code += f"SOURCE={sha!r}\nRUNNER={runner!r}\nRECORD={record!r}\nPAYLOAD=(\n"
    code += (
        "".join(f'    "{line}"\n' for line in textwrap.wrap(base64.b64encode(raw).decode(), 120)) + ")\n"
    )
    code += """
with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)
    raw=base64.b64decode(PAYLOAD,validate=True)
    if hashlib.sha256(raw+RUNNER.encode()+RECORD.encode()+VERSION.encode()).hexdigest()!=SOURCE:
        raise ValueError("Notebook payload mismatch")
    archive=folder/"src.zip"
    archive.write_bytes(raw)
    script=folder/"run.py"
    script.write_text(RUNNER)
    (folder/"record.json").write_text(RECORD)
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
        raise RuntimeError(f"Sensors exited with status {status}")
"""
    return notebook(title, settings, code)


if __name__ == "__main__":
    for v in ("03", "04"):
        for train, mode in [(False, "prepare"), (True, "queue")]:
            (ROOT / "notebooks" / f"kaggle_sensors{v}_{mode}.ipynb").write_text(
                json.dumps(build(v, train), indent=1) + "\n", encoding="utf8"
            )
