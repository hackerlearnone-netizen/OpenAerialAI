"""Build a standalone dual T4 continuation notebook."""

import base64
import hashlib
import json
import textwrap

from build_studies import ROOT, notebook, snapshot


def build(train):
    version = "913"
    raw = snapshot(
        [ROOT / "src", ROOT / "experiments"],
        extra=("hl", "arena", "sensors", "sensors02", "maps", "sensors34", "sensors68", "sensors913"),
    )

    def prior(name):
        return json.loads((ROOT / f"results/sensors{name}_summary.json").read_text(encoding="utf8"))

    record = json.dumps(
        dict(
            runs=prior("68"),
            hit=prior("04")["cpu"]["tasks"],
            cpu_source=prior("03")["cpu_source"],
            cpu_sha=prior("03")["cpu_sha256"],
        ),
        separators=(",", ":"),
    )
    runner = (ROOT / "tools/kaggle_sensors913.py").read_text(encoding="utf8")
    sha = hashlib.sha256(raw + runner.encode() + record.encode() + version.encode()).hexdigest()
    mode = "queue" if train else "prepare"
    title = "# Sensors09 through Sensors13 | " + (
        "T4 x2. Attach the matching private CPU output. Save training outputs privately."
        if train
        else "CPU. Enable Internet and save the output privately."
    )
    if not train:
        title += " Attach Sensors03 CPU plus Sensors06-08 CPU and training outputs. Enable INCLUDE_FLIR only after checking training rights."
    title += " [Run guide](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/SENSORS913.md)"
    settings = "REVIEWED = False\n" + (
        "MINUTES = 90\nRESUME_FROM_PRIVATE_OUTPUT = False\n"
        if train
        else "INCLUDE_FLIR = False\nMINUTES = 180\nRESUME_FROM_PRIVATE_OUTPUT = False\n"
    )
    code = f"VERSION={version!r}\nMODE={mode!r}\n"
    code += """import base64,hashlib,os,sys,tempfile,subprocess,signal
from pathlib import Path
if REVIEWED is not True:
    raise PermissionError("Review dataset and model terms and attach your private outputs.")
if type(MINUTES) is not int or not 5 <= MINUTES <= 360:
    raise ValueError("Choose 5 to 360 minutes.")
if not Path("/kaggle/working").is_dir():
    raise RuntimeError("Use a private Kaggle notebook.")
"""
    if not train:
        code += 'subprocess.check_call([sys.executable,"-m","pip","install","-q","--no-deps","laspy==2.7.0","lazrs==0.9.0"])\n'
        code += 'os.environ["S913_THERMAL"]=str(INCLUDE_FLIR is True)\n'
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
    for train, mode in [(False, "prepare"), (True, "queue")]:
        (ROOT / "notebooks" / f"kaggle_sensors09_13_{mode}.ipynb").write_text(
            json.dumps(build(train), indent=1) + "\n", encoding="utf8"
        )
