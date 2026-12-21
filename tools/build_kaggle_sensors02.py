"""Build a standalone dual T4 continuation notebook."""

import base64
import hashlib
import json
import textwrap

from build_studies import ROOT, notebook, snapshot


def build():
    raw = snapshot([ROOT / "src", ROOT / "experiments"], extra=("hl", "arena", "sensors", "sensors02"))
    record = (ROOT / "results/sensors01_summary.json").read_text(encoding="utf8")
    runner = (ROOT / "tools/kaggle_sensors02.py").read_text(encoding="utf8")
    sha = hashlib.sha256(raw + runner.encode() + record.encode()).hexdigest()
    title = """# Sensors02 on Kaggle T4 x2
Attach private Sensors01 CPU output and private Sensors01 training output. Review [instructions and data terms](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/SENSORS02.md). Enable Internet for the optional pretrained SAR model. Save outputs privately. To resume in a new session, also attach the latest trusted Sensors02 training output and enable RESUME_FROM_PRIVATE_OUTPUT."""
    settings = """REVIEWED = False
MINUTES = 90
PRETRAINED_SAR = True
RESUME_FROM_PRIVATE_OUTPUT = False
"""
    code = """import base64,hashlib,os,sys,tempfile,subprocess,signal
from pathlib import Path
if REVIEWED is not True:
    raise PermissionError("Review dataset and model terms and attach your private outputs.")
if type(MINUTES) is not int or not 5 <= MINUTES <= 360:
    raise ValueError("Choose 5 to 360 minutes.")
if not Path("/kaggle/working").is_dir():
    raise RuntimeError("Use a private Kaggle notebook.")
"""
    code += f"SOURCE={sha!r}\nRUNNER={runner!r}\nRECORD={record!r}\nPAYLOAD=(\n"
    code += (
        "".join(f'    "{line}"\n' for line in textwrap.wrap(base64.b64encode(raw).decode(), 120)) + ")\n"
    )
    code += """
with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)
    raw=base64.b64decode(PAYLOAD,validate=True)
    if hashlib.sha256(raw+RUNNER.encode()+RECORD.encode()).hexdigest()!=SOURCE:
        raise ValueError("Notebook payload mismatch")
    archive=folder/"src.zip"
    archive.write_bytes(raw)
    script=folder/"run.py"
    script.write_text(RUNNER)
    (folder/"record.json").write_text(RECORD)
    env=dict(os.environ,PYTHONPATH=str(archive),PYTHONUNBUFFERED="1",OMP_NUM_THREADS="2")
    args=[sys.executable,"-u",str(script),SOURCE,str(MINUTES),str(RESUME_FROM_PRIVATE_OUTPUT),str(PRETRAINED_SAR)]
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
        raise RuntimeError(f"Sensors02 exited with status {status}")
"""
    return notebook(title, settings, code)


if __name__ == "__main__":
    (ROOT / "notebooks/kaggle_sensors02.ipynb").write_text(
        json.dumps(build(), indent=1) + "\n", encoding="utf8"
    )
