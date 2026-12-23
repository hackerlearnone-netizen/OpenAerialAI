"""Build identical private comparison workers for Kaggle and Colab."""

import ast
import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "notebooks"


def payload():
    code = "".join(
        json.loads((DIR / "kaggle_renew2831_queue.ipynb").read_bytes())["cells"][-1][
            "source"
        ]
    )
    args = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in ast.parse(code).body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "")
        in ("PAYLOAD", "RUNNER", "SOURCE", "VERSION")
    }
    raw = base64.b64decode(args["PAYLOAD"], validate=True)
    if (
        hashlib.sha256(raw + (args["RUNNER"] + args["VERSION"]).encode()).hexdigest()
        != args["SOURCE"]
    ):
        raise ValueError("Changed parent archive")
    buf = io.BytesIO(raw)
    with zipfile.ZipFile(buf, "a") as z:
        z.writestr(
            zipfile.ZipInfo("visarena.py"),
            (ROOT / "experiments/visarena.py").read_text(encoding="utf8"),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    return buf.getvalue()


LAUNCH = """
import base64,hashlib,os,signal,subprocess,sys,tempfile,torch
from pathlib import Path
def launch():
    started=time.monotonic()
    deadline=started+60*MINUTES
    mounted=False
    token=None
    try:
        if REVIEWED is not True or PLAN not in ('open','references','all') or not 5<=MINUTES<=360:
            raise ValueError("Review the licenses, task and session limits in docs/VISDRONE_ARENA.md")
        if TRAIN!=torch.cuda.is_available():raise ValueError("Choose the correct CPU or GPU runtime")
        if KAGGLE:
            root=Path('/kaggle/working')
            if not root.is_dir(): raise ValueError("Use Kaggle")
        else:
            from google.colab import drive
            drive.mount('/content/drive')
            mounted=True
            root=Path('/content/drive/MyDrive/OpenAerialAI/visarena-v1')
            root.mkdir(parents=True,exist_ok=True)
            if TRAIN:
                if not 0<CU_PER_HOUR<1000:raise ValueError("Set CU_PER_HOUR")
                if not (root/('visarena-'+PLAN)/'ready.json').exists():raise ValueError("Prepare on CPU first")
                budget=root.parent/'sensors-next'/'budget.json'
                budget.parent.mkdir(exist_ok=True)
                token,deadline=reserve_budget(budget,'visarena-'+PLAN,torch.cuda.get_device_name(),CU_PER_HOUR,started,MINUTES,time.monotonic())
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            archive=tmp/'worker.zip'
            raw=base64.b64decode(PAYLOAD,validate=True)
            if hashlib.sha256(raw).hexdigest()!=SOURCE:raise ValueError("Invalid worker")
            archive.write_bytes(raw)
            libs=tmp/'lib'
            packages=['pycocotools==2.0.11','safetensors>=0.5,<1']
            if PLAN!='open':
                packages.append(("onnxruntime-gpu==1.32.0" if torch.version.cuda.startswith("13.") else "onnxruntime-gpu==1.23.2") if TRAIN else "onnxruntime==1.32.0")
            subprocess.run([sys.executable,'-m','pip','install','--target',str(libs),'--no-deps','-q',*packages],check=True)
            env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(archive),str(libs)]),PYTHONUNBUFFERED="1",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1")
            remaining=(deadline-time.monotonic())/60
            if remaining<=0:raise RuntimeError("Session limit reached during setup")
            cmd=[sys.executable,'-u','-m','visarena',str(root),'queue' if TRAIN else 'prepare',PLAN,SOURCE,str(remaining),str(RESUME_FROM_PRIVATE_OUTPUT)]
            proc=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
            def stream():
                for line in proc.stdout: print(line,end='',flush=True)
                return proc.wait()
            try:
                status=stream()
            except KeyboardInterrupt:
                print("Waiting for checkpoint. Do not interrupt again.")
                proc.send_signal(signal.SIGINT)
                status=stream()
            if status not in (0,75):raise RuntimeError(f"VisDrone worker exited {status}. See traceback above.")
    finally:
        try:
            if token:settle_budget(budget,token,time.monotonic()-started)
        finally:
            try:
                if mounted:drive.flush_and_unmount()
            finally:
                if not KAGGLE and TRAIN and torch.cuda.is_available():
                    from google.colab import runtime
                    runtime.unassign()
launch()
"""


def build():
    raw = payload()
    sha = hashlib.sha256(raw).hexdigest()
    data = "".join(
        f'    "{line}"\n' for line in textwrap.wrap(base64.b64encode(raw).decode(), 120)
    )
    budget = "".join(
        json.loads((DIR / "renew_queue.ipynb").read_bytes())["cells"][-1]["source"]
    ).split("\nTRAIN=True")[0]
    for kaggle in (True, False):
        for train in (True, False):
            plan = "open" if kaggle else "references"
            name = (
                ("kaggle_" if kaggle else "")
                + "visarena_"
                + ("queue" if train else "prepare")
            )
            settings = f'REVIEWED = False\nPLAN = "{plan}"\nMINUTES = {90 if train else 180}\nRESUME_FROM_PRIVATE_OUTPUT = False\nCU_PER_HOUR = 0.0\n'
            code = (
                budget
                + f"\nKAGGLE={kaggle}\nTRAIN={train}\nSOURCE={sha!r}\nPAYLOAD=(\n{data})\n"
                + LAUNCH
            )
            compile(code, name, "exec")
            nb = {
                "nbformat": 4,
                "nbformat_minor": 5,
                "metadata": {
                    "kernelspec": {"name": "python3", "display_name": "Python 3"}
                },
                "cells": [
                    {
                        "id": "intro",
                        "cell_type": "markdown",
                        "metadata": {},
                        "source": [
                            "# Private VisDrone transfer study | " + name + "\n",
                            "Read [inputs, credits and restrictions](https://github.com/hackerlearnone-netizen/OpenAerialAI/blob/main/docs/VISDRONE_ARENA.md). Private academic comparison only. No uploads.",
                        ],
                    }
                ],
            }
            for key, text in [("settings", settings), ("run", code)]:
                nb["cells"].append(
                    {
                        "id": key,
                        "cell_type": "code",
                        "source": text.splitlines(True),
                        "metadata": {},
                        "outputs": [],
                        "execution_count": None,
                    }
                )
            (DIR / (name + ".ipynb")).write_text(
                json.dumps(nb, indent=1) + "\n", encoding="utf8"
            )


if __name__ == "__main__":
    build()
