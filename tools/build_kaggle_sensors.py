"""Self-contained Kaggle CPU and dual T4 notebooks."""

import json
from build_studies import ROOT, notebook
from build_dg import build


def kaggle(train):
    colab = build(train, sensors=True)
    code = "".join(colab["cells"][2]["source"])
    payload = code[code.index("PAYLOAD=(") : code.index("from google.colab import drive")]
    sha = next(line for line in code.splitlines() if line.startswith("SOURCE_SHA="))
    mode = "queue" if train else "prepare"
    title = "Sensors on Kaggle | " + (
        "T4 x2. Attach the saved private CPU output as input. Save the training output privately."
        if train
        else "CPU. Enable internet for the pinned downloads and save a private version with outputs."
    )
    settings = "REVIEWED = False\nMINUTES = 90\nRESUME_FROM_PRIVATE_OUTPUT = False\n"
    runner = (ROOT / "tools/kaggle_sensors.py").read_text(encoding="utf8")
    setup = """import base64, hashlib, os, sys, subprocess, tempfile
from pathlib import Path
if REVIEWED is not True:
    raise PermissionError("Review dataset terms and use a private notebook.")
if not Path("/kaggle/working").is_dir():
    raise RuntimeError("Use Kaggle.")
"""
    launch = """
if MODE=="prepare":
    import importlib.util
    missing=[k for k in ("rasterio","safetensors") if importlib.util.find_spec(k) is None]
    if missing:
        subprocess.check_call([sys.executable,"-m","pip","install","-q",*missing])
with tempfile.TemporaryDirectory() as temp:
    archive=Path(temp)/"src.zip"
    archive.write_bytes(base64.b64decode(PAYLOAD,validate=True))
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise ValueError("Damaged source archive")
    script=Path(temp)/"run.py"
    script.write_text(RUNNER)
    env=dict(os.environ,PYTHONPATH=str(archive),PYTHONUNBUFFERED="1")
    child=subprocess.Popen([sys.executable,"-u",str(script),MODE,SOURCE_SHA,str(MINUTES),str(RESUME_FROM_PRIVATE_OUTPUT)],env=env,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    def stream():
        for line in child.stdout:
            print(line,end="",flush=True)
        return child.wait()
    try:
        status=stream()
    except KeyboardInterrupt:
        child.send_signal(2)
        status=stream()
    if status:
        raise RuntimeError(f"Sensors exited with status {status}")
"""
    return notebook(
        title, settings, setup + sha + "\n" + payload + f"MODE={mode!r}\nRUNNER={runner!r}\n" + launch
    )


if __name__ == "__main__":
    for train, name in ((False, "prepare"), (True, "queue")):
        (ROOT / "notebooks" / f"kaggle_sensors_{name}.ipynb").write_text(
            json.dumps(kaggle(train), indent=1) + "\n", encoding="utf8"
        )
