"""Build a read-only Colab CPU diagnostic without model dependencies."""

import hashlib
import inspect
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "b88944b4d1d8ef538a9901d13f74c56d79264b0328b78950da4b20bb76825efd"


def inspect_root(root):
    print("DRIVE_ROOT =", repr(str(root)))
    runs = root / "auto-v1/runs"
    base = runs / "auto01"
    plan = base / "plan.json"
    lock = base / "locked.json"
    gate = base / "gate.json"
    summary = runs / "public-test01/summary.json"
    required = [
        "champions-v1/data/ready.json",
        "champions-v1/runs/champions01/weights.json",
        "atlas-v1/runs/atlas/champions03-137/best.safetensors",
        "dg-v1/data",
        "hl-v1/data",
    ]
    missing = [p for p in required if not (root / p).exists()]
    lanes = [
        k
        for k in ("ms", "resisc45")
        if not (runs / "followup01" / k / "ready.json").is_file()
    ]
    print("Missing preparation inputs:", missing)
    print("Missing Followup01 CPU lanes:", lanes)
    print(
        "Plan / lock / Public Test summary:",
        plan.is_file(),
        lock.is_file(),
        summary.is_file(),
    )
    if not plan.is_file():
        if any(
            p.exists()
            for p in [lock, gate, base / "runtime.json", runs / "public-test01"]
        ):
            return "STOP: Auto01 files without plan. Check Drive sync or restore the original plan."
        if missing:
            return "STOP: check account, DRIVE_ROOT and Drive sync."
        return "CPU: auto01_prepare if not already running. No need to repeat completed Followup01 lanes."
    raw = plan.read_bytes()
    if json.loads(raw).get("source") != SOURCE:
        return "STOP: different Auto01 revision."
    if not lock.is_file():
        if summary.exists():
            return "STOP: summary without lock. Check sync."
        if not gate.exists() and any(
            not (base / f"reference-{k}.safetensors").is_file()
            for k in ("eurosat", "aid", "ucmerced", "resisc45")
        ):
            return "STOP: missing training references. Check Drive sync."
        return "GPU: auto01_public_test after CPU preparation finishes and syncs."
    identity = json.loads(lock.read_bytes())
    if (
        identity.get("plan") != hashlib.sha256(raw).hexdigest()
        or not gate.is_file()
        or identity.get("gate") != hashlib.sha256(gate.read_bytes()).hexdigest()
        or not (base / "neighbors.safetensors").is_file()
    ):
        return "STOP: incomplete or inconsistent locked candidate. Check Drive sync."
    if not summary.is_file():
        return "GPU: finish or resume auto01_public_test before Followup01."
    if json.loads(summary.read_bytes()).get("source") != SOURCE:
        return "STOP: Public Test belongs to another revision."
    if lanes:
        return "CPU: followup01_prepare for missing lanes only."
    return "GPU: followup01_queue after other jobs finish. File checks only."


def build():
    code = (
        """from pathlib import Path
import json
import hashlib
from google.colab import drive
drive.mount("/content/drive")
"""
        + f"SOURCE={SOURCE!r}\n"
        + inspect.getsource(inspect_root)
        + """
home=Path("/content/drive/MyDrive")
root=Path(DRIVE_ROOT)
if not root.resolve().is_relative_to(home.resolve()):
    raise ValueError("Set DRIVE_ROOT under MyDrive")
project=home/"OpenAerialAI"
roots=[root]
for p in [project,*project.glob("*")]:
    if p!=root and (p/"auto-v1/runs/auto01/plan.json").is_file():
        roots.append(p)
for p in roots:
    try:
        print(inspect_root(p))
    except (OSError, ValueError, AttributeError) as error:
        print("STOP: check Drive files",type(error).__name__)
if len(roots)>1:
    print("Multiple roots found. Use the original Auto01 DRIVE_ROOT consistently. Do not merge folders.")
"""
    )
    compile(code, "auto01_status", "exec")
    from build_studies import notebook

    return notebook(
        "# Auto01 and Followup01 • CPU only, read-only checks\nNo downloads, training or changes to project files. Check active jobs separately.",
        'DRIVE_ROOT = "/content/drive/MyDrive/OpenAerialAI/adaptation-v1"\n',
        code,
    )


if __name__ == "__main__":
    (ROOT / "notebooks/auto01_status.ipynb").write_text(
        json.dumps(build(), indent=1) + "\n", encoding="utf8"
    )
