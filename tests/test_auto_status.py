import hashlib
import json

from tools.build_auto_status import SOURCE, inspect_root


def test_missing_plan_and_recovery(tmp_path):
    root = tmp_path
    assert inspect_root(root).startswith("STOP")
    runs = root / "auto-v1/runs"
    for f in [
        "champions-v1/data/ready.json",
        "champions-v1/runs/champions01/weights.json",
        "atlas-v1/runs/atlas/champions03-137/best.safetensors",
        "dg-v1/data",
        "hl-v1/data",
    ]:
        p = root / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    assert inspect_root(root).startswith("CPU: auto01_prepare")
    base = runs / "auto01"
    base.mkdir(parents=True)
    gate = base / "gate.json"
    gate.write_bytes(b"{}")
    assert inspect_root(root).startswith("STOP")
    plan = base / "plan.json"
    plan.write_text(json.dumps({"source": SOURCE}), encoding="utf8")
    assert inspect_root(root).startswith("GPU: auto01_public_test")
    (base / "locked.json").write_text(
        json.dumps(
            {
                "plan": hashlib.sha256(plan.read_bytes()).hexdigest(),
                "gate": hashlib.sha256(gate.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf8",
    )
    assert inspect_root(root).startswith("STOP")
    (base / "neighbors.safetensors").touch()
    assert "resume" in inspect_root(root)
    (runs / "public-test01").mkdir()
    (runs / "public-test01/summary.json").write_bytes(plan.read_bytes())
    assert inspect_root(root).startswith("CPU: followup01_prepare")
    for k in ("ms", "resisc45"):
        p = runs / "followup01" / k / "ready.json"
        p.parent.mkdir(parents=True)
        p.touch()
    assert inspect_root(root).startswith("GPU: followup01_queue")
    gate.write_bytes(b"changed")
    assert inspect_root(root).startswith("STOP")
