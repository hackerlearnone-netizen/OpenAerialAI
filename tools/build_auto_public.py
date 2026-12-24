"""Keep the exact Auto01 payload, add an external test driver only."""

import hashlib
import json

from build_auto_e2e import ROOT, make, snapshot


def build():
    raw = snapshot(
        [ROOT / "src", ROOT / "experiments"],
        extra=("hl", "arena", "flagship", "burn_tpu", "auto_e2e"),
    )
    if (
        hashlib.sha256(raw).hexdigest()
        != "b88944b4d1d8ef538a9901d13f74c56d79264b0328b78950da4b20bb76825efd"
    ):
        raise ValueError("Auto01 changed. Check candidate identity before evaluation.")
    nb = make(True, raw)
    cells = nb["cells"]
    cells[0]["source"] = [
        "# Auto01 • Direct inference on public test splits\n",
        "Run auto01_prepare on CPU first. No training. See docs/AUTO_PUBLIC_HE.md. Disconnect manually.",
    ]
    cells[1]["source"] = [s for s in cells[1]["source"] if "CU_PER_HOUR" not in s]
    driver = (ROOT / "experiments/auto_public.py").read_text(encoding="utf8")
    code = "".join(cells[-1]["source"]).replace(
        'TRACK = "auto01"', 'TRACK = "public-test01"'
    )
    start = code.index("        command = [")
    code = (
        code[:start]
        + f"""        driver = scratch / "auto_public.py"
        driver.write_text({driver!r},encoding="utf8")
        subprocess.run([str(python),"-m","pip","install","-q","--no-deps","geo-eval-harness==0.5.0"],check=True)
        command = [str(python), str(driver), str(root), SOURCE, str(MINUTES), "{hashlib.sha256(driver.encode()).hexdigest()}"]
"""
        + code[code.index('        print("Private output:') :]
    )
    compile(code, "public-test", "exec")
    cells[-1]["source"] = code.splitlines(True)
    return nb


if __name__ == "__main__":
    (ROOT / "notebooks/auto01_public_test.ipynb").write_text(
        json.dumps(build(), indent=1) + "\n", encoding="utf8"
    )
