import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
script = (
    (root / "tools/audit_visarena.py")
    .read_text(encoding="utf8")
    .split("if __name__")[0]
)
for platform in ("kaggle", "colab"):
    setup = (
        """from pathlib import Path
def unique(pattern):
    paths=list(Path('/kaggle/input').rglob(pattern))
    if len(paths)!=1:raise ValueError('Attach one private output with '+pattern)
    return paths[0].parent
bank=unique('visarena-open/frames.json')
out=unique('visarena-open/summary.json')
dest=Path('/kaggle/working/retention.json')
"""
        if platform == "kaggle"
        else """from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
bank=Path('/content/drive/MyDrive/OpenAerialAI/visarena-v1/visarena-references')
out=bank/'runs'
dest=bank/'retention.json'
"""
    )
    code = (
        setup
        + script
        + """\nresult=audit(bank,out)
dest.write_text(json.dumps(result,indent=2))
print(result)
"""
    )
    if platform == "colab":
        code += "drive.flush_and_unmount()\n"
    compile(code, platform, "exec")
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [
            {
                "cell_type": "markdown",
                "id": "info",
                "metadata": {},
                "source": [
                    "# Private CPU audit after VisArena | See docs/ROUTER_V18.md"
                ],
            },
            {
                "cell_type": "code",
                "id": "audit",
                "source": code.splitlines(True),
                "metadata": {},
                "outputs": [],
                "execution_count": None,
            },
        ],
    }
    (
        root
        / "notebooks"
        / ("kaggle_" * (platform == "kaggle") + "visarena_audit.ipynb")
    ).write_text(json.dumps(nb, indent=1) + "\n", encoding="utf8")
