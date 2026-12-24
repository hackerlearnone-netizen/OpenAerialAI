import sys
from pathlib import Path
from time import monotonic

import torch
from hl.checkpoint import Pause

from . import benchmark, prepare


def main():
    stage, base, source, minutes, rate = sys.argv[1:]
    if (
        stage not in ("prepare", "evaluate")
        or not 5 <= int(minutes) <= 360
        or not 0 <= float(rate) <= 1000
    ):
        raise ValueError("Invalid Auto01 settings")
    root = Path(base).resolve()
    out = root / "auto-v1/runs/auto01"
    out.mkdir(parents=True, exist_ok=True)
    end = monotonic() + int(minutes) * 60
    torch.set_num_threads(2)
    if stage == "prepare":
        if torch.cuda.is_available():
            raise ValueError("Use CPU")
        prepare(root, out, source, end)
    else:
        benchmark(root, out, source, end, float(rate))


if __name__ == "__main__":
    try:
        main()
    except Pause:
        print(
            "Paused. Preserve all private files and reopen the same revision.",
            flush=True,
        )
        raise SystemExit(75) from None
