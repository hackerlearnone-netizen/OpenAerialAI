import sys
from pathlib import Path

from hl.checkpoint import Pause

from . import run

if __name__ == "__main__":
    try:
        run(Path(sys.argv[2]).resolve(), sys.argv[1], sys.argv[3], int(sys.argv[4]))
    except Pause:
        raise SystemExit(75) from None
