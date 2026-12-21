import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from colab_child import run_logged


def launch(folder, code, remaining=None):
    end = time.monotonic() + 10

    def budget():
        if time.monotonic() >= end:
            raise TimeoutError()
        return end - time.monotonic()

    run_logged(
        [sys.executable, "-u", "-c", code],
        os.environ,
        subprocess.DEVNULL,
        folder / "pause",
        folder,
        remaining or budget,
    )


def test_child_failure_tail(tmp_path, capsys):
    folder = tmp_path / "smart02"
    code = """
import sys
for i in range(5000):
    print('step',i)
print('stderr context', file=sys.stderr)
raise ValueError('original failure')
"""
    with pytest.raises(subprocess.CalledProcessError) as exc:
        launch(folder, code)
    output = capsys.readouterr().out
    assert "step 0\n" in output and output.count("ValueError: original failure") == 2
    log = (folder / "error.log").read_text(encoding="utf-8")
    assert "last 40 lines" in log and "step 0\n" not in log
    assert "step 4999\nstderr context" in log and "ValueError: original failure" in log
    assert len(exc.value.output.splitlines()) == 40
    with pytest.raises(subprocess.CalledProcessError):
        launch(folder, "raise RuntimeError('second failure')")
    assert (folder / "error.log").read_text(encoding="utf-8").startswith(log)


def test_live_output_and_pause(tmp_path, capsys):
    requested = False

    def interrupt():
        nonlocal requested
        if not requested and "started" in capsys.readouterr().out:
            requested = True
            raise KeyboardInterrupt
        return 5

    launch(tmp_path, """
import os, time
print('started')
end = time.monotonic()+5
while not os.path.exists(os.environ['HL_PAUSE']):
    assert time.monotonic() < end
    time.sleep(.02)
print('saved')
""", interrupt)
    assert requested and "saved" in capsys.readouterr().out
    assert not (tmp_path / "error.log").exists()


def test_silent_timeout(tmp_path):
    def stop():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        launch(tmp_path, "import time; time.sleep(20)", stop)
    assert "timed out" in (tmp_path / "error.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("prefix", ["arena", "hl", "maps"])
def test_queue_log_path(prefix):
    notebook = json.loads((ROOT / "notebooks" / f"{prefix}_queue.ipynb").read_text())
    code = "".join(notebook["cells"][-1]["source"])
    assert "stderr=subprocess.STDOUT" in code
    assert "run_logged([python" in code
    line = next(line.strip() for line in code.splitlines() if "run_dir = root/" in line)
    env = dict(root=Path("base"), RUN_ID="smart02", PROFILE="smart")
    exec(line, env)
    parent = "smart-runs" if prefix == "arena" else "runs"
    assert env["run_dir"] == Path("base") / (prefix + "-v1") / parent / "smart02"
