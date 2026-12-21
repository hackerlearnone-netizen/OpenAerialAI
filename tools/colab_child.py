"""Embedded into GPU notebooks outside the training source snapshot."""


def run_logged(command, env, stdin, marker, run_dir, remaining):
    import subprocess
    from collections import deque
    from datetime import datetime, timezone
    from queue import Empty, SimpleQueue
    from threading import Thread

    tail = deque(maxlen=40)
    lines = SimpleQueue()
    child = subprocess.Popen(
        command,
        env=dict(env, HL_PAUSE=str(marker), PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1"),
        stdin=stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )

    def read_pipe():
        # Drain continuously, even while the notebook is displaying a previous line.
        with child.stdout as stream:
            for line in stream:
                lines.put(line.rstrip("\n"))

    reader = Thread(target=read_pipe, daemon=True)
    reader.start()

    def emit(line):
        tail.append(line)
        print(line, flush=True)

    def monitor():
        # Print on the kernel thread and enforce the deadline even for a silent child.
        while reader.is_alive() or not lines.empty():
            try:
                emit(lines.get(timeout=min(0.25, remaining())))
            except Empty:
                continue
        return child.wait(timeout=remaining())

    def report(reason):
        stamp = datetime.now(timezone.utc).isoformat()
        message = f"{stamp} {reason} | last {len(tail)} lines\n" + "\n".join(tail)
        print(message, flush=True)
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            path = run_dir / "error.log"
            with path.open("a", encoding="utf-8") as log:
                log.write(message + "\n\n")
            print("Private error log", path, flush=True)
        except OSError as exc:
            print("Could not save error.log", exc, flush=True)

    status = None
    try:
        try:
            status = monitor()
        except KeyboardInterrupt:
            marker.touch()
            print("Pause requested. Wait for checkpoint and Drive sync.", flush=True)
            status = monitor()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        reader.join(timeout=2)
        while not lines.empty():
            emit(lines.get_nowait())
        if status is None:
            report(f"Interrupted or timed out (exit {child.returncode})")
        elif status:
            report(f"Child failed (exit {status})")
    if status:
        raise subprocess.CalledProcessError(status, command, output="\n".join(tail))
