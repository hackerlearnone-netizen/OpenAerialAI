"""Standard library only. Embedded before the Colab dependency install."""

import json
import math
import time
import uuid

CAP_CU = 80.0


def save_budget(path, entries):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, indent=2, allow_nan=False))
    tmp.replace(path)


def reserve_budget(path, run_id, gpu, rate, started, minutes, now):
    entries = json.loads(path.read_text()) if path.exists() else []
    if not isinstance(entries, list) or not all(0 < item["cu"] <= CAP_CU for item in entries):
        raise ValueError("Invalid Smart budget history.")
    left = CAP_CU - math.fsum(item["cu"] for item in entries)
    seconds = min(minutes * 60, math.floor(left * 3600 / rate))
    if seconds - (now - started) < 300 - 30:
        raise RuntimeError(f"Insufficient Smart time or budget ({left:.3f} CU remaining).")
    entry = dict(
        id=uuid.uuid4().hex,
        run_id=run_id,
        gpu=gpu,
        rate=rate,
        utc=time.time(),
        status="reserved",
        cu=min(left, seconds * rate / 3600),
    )
    save_budget(path, entries + [entry])
    print(
        f"Smart: {left:.3f} CU available, reserving {entry['cu']:.3f} CU for {seconds / 60:.1f} minutes.",
        flush=True,
    )
    return entry["id"], started + seconds


def settle_budget(path, token, elapsed):
    entries = json.loads(path.read_text())
    item = next(e for e in entries if e["id"] == token)
    # Keep a minute for Drive sync and disconnect. Forced loss keeps the full reservation.
    item.update(
        status="estimated",
        elapsed_seconds=elapsed,
        cu=min(item["cu"], (elapsed + 60) * item["rate"] / 3600),
    )
    save_budget(path, entries)
    total = math.fsum(e["cu"] for e in entries)
    print(
        f"Smart budget: {total:.3f} / 80 CU used or reserved, {max(0, 80 - total):.3f} left.", flush=True
    )
