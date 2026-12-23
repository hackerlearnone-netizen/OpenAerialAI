"""Offline paired retention counts. Reads only staged frame labels and cached boxes."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def overlap(box, other, crowd):
    x, y, w, h = box
    a, b, c, d = other
    area = max(0, min(x + w, a + c) - max(x, a)) * max(0, min(y + h, b + d) - max(y, b))
    return area / max(1e-12, w * h if crowd else w * h + c * d - area)


def match(truth, preds, classes):
    rows = [p for p in preds if p[0] in classes and p[1] >= 0.3][:100]
    matched = set()
    fp = 0
    for k, s, *box in sorted(rows, key=lambda p: -p[1]):
        val, i = max(
            (
                (overlap(box, t[1:], False), i)
                for i, t in enumerate(truth)
                if k == t[0] and i not in matched
            ),
            default=(0, -1),
        )
        if val >= 0.5:
            matched.add(i)
        elif not any(not t[0] and overlap(box, t[1:], True) >= 0.5 for t in truth):
            fp += 1
    return matched, fp


def compare(truth, before, after, classes):
    a, fa = match(truth, before, classes)
    b, fb = match(truth, after, classes)
    small = {i for i, t in enumerate(truth) if t[0] in classes and t[3] * t[4] <= 1024}
    return Counter(
        frames=1,
        small=len(small),
        small_lost=len((a - b) & small),
        small_gained=len((b - a) & small),
        small_before=len(a & small),
        small_after=len(b & small),
        frames_losing_small=int(bool((a - b) & small)),
        frames_gaining_small=int(bool((b - a) & small)),
        frames_with_fewer_matches=int(len(b) < len(a)),
        fp_before=fa,
        fp_after=fb,
    )


def audit(bank, out):
    summary = read(out / "summary.json")
    path = bank / "frames.json"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest() != summary["frames"]
        or read(bank / "ready.json")["code"] != summary["protocol"]
    ):
        raise ValueError("Mismatched input")
    frames = read(path)["rows"]
    if len(frames) != 1610:
        raise ValueError("Incomplete frames")
    results = {}
    for panel, classes in [("vehicles", [2, 3, 4, 5]), ("people_car", [1, 2])]:
        tags = [name for name, v in summary["scores"].items() if panel in v["full"]]
        pairs = [((t, "full"), (t, "tiles")) for t in tags]
        for old, new in [("person18", "parking"), ("tiny19", "songdo")]:
            if old in tags and new in tags:
                pairs.extend([((old, m), (new, m)) for m in ("full", "tiles")])
        counts = {f"{a}/{b} vs {c}/{d}": Counter() for (a, b), (c, d) in pairs}
        for start in range(0, len(frames), 16):
            data = {
                (t, m): read(out / t / m / f"{start}.json")["rows"]
                for t in tags
                for m in ("full", "tiles")
            }
            for key, (a, b) in zip(counts, pairs, strict=True):
                for row, x, y in zip(
                    frames[start : start + 16], data[a], data[b], strict=True
                ):
                    counts[key].update(compare(row[3], x, y, classes))
        results[panel] = counts
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.bank, args.out), indent=2))
