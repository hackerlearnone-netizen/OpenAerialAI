"""Compare matching private summaries without exposing predictions."""

import argparse
import json
from pathlib import Path


def compare(reports):
    if not reports or len({(r["protocol"], r["frames"]) for r in reports}) != 1:
        raise ValueError("Incompatible worker or test frames")
    models = {}
    for r in reports:
        if models.keys() & r["scores"].keys():
            raise ValueError("Duplicate model")
        models.update(r["scores"])
    result = {}
    for panel, source, parent in [
        ("people_car", "parking", "person18"),
        ("vehicles", "songdo", "tiny19"),
    ]:
        for mode in ("full", "tiles"):
            table = {}
            for model in (source, parent, "yolo11", "yolo26", "yolov8"):
                a = models[model][mode][panel]
                if (
                    a["frames"] != 1610
                    or min(a[k] for k in ("AP", "APsmall", "ARsmall")) < 0
                ):
                    raise ValueError("Incomplete panel")
                table[model] = {
                    k: round(100 * a[k], 4)
                    for k in ("APsmall", "ARsmall", "AP", "AP50", "AP75", "AR100")
                }
            result[panel + "-" + mode] = dict(
                sorted(table.items(), key=lambda entry: -entry[1]["APsmall"])
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summaries", nargs="+", type=Path)
    print(
        json.dumps(
            compare(
                [json.loads(p.read_bytes()) for p in parser.parse_args().summaries]
            ),
            indent=2,
        )
    )
