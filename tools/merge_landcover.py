"""Check and combine aggregate Colab reports without extracting any ZIP members."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

EXPECTED = {
    "rgb": {"terra", "mobile", "dino", "pair", "triple"},
    "cascade": {"terra", "pair", "cascade"},
    "external": {"terra", "mobile", "dino", "pair", "triple"},
    "spectral": {"visible", "all13"},
}


def combine(paths):
    reports = {}
    identity = None
    for path in paths:
        with ZipFile(path) as z:
            for member in z.infolist():
                if member.file_size > 2_000_000 or member.filename not in {k+".json" for k in EXPECTED}:
                    raise ValueError("Unexpected report member.")
                report = json.loads(z.read(member))
                stage = report["stage"]
                if stage in reports or member.filename != stage+".json":
                    raise ValueError("Duplicate or mismatched stage.")
                if report["schema"] != "openaerialai/landcover/1" or set(report["methods"]) != EXPECTED[stage]:
                    raise ValueError("Unexpected schema or missing method.")
                key = [report[k] for k in ("seed", "split_sha256", "labels", "per_class", "manifests")]
                if identity is not None and key != identity:
                    raise ValueError("Reports use different data splits.")
                identity = key
                n = 200 if stage == "external" else 900
                for row in report["methods"].values():
                    cm = row["confusion"]
                    if (row["n"] != n or len(cm) != 10 or any(len(r) != 10 for r in cm)
                            or sum(map(sum, cm)) != n
                            or abs(sum(cm[i][i] for i in range(10))/n - row["accuracy"]) > 1e-7):
                        raise ValueError("Invalid sample count or confusion matrix.")
                    if stage in ("cascade", "rgb") and len(row["seconds"]) != 5:
                        raise ValueError("Expected five inference repeats.")
                reports[stage] = report
    if not reports:
        raise ValueError("No completed reports.")
    return {"missing": sorted(set(EXPECTED)-reports.keys()), "stages": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = combine(args.archives)
    data = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(data+"\n")
    for stage, report in result["stages"].items():
        for method, row in report["methods"].items():
            print(f"{stage:10} {method:10} {row['accuracy']:.2%}")
    print("Missing stages:", result["missing"])
