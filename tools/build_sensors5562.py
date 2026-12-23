import json

from build_colab_renew2 import ROOT, build


def pair(train):
    nb = build(train, frontier=True, advanced=True, sequence=True, routing=True)
    cells = nb["cells"]

    def update(i, replacements):
        text = "".join(cells[i]["source"])
        for old, new in replacements:
            if old not in text:
                raise ValueError(old)
            text = text.replace(old, new)
        cells[i]["source"] = text.splitlines(True)

    update(0, [("37–45", "55–62"), ("37_45", "55_62")])
    update(1, [(str(list(range(37, 46))), str(list(range(55, 63))))])
    update(
        -1,
        [
            ("from sensors3745 import", "from sensors5562 import"),
            ("sensors3745-v1", "sensors5562-v1"),
            ("range(37,46)", "range(55,63)"),
            (
                "TASKS!=sorted(TASKS) or TASKS[0]>=44 or (45 in TASKS and 44 not in TASKS)",
                "TASKS!=list(range(55,63))",
            ),
            (
                "Sort task IDs, select a training task and include 44 before 45",
                "Use the complete ordered list 55 through 62",
            ),
        ],
    )
    if train:
        # Only the worker's postprocessing changes. Preserve the training payload hash.
        prior = json.loads((ROOT / "results/sensors46_54_summary.json").read_bytes())[
            "54"
        ]
        scores = {k: v["scores"][v["selected"]]["score"] for k, v in prior.items()}
        helper = (ROOT / "tools/sensor_goals.py").read_text(encoding="utf8")
        update(
            -1,
            [
                ("import sys,json,torch,os", helper + "\nimport sys,json,torch,os"),
                (
                    '        write(out/"summary.json",scores)',
                    f"""        panels=scores["62"]
        goals=load(out/"targets.json")
        growth=round_goals(panels,{scores!r})
        goals["round_goals"]=growth
        goals["tests"]={{k:p["target"] for k,p in panels.items()}}
        write(out/"targets.json",goals)
        write(out/"benchmark.json",panels)
        write(out/"progress.json",scores)
        write(out/"summary.json",scores)
        print("Round targets met",growth["passed"],"of",growth["total"],"missed",growth["missed"],flush=True)""",
                ),
            ],
        )
    return nb


if __name__ == "__main__":
    for train, stage in [(False, "prepare"), (True, "queue")]:
        (ROOT / "notebooks" / f"sensors55_62_{stage}.ipynb").write_text(
            json.dumps(pair(train), indent=1) + "\n", encoding="utf8"
        )
