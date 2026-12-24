"""Command line shared by the notebook and trusted local runs."""

import argparse
import re
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from hl.checkpoint import Pause
from hl.data import load

from .data import PANELS, prepare
from .runner import SEEDS, Predictor, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("prepare", "fit", "evaluate", "all", "predict")
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--run-id", default="flagship01")
    parser.add_argument(
        "--panels", choices=PANELS, nargs="+", default=["eurosat", "burn"]
    )
    parser.add_argument("--seeds", choices=SEEDS, type=int, nargs="+", default=[42])
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--minutes", type=float, default=80)
    parser.add_argument("--source", required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", args.run_id):
        parser.error("Invalid run ID")
    if not 0 < args.minutes <= 360:
        parser.error("Minutes must be positive and at most 360")
    if len(set(args.panels)) != len(args.panels) or len(set(args.seeds)) != len(
        args.seeds
    ):
        parser.error("Panels and seeds must be unique")
    deadline = monotonic() + args.minutes * 60
    out = args.root / "runs" / args.run_id
    torch.set_num_threads(2)
    try:
        if args.stage == "prepare":
            if args.local is None:
                parser.error("Preparation requires --local scratch storage")
            prepare(args.root, args.local, args.panels, deadline)
            print("Flagship preparation complete", flush=True)
        elif args.stage == "predict":
            if (
                len(args.panels) != 1
                or len(args.seeds) != 1
                or not args.input
                or not args.output
            ):
                parser.error(
                    "Predict requires one panel, one seed, --input and --output"
                )
            panel = args.panels[0]
            directory = out / panel / str(args.seeds[0]) / "candidate"
            if args.source != load(out / "identity.json")["source"]:
                raise ValueError(
                    "Use the original inference code snapshot for this run"
                )
            model = Predictor(
                args.root,
                dict(load(directory / "fit.json"), directory=directory),
                panel,
                args.device,
                deadline,
            )
            x = torch.from_numpy(np.load(args.input, allow_pickle=False))
            with args.output.open("xb") as stream:
                np.save(stream, model(x).cpu().numpy(), allow_pickle=False)
        else:
            run(
                args.root,
                out,
                args.panels,
                args.seeds,
                args.reference,
                args.stage,
                deadline,
                args.source,
            )
    except (Pause, TimeoutError) as error:
        print(f"Paused: {error} Resume with the same settings.", flush=True)
        raise SystemExit(75) from None


if __name__ == "__main__":
    main()
