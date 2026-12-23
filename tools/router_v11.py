"""Private batch inference on the prepared sensor layouts from Sensors28–35."""

import argparse
from pathlib import Path

from frontier.sensors import route_family
from safetensors.torch import load_file, save_file


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument(
        "family", choices=["urban", "world", "forest", "height", "hyper", "change"]
    )
    cli.add_argument("inputs", type=Path)
    cli.add_argument("--channels", type=int, nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Output already exists")
    x = load_file(str(args.inputs))["x"]
    model, y = route_family(args.runs, args.family, x, args.channels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {"predictions": y.contiguous()}, str(args.out), metadata={"expert": model}
    )
    print("Private predictions", model, len(y))


if __name__ == "__main__":
    main()
